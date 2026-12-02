# SPDX-License-Identifier: Apache-2.0
"""Tests for resident KV addressing in the worker batch."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from types import SimpleNamespace

# Third Party
import numpy as np
import pytest
import torch

vllm = pytest.importorskip("vllm")
if vllm.__version__.split("+", 1)[0] != "0.25.1":
    pytest.skip("Requires pinned vLLM 0.25.1", allow_module_level=True)

# Third Party
# These modules exist only in the pinned classic runner. Import after the
# module-level version gate, not from individual tests.
from vllm.config.compilation import CUDAGraphMode as Mode  # noqa: E402
from vllm.v1.worker.block_table import MultiGroupBlockTable  # noqa: E402
from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # noqa: E402

# First Party
from lmcache.integration.vllm.experimental.token_drop_adapter import (  # noqa: E402
    install_token_drop_worker_adapter,
)

InstallExecuteHook = Callable[[Callable[..., object]], Callable[..., object]]


@pytest.fixture
def install_execute_hook(monkeypatch: pytest.MonkeyPatch) -> InstallExecuteHook:
    """Install the adapter around a stub native execution method."""

    def install(native: Callable[..., object]) -> Callable[..., object]:
        monkeypatch.setattr(GPUModelRunner, "execute_model", native)
        install_token_drop_worker_adapter(GPUModelRunner)
        return GPUModelRunner.execute_model

    return install


class FakeBlockTable:
    def __init__(self) -> None:
        self.block_tables = [SimpleNamespace(block_size=4)]
        self.rows: dict[int, tuple[list[int], ...]] = {}
        self.committed_rows: list[dict[int, tuple[list[int], ...]]] = []
        self.mapping_positions: list[torch.Tensor] = []
        self.mapping_args: list[tuple[int, torch.Tensor | None]] = []

    def add_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        self.rows[row_idx] = block_ids

    def commit_block_table(self, num_reqs: int) -> None:
        self.committed_rows.append(dict(self.rows))

    def compute_slot_mapping(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor | None,
        positions: torch.Tensor,
    ) -> None:
        self.mapping_args.append((num_reqs, query_start_loc))
        self.mapping_positions.append(positions.clone())


class FakeRunner:
    def __init__(self, request_ids: list[str], logical_lengths: list[int]) -> None:
        self.input_batch = SimpleNamespace(
            num_reqs=len(request_ids),
            req_ids=request_ids,
            req_id_to_index={rid: row for row, rid in enumerate(request_ids)},
            num_computed_tokens_cpu=np.array(logical_lengths, dtype=np.int32),
            block_table=FakeBlockTable(),
        )
        self.cudagraph_dispatcher = SimpleNamespace(dispatch=lambda *a, **kw: None)
        self.positions = torch.zeros(32, dtype=torch.long)
        self.seq_lens = torch.zeros(8, dtype=torch.int32)
        self.optimistic_seq_lens_cpu = torch.zeros(8, dtype=torch.int32)


def make_token_drop_state(
    request_id: str = "td", resident_length: int = 9, with_block_ids: bool = True
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        resident_kv_tokens=resident_length,
        physical_block_ids=list(range(7, 16)) if with_block_ids else None,
        worker_row=-1,
    )


def make_scheduler_output(
    states: list[SimpleNamespace], scheduled_counts: dict[str, int]
) -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector_metadata=SimpleNamespace(token_drop_requests=states),
        num_scheduled_tokens=scheduled_counts,
        total_num_scheduled_tokens=sum(scheduled_counts.values()),
    )


def test_mixed_batch_preserves_logical_positions(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["normal-a", "td", "normal-b"], [100, 104, 20])
    states = [make_token_drop_state(resident_length=33)]
    output = make_scheduler_output(states, {"normal-a": 1, "td": 1, "normal-b": 2})
    expected_logical_positions = torch.tensor([100, 104, 20, 21], dtype=torch.long)
    query_start_loc = torch.tensor([0, 1, 2, 4], dtype=torch.int32)

    def native(model: FakeRunner, *_: object) -> str:
        table = model.input_batch.block_table
        table.commit_block_table(3)
        # Native preparation calculates logical lengths and sampling before mapping.
        model.seq_lens[:3] = torch.tensor([101, 105, 22])
        model.optimistic_seq_lens_cpu[:3] = torch.tensor([101, 105, 22])
        model.positions[:4] = expected_logical_positions
        table.compute_slot_mapping(3, query_start_loc, model.positions[:4])
        # Attention metadata reads these lengths during the same execution.
        assert torch.equal(model.seq_lens[:3], torch.tensor([101, 33, 22]))
        assert torch.equal(
            model.optimistic_seq_lens_cpu[:3], torch.tensor([101, 33, 22])
        )
        return "native"

    assert install_execute_hook(native)(runner, output) == "native"
    table = runner.input_batch.block_table
    assert states[0].worker_row == 1
    assert table.committed_rows == [{1: (list(range(7, 16)),)}]
    assert len(table.mapping_args) == 1
    num_reqs, forwarded_query_start_loc = table.mapping_args[0]
    assert num_reqs == 3
    assert forwarded_query_start_loc is query_start_loc
    assert torch.equal(table.mapping_positions[0], torch.tensor([100, 32, 20, 21]))
    assert torch.equal(runner.positions[:4], expected_logical_positions)


def test_uncompacted_token_drop_uses_native_slot_mapping(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["normal", "td"], [100, 40])
    states = [make_token_drop_state(resident_length=42, with_block_ids=False)]
    output = make_scheduler_output(states, {"normal": 1, "td": 2})
    positions = torch.tensor([100, 40, 41])

    def native(model: FakeRunner, *_: object) -> str:
        table = model.input_batch.block_table
        table.commit_block_table(2)
        assert "compute_slot_mapping" not in vars(table)
        table.compute_slot_mapping(2, None, positions)
        return "unchanged"

    assert install_execute_hook(native)(runner, output) == "unchanged"
    table = runner.input_batch.block_table
    assert states[0].worker_row == 1
    assert table.committed_rows == [{}]
    assert torch.equal(table.mapping_positions[0], positions)


@pytest.mark.parametrize("instance_overrides", [False, True])
@pytest.mark.parametrize(
    "failure_stage", [None, "before_commit", "after_commit", "after_mapping"]
)
def test_block_table_hooks_restore_prior_methods(
    instance_overrides: bool,
    failure_stage: str | None,
    install_execute_hook: InstallExecuteHook,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = FakeRunner(["td"], [80])
    table = runner.input_batch.block_table
    methods = ("commit_block_table", "compute_slot_mapping")
    if instance_overrides:
        for name in methods:
            monkeypatch.setattr(table, name, getattr(table, name))
    prior = {name: vars(table).get(name) for name in methods}

    def native(model: FakeRunner, *_: object) -> str:
        if failure_stage == "before_commit":
            raise RuntimeError("native failure")
        model.input_batch.block_table.commit_block_table(1)
        assert vars(table).get("commit_block_table") is prior["commit_block_table"]
        if failure_stage == "after_commit":
            raise RuntimeError("native failure")
        table.compute_slot_mapping(1, None, torch.tensor([80]))
        assert vars(table).get("compute_slot_mapping") is prior["compute_slot_mapping"]
        if failure_stage == "after_mapping":
            raise RuntimeError("native failure")
        return "native"

    execute = install_execute_hook(native)
    output = make_scheduler_output(
        [make_token_drop_state(resident_length=33)], {"td": 1}
    )
    if failure_stage is not None:
        with pytest.raises(RuntimeError, match="native failure"):
            execute(runner, output)
    else:
        assert execute(runner, output) == "native"
    for name in methods:
        assert (name in vars(table)) == instance_overrides
        assert vars(table).get(name) is prior[name]
    if failure_stage in (None, "after_mapping"):
        assert torch.equal(table.mapping_positions[0], torch.tensor([32]))


@pytest.mark.parametrize(
    "invalid_state",
    [
        make_token_drop_state(request_id="unknown"),
        make_token_drop_state(resident_length=0),
        make_token_drop_state(resident_length=80),
    ],
)
def test_invalid_metadata_fails_before_block_table_commit(
    invalid_state: SimpleNamespace,
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td"], [40])
    table = runner.input_batch.block_table

    def native(model: FakeRunner, *_: object) -> None:
        model.input_batch.block_table.commit_block_table(1)
        pytest.fail("Invalid metadata reached native preparation")

    with pytest.raises(RuntimeError):
        install_execute_hook(native)(
            runner, make_scheduler_output([invalid_state], {"td": 1})
        )
    assert table.committed_rows == []
    assert table.rows == {}
    assert "commit_block_table" not in vars(table)
    assert "compute_slot_mapping" not in vars(table)


@pytest.mark.parametrize(
    "invalid_mapping", ["null_block", "empty_blocks", "multiple_groups"]
)
def test_invalid_physical_mapping_fails_before_commit(
    invalid_mapping: str,
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td"], [40])
    table = runner.input_batch.block_table
    token_drop_state = make_token_drop_state(resident_length=33)
    if invalid_mapping == "null_block":
        token_drop_state.physical_block_ids[0] = 0
    elif invalid_mapping == "empty_blocks":
        token_drop_state.physical_block_ids = []
    else:
        table.block_tables.append(SimpleNamespace(block_size=4))

    def native(model: FakeRunner, *_: object) -> None:
        model.input_batch.block_table.commit_block_table(1)
        pytest.fail("Invalid physical mapping reached native preparation")

    with pytest.raises(RuntimeError):
        install_execute_hook(native)(
            runner, make_scheduler_output([token_drop_state], {"td": 1})
        )
    assert table.rows == {}
    assert table.committed_rows == []


def test_duplicate_token_drop_metadata_fails_before_block_table_commit(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td"], [40])
    states = [
        make_token_drop_state(resident_length=41, with_block_ids=False)
        for _ in range(2)
    ]

    def native(model: FakeRunner, *_: object) -> None:
        model.input_batch.block_table.commit_block_table(1)
        pytest.fail("Duplicate metadata reached native preparation")

    with pytest.raises(RuntimeError, match="Duplicate request IDs"):
        install_execute_hook(native)(runner, make_scheduler_output(states, {"td": 1}))
    assert runner.input_batch.block_table.committed_rows == []


def test_install_worker_hook_does_not_patch_global_slot_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = MultiGroupBlockTable.compute_slot_mapping
    commit = MultiGroupBlockTable.commit_block_table
    runner = FakeRunner(["td"], [40])
    token_drop_state = make_token_drop_state(resident_length=41, with_block_ids=False)
    output = make_scheduler_output([token_drop_state], {"td": 1})
    intermediate = object()
    result = object()

    def native(
        model: FakeRunner, step: SimpleNamespace, intermediate_tensors: object
    ) -> object:
        assert (
            model is runner and step is output and intermediate_tensors is intermediate
        )
        model.input_batch.block_table.commit_block_table(1)
        return result

    monkeypatch.setattr(GPUModelRunner, "execute_model", native)
    install_token_drop_worker_adapter(GPUModelRunner)
    installed = GPUModelRunner.execute_model
    assert installed is not native
    assert MultiGroupBlockTable.compute_slot_mapping is mapping
    assert MultiGroupBlockTable.commit_block_table is commit
    install_token_drop_worker_adapter(GPUModelRunner)
    assert GPUModelRunner.execute_model is installed
    call_installed: Callable[..., object] = installed
    assert call_installed(runner, output, intermediate_tensors=intermediate) is result
    assert token_drop_state.worker_row == 0


def test_missing_physical_ids_after_compaction_fails_before_commit(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td"], [100])
    token_drop_state = make_token_drop_state(resident_length=33, with_block_ids=False)

    def native(model: FakeRunner, *_: object) -> None:
        model.input_batch.block_table.commit_block_table(1)
        pytest.fail("Native committed the wrong KV mapping")

    with pytest.raises(RuntimeError, match="without authoritative private block IDs"):
        install_execute_hook(native)(
            runner, make_scheduler_output([token_drop_state], {"td": 1})
        )
    assert runner.input_batch.block_table.committed_rows == []


def test_sparse_token_drop_metadata_uses_reordered_batch_rows(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td-a", "normal", "td-b"], [100, 20, 10])
    states = [
        make_token_drop_state("td-a", 101, with_block_ids=False),
        make_token_drop_state("td-b", 11, with_block_ids=False),
    ]

    def native(model: FakeRunner, *_: object) -> str:
        batch = model.input_batch
        # Simulate native reordering before block-table upload.
        batch.req_ids[:] = ["td-b", "normal", "td-a"]
        batch.req_id_to_index.update({"td-b": 0, "normal": 1, "td-a": 2})
        batch.num_computed_tokens_cpu[:] = [10, 20, 100]
        batch.block_table.commit_block_table(3)
        return "native"

    output = make_scheduler_output(states, {"td-a": 1, "normal": 1, "td-b": 1})
    assert install_execute_hook(native)(runner, output) == "native"
    assert [s.request_id for s in states] == ["td-a", "td-b"]
    assert [s.worker_row for s in states] == [2, 0]


@pytest.mark.parametrize(
    "output",
    [
        make_scheduler_output([], {"normal": 1}),
        SimpleNamespace(kv_connector_metadata=None),
    ],
)
def test_normal_execute_delegates_without_interception(
    output: SimpleNamespace,
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = object()
    intermediate = object()
    result = object()

    def native(
        model: object, step: SimpleNamespace, intermediate_tensors: object
    ) -> object:
        assert (
            model is runner and step is output and intermediate_tensors is intermediate
        )
        return result

    assert install_execute_hook(native)(runner, output, intermediate) is result


def test_invalid_second_token_drop_row_does_not_modify_block_table(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td-a", "td-b"], [80, 80])
    states = [make_token_drop_state("td-a", 33), make_token_drop_state("td-b", 80)]

    def native(model: FakeRunner, *_: object) -> None:
        model.input_batch.block_table.commit_block_table(2)
        pytest.fail("Invalid second row reached native preparation")

    output = make_scheduler_output(states, {"td-a": 1, "td-b": 1})
    with pytest.raises(
        RuntimeError, match="physical block mapping is invalid or incomplete"
    ):
        install_execute_hook(native)(runner, output)
    table = runner.input_batch.block_table
    assert table.rows == {}
    assert table.committed_rows == []
    assert "compute_slot_mapping" not in vars(table)


def test_multiple_compacted_rows_preserve_batch_order(
    install_execute_hook: InstallExecuteHook,
) -> None:
    runner = FakeRunner(["td-b", "normal", "td-a"], [80, 20, 100])
    states = [make_token_drop_state("td-a", 33), make_token_drop_state("td-b", 17)]
    states[1].physical_block_ids = list(range(20, 25))
    output = make_scheduler_output(states, {"td-a": 1, "td-b": 1, "normal": 2})
    logical_positions = torch.tensor([80, 20, 21, 100])

    def native(model: FakeRunner, *_: object) -> str:
        table = model.input_batch.block_table
        table.commit_block_table(3)
        model.seq_lens[:3] = torch.tensor([81, 22, 101])
        model.optimistic_seq_lens_cpu[:3] = torch.tensor([81, 22, 101])
        table.compute_slot_mapping(3, None, logical_positions)
        assert torch.equal(model.seq_lens[:3], torch.tensor([17, 22, 33]))
        assert torch.equal(
            model.optimistic_seq_lens_cpu[:3], torch.tensor([17, 22, 33])
        )
        return "native"

    assert install_execute_hook(native)(runner, output) == "native"
    table = runner.input_batch.block_table
    assert [s.worker_row for s in states] == [2, 0]
    assert table.committed_rows == [
        {
            2: (list(range(7, 16)),),
            0: (list(range(20, 25)),),
        }
    ]
    assert torch.equal(table.mapping_positions[0], torch.tensor([16, 20, 21, 32]))
    assert torch.equal(logical_positions, torch.tensor([80, 20, 21, 100]))


@pytest.mark.parametrize("instance_override", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_token_drop_dispatch_constraints_are_scoped(
    instance_override: bool,
    fail: bool,
    install_execute_hook: InstallExecuteHook,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class Dispatcher:
        def dispatch(
            self, num_tokens: int, **kwargs: set[Mode] | bool | int | None
        ) -> str:
            calls.append((num_tokens, kwargs.copy()))
            # Match the native in-place subtraction to catch set aliasing.
            valid_modes = kwargs["valid_modes"]
            invalid_modes = kwargs["invalid_modes"]
            assert isinstance(valid_modes, set) and isinstance(invalid_modes, set)
            valid_modes -= invalid_modes
            return "native"

    dispatcher = Dispatcher()
    if instance_override:
        monkeypatch.setattr(dispatcher, "dispatch", dispatcher.dispatch)
    original_instance = vars(dispatcher).get("dispatch")
    runner = FakeRunner(["td"], [40])
    monkeypatch.setattr(runner, "cudagraph_dispatcher", dispatcher)
    valid = {Mode.FULL, Mode.PIECEWISE, Mode.NONE}
    invalid = {Mode.PIECEWISE}

    def native(model: FakeRunner, output: SimpleNamespace, extra: object) -> str:
        assert extra == "arg"
        for count in (3, 4):
            assert (
                model.cudagraph_dispatcher.dispatch(
                    count, uniform_decode=True, valid_modes=valid, invalid_modes=invalid
                )
                == "native"
            )
        if fail:
            raise RuntimeError("native failure")
        return "result"

    output = make_scheduler_output(
        [make_token_drop_state(resident_length=41, with_block_ids=False)], {"td": 1}
    )
    if fail:
        with pytest.raises(RuntimeError, match="native failure"):
            install_execute_hook(native)(runner, output, "arg")
    else:
        assert install_execute_hook(native)(runner, output, "arg") == "result"
    assert [count for count, _ in calls] == [3, 4]
    assert all(kwargs["uniform_decode"] for _, kwargs in calls)
    assert all(
        kwargs["invalid_modes"] == {Mode.FULL, Mode.PIECEWISE} for _, kwargs in calls
    )
    assert valid == {Mode.FULL, Mode.PIECEWISE, Mode.NONE}
    assert invalid == {Mode.PIECEWISE}
    assert ("dispatch" in vars(dispatcher)) == instance_override
    assert vars(dispatcher).get("dispatch") is original_instance


def test_scheduled_token_dropping_dispatch_excludes_full_on_first_prefill(
    install_execute_hook: InstallExecuteHook,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def native_dispatch(
        num_tokens: int, **kwargs: set[Mode] | bool | int | None
    ) -> str:
        assert kwargs["invalid_modes"] == {Mode.FULL}
        assert kwargs["valid_modes"] is None
        return "native"

    dispatcher = SimpleNamespace(dispatch=native_dispatch)
    runner = FakeRunner(["td"], [40])
    monkeypatch.setattr(runner, "cudagraph_dispatcher", dispatcher)
    output = make_scheduler_output(
        [make_token_drop_state(resident_length=41, with_block_ids=False)], {"td": 1}
    )

    def native(model: FakeRunner, step: SimpleNamespace, *_: object) -> str:
        model.input_batch.block_table.commit_block_table(1)
        return model.cudagraph_dispatcher.dispatch(1)

    assert install_execute_hook(native)(runner, output) == "native"
    assert dispatcher.dispatch is native_dispatch

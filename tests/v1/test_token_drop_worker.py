# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Mapping
from types import SimpleNamespace
import inspect

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# Third Party
from vllm import version as _vllm_version  # noqa: E402
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

# First Party
from lmcache.integration.vllm.experimental import token_drop_worker as worker_mod
from lmcache.integration.vllm.experimental.token_drop import (
    LMCacheMPTokenDropRequestState,
)
from lmcache.integration.vllm.experimental.token_drop_kv import KVReadView
from lmcache.integration.vllm.experimental.token_drop_worker import TokenDropWorker
from lmcache.v1.platform import torch_device_type

BLOCK_SIZE = 4
KV_HEADS = 2
Q_HEADS = 4
HEAD_DIM = 8
LAYER_NAMES = ["layer.0", "layer.1"]


class _FakeAlgorithm:
    def __init__(
        self,
        *,
        kept: list[int]
        | dict[str, list[list[int]]]
        | Callable[[Mapping[str, KVReadView]], list[int] | dict[str, list[list[int]]]]
        | None = None,
        observe: int | Callable[[dict[str, str | int]], int] = False,
        compact: bool | Callable[[dict[str, str | int]], bool] = False,
    ) -> None:
        self.kept = kept
        self.observe = observe
        self.compact_now = compact
        self.observations: dict[str, list[torch.Tensor]] = {}
        self.observation_batches: list[tuple[str, ...]] = []
        self.observe_calls: list[dict[str, str | int]] = []
        self.compact_calls: list[dict[str, str | int]] = []
        self.selection_calls = 0

    def should_observe_token_queries(
        self, phase: str, decoded_tokens_before_step: int
    ) -> int:
        facts: dict[str, str | int] = {
            "phase": phase,
            "decoded_tokens_before_step": decoded_tokens_before_step,
        }
        self.observe_calls.append(facts)
        result = self.observe(facts) if callable(self.observe) else self.observe
        return int(result)

    def observe_token_queries(self, layer_queries: Mapping[str, torch.Tensor]) -> None:
        self.observation_batches.append(tuple(layer_queries))
        for layer_name, query in layer_queries.items():
            self.observations.setdefault(layer_name, []).append(query.clone())

    def should_compact_kv(
        self, phase: str, resident_kv_tokens: int, decoded_tokens_before_step: int
    ) -> bool:
        facts: dict[str, str | int] = {
            "phase": phase,
            "resident_kv_tokens": resident_kv_tokens,
            "decoded_tokens_before_step": decoded_tokens_before_step,
        }
        self.compact_calls.append(facts)
        return (
            self.compact_now(facts) if callable(self.compact_now) else self.compact_now
        )

    def select_kept_token_positions(
        self, kv_by_layer: Mapping[str, KVReadView]
    ) -> dict[str, torch.Tensor]:
        self.selection_calls += 1
        kept = self.kept(kv_by_layer) if callable(self.kept) else self.kept
        if isinstance(kept, dict):
            return {
                name: torch.as_tensor(
                    kept[name], dtype=torch.long, device=view.get_keys().device
                ).T.contiguous()
                for name, view in kv_by_layer.items()
            }
        return {
            name: torch.as_tensor(kept, dtype=torch.long, device=view.get_keys().device)
            .unsqueeze(1)
            .expand(-1, view.get_keys().shape[1])
            .clone()
            for name, view in kv_by_layer.items()
        }


def _install_algorithms(
    monkeypatch: pytest.MonkeyPatch, algorithms: dict[str, _FakeAlgorithm]
) -> None:
    monkeypatch.setattr(
        worker_mod,
        "build_token_drop_algorithm",
        lambda spec: algorithms[spec.config["instance"]],
    )


def _state(
    request_id: str,
    instance: str,
    *,
    resident: int,
    num_new: int = 1,
    decoded: int = 1,
    is_decode: bool = True,
    worker_row: int = 0,
) -> LMCacheMPTokenDropRequestState:
    return LMCacheMPTokenDropRequestState(
        request_id=request_id,
        physical_block_ids=None,
        algorithm="fake",
        config={"instance": instance},
        resident_kv_tokens=resident,
        phase=("decode" if is_decode else "prefill"),
        num_decoded_tokens=decoded,
        num_new_tokens=num_new,
        worker_row=worker_row,
    )


def _new_cache(
    num_blocks: int, *, dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    return {
        name: torch.randn(
            num_blocks,
            2,
            BLOCK_SIZE,
            KV_HEADS,
            HEAD_DIM,
            device="cuda",
            dtype=dtype,
        )
        for name in LAYER_NAMES
    }


def _metadata(
    block_rows: list[list[int]], query_lens: list[int], device: str = "cuda"
) -> FlashAttentionMetadata:
    starts = [0]
    for length in query_lens:
        starts.append(starts[-1] + length)
    max_blocks = max(len(row) for row in block_rows)
    padded = [row + [0] * (max_blocks - len(row)) for row in block_rows]
    # Cascade fields were removed in newer vLLM. The CPU quarantine tests
    # exercise the worker contract without requiring pinned native execution.
    cascade_kwargs = (
        dict(
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )
        if "use_cascade" in inspect.signature(FlashAttentionMetadata).parameters
        else {}
    )
    return FlashAttentionMetadata(
        num_actual_tokens=starts[-1],
        max_query_len=max(query_lens),
        query_start_loc=torch.tensor(starts, device=device),
        max_seq_len=max(query_lens),
        seq_lens=torch.tensor(query_lens, device=device),
        block_table=torch.tensor(padded, device=device),
        slot_mapping=torch.zeros(starts[-1], device=device, dtype=torch.int32),
        **cascade_kwargs,
    )


def _prepare_worker_step(
    worker: TokenDropWorker,
    metadata: FlashAttentionMetadata,
    states: list[LMCacheMPTokenDropRequestState],
    layer_names: list[str] = LAYER_NAMES,
) -> dict[str, SimpleNamespace]:
    layers = {
        name: SimpleNamespace(
            layer_name=name,
            impl=SimpleNamespace(forward=lambda layer, query, *args, **kwargs: query),
        )
        for name in layer_names
    }
    worker.prepare_forward(
        SimpleNamespace(attn_metadata={"group": metadata}, no_compile_layers=layers),
        states,
    )
    return layers


def _layout_only_cache() -> SimpleNamespace:
    # CPU tests exercise orchestration, not native KV reads or writes.
    return SimpleNamespace(
        ndim=5,
        shape=(4, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM),
        device=SimpleNamespace(type="cuda"),
        dtype=torch.bfloat16,
    )


def _idle_context() -> SimpleNamespace:
    return SimpleNamespace(attn_metadata=None, no_compile_layers={})


def _slots(block_ids: list[int], length: int) -> torch.Tensor:
    positions = torch.arange(length, device="cuda")
    blocks = torch.tensor(block_ids, device="cuda")
    return blocks[positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE


def _read_slots(
    cache: torch.Tensor, slots: torch.Tensor, kv_index: int
) -> torch.Tensor:
    return cache[:, kv_index][
        slots // BLOCK_SIZE,
        slots % BLOCK_SIZE,
    ]


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_query_observation_forwards_full_request_step_even_for_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(observe=2, compact=False)
    _install_algorithms(monkeypatch, {"a": algorithm})

    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))

    # Row 0 is a normal request with two tokens; token-drop request is sparse row 1.
    metadata = _metadata([[0], [1, 2]], [2, 3])
    _prepare_worker_step(
        worker,
        metadata,
        [_state("td", "a", resident=7, worker_row=1, num_new=3, is_decode=False)],
    )

    query = torch.arange(
        5 * Q_HEADS * HEAD_DIM,
        device="cuda",
        dtype=torch.float32,
    ).view(5, Q_HEADS, HEAD_DIM)
    for name in LAYER_NAMES:
        worker.capture_query(name, query)

    assert worker.compact() == {}
    assert algorithm.observation_batches == [tuple(LAYER_NAMES)]

    for name in LAYER_NAMES:
        assert len(algorithm.observations[name]) == 1
        assert torch.equal(algorithm.observations[name][0], query[3:5])


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("captured", [[], [LAYER_NAMES[0]]])
def test_incomplete_query_capture_falls_back_without_kv_mutation(
    monkeypatch: pytest.MonkeyPatch, captured: list[str]
) -> None:
    algorithm = _FakeAlgorithm(kept=[0, 2, 4, 6], observe=True, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    caches = _new_cache(4)
    before = {name: cache.clone() for name, cache in caches.items()}
    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([[3, 1]], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )

    for name in captured:
        worker.capture_query(name, torch.randn(1, Q_HEADS, HEAD_DIM, device="cuda"))

    assert worker.compact() == {}
    assert algorithm.observation_batches == []
    assert algorithm.selection_calls == 0
    for name, cache in caches.items():
        assert torch.equal(cache, before[name])


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_attention_forward_hook_captures_query_and_restores_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithms = {"a": _FakeAlgorithm(observe=True), "b": _FakeAlgorithm(observe=True)}
    _install_algorithms(monkeypatch, algorithms)
    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    states = [
        _state("a", "a", resident=1, worker_row=0),
        _state("b", "b", resident=1, worker_row=2),
    ]
    originals = {}
    layers = {}
    for name in LAYER_NAMES:

        def original_forward(
            attn_layer: object,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: object,
            metadata: object,
        ) -> torch.Tensor:
            return query + 1

        originals[name] = original_forward
        layers[name] = SimpleNamespace(
            layer_name=name, impl=SimpleNamespace(forward=original_forward)
        )
    metadata = _metadata([[1], [2], [3]], [1, 1, 1])
    worker.prepare_forward(
        SimpleNamespace(attn_metadata={"group": metadata}, no_compile_layers=layers),
        states,
    )
    query = torch.arange(
        4 * Q_HEADS * HEAD_DIM, device="cuda", dtype=torch.float32
    ).reshape(4, Q_HEADS, HEAD_DIM)
    for name, layer in layers.items():
        assert layer.impl.forward is not originals[name]
        assert torch.equal(
            layer.impl.forward(layer, query, query, query, None, metadata), query + 1
        )
    assert worker.compact() == {}
    for name, layer in layers.items():
        assert layer.impl.forward is originals[name]
        assert torch.equal(algorithms["a"].observations[name][0], query[0:1])
        assert torch.equal(algorithms["b"].observations[name][0], query[2:3])


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_idle_step_skips_attention_metadata_and_worker_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(observe=False, compact=False)
    _install_algorithms(monkeypatch, {"a": algorithm})

    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    state = _state("td", "a", resident=8, worker_row=0)
    forward_context = SimpleNamespace(
        attn_metadata=None,
        no_compile_layers={},
    )

    worker.prepare_forward(forward_context, [state])

    assert worker.compact() == {}
    assert len(algorithm.observe_calls) == 1
    assert len(algorithm.compact_calls) == 1


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_compaction_does_not_depend_on_query_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(kept=[0, 2, 4, 6], observe=False, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    state = _state("td", "a", resident=8, worker_row=0)
    forward_context = SimpleNamespace(
        attn_metadata={"group": _metadata([[3, 1]], [1])},
        no_compile_layers={},
    )

    worker.prepare_forward(forward_context, [state])
    assert worker.compact() == {"td": 4}
    assert algorithm.observations == {}
    assert len(algorithm.compact_calls) == 1


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compaction_applies_algorithm_positions_on_cuda(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    kept = [1, 3, 4, 7]
    algorithm = _FakeAlgorithm(kept=kept, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    caches = _new_cache(4, dtype=dtype)
    original = {name: cache.clone() for name, cache in caches.items()}
    block_ids = [3, 1]
    source_slots = _slots(block_ids, 8)[kept]
    destination_slots = _slots(block_ids, 8)[: len(kept)]

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )

    assert worker.compact() == {"td": 4}
    for name in LAYER_NAMES:
        for kv_index in (0, 1):
            assert torch.equal(
                _read_slots(caches[name], destination_slots, kv_index),
                _read_slots(original[name], source_slots, kv_index),
            )


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_repeated_compaction_uses_current_physical_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(kept=[1, 3, 4, 7], compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    caches = _new_cache(4)
    original = {name: cache.clone() for name, cache in caches.items()}
    block_ids = [3, 1]
    original_slots = _slots(block_ids, 8)

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)

    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )
    assert worker.compact() == {"td": 4}

    algorithm.kept = [1, 3]
    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=4, worker_row=0, num_new=1)],
    )
    assert worker.compact() == {"td": 2}

    destination_slots = original_slots[:2]
    expected_sources = original_slots[[3, 7]]
    for name in LAYER_NAMES:
        for kv_index in (0, 1):
            assert torch.equal(
                _read_slots(caches[name], destination_slots, kv_index),
                _read_slots(original[name], expected_sources, kv_index),
            )


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_drop_first_shifts_across_shuffled_block_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept = list(range(1, 12))
    algorithm = _FakeAlgorithm(kept=kept, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    caches = _new_cache(5)
    original = {name: cache.clone() for name, cache in caches.items()}
    block_ids = [2, 0, 4]
    slots = _slots(block_ids, 12)

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=12, worker_row=0, num_new=1)],
    )

    assert worker.compact() == {"td": 11}
    for name in LAYER_NAMES:
        for kv_index in (0, 1):
            assert torch.equal(
                _read_slots(caches[name], slots[:11], kv_index),
                _read_slots(original[name], slots[1:], kv_index),
            )


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_two_algorithms_compact_independently_in_same_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithms = {
        "a": _FakeAlgorithm(kept=[0, 2, 4, 6], compact=True),
        "b": _FakeAlgorithm(kept=[1, 3, 5], compact=True),
    }
    _install_algorithms(monkeypatch, algorithms)

    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(6))
    _prepare_worker_step(
        worker,
        _metadata([[4, 1], [3, 2]], [1, 1]),
        [
            _state("a", "a", resident=8, worker_row=0, num_new=1),
            _state("b", "b", resident=8, worker_row=1, num_new=1),
        ],
    )

    assert worker.compact() == {"a": 4, "b": 3}


def test_algorithm_is_request_scoped_and_resettable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _FakeAlgorithm()
    second = _FakeAlgorithm()
    created = [first, second]
    monkeypatch.setattr(
        worker_mod, "build_token_drop_algorithm", lambda _spec: created.pop(0)
    )
    worker = TokenDropWorker()
    worker.register_kv_caches({"layer": _layout_only_cache()})
    state = _state("req", "unused", resident=8)
    worker.prepare_forward(_idle_context(), [state])
    worker.prepare_forward(_idle_context(), [state])
    assert len(first.observe_calls) == 2
    assert len(second.observe_calls) == 0
    worker.drop_requests({"req"})
    worker.prepare_forward(_idle_context(), [state])
    assert len(first.observe_calls) == 2
    assert len(second.observe_calls) == 1
    assert not created


def test_normal_registration_does_not_require_token_drop_layout() -> None:
    worker = TokenDropWorker()
    worker.register_kv_caches({"layer": torch.empty(2, 8, 4, 1, 8)})
    assert worker.compact() == {}
    with pytest.raises(ValueError, match="FlashAttention KV shaped"):
        worker.prepare_forward(_idle_context(), [_state("td", "a", resident=8)])


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_token_drop_accepts_noncontiguous_kv_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backing = torch.empty(
        2, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM * 2, device="cuda", dtype=torch.bfloat16
    )
    noncontiguous = backing[..., ::2]
    assert not noncontiguous.is_contiguous()
    algorithm = _FakeAlgorithm()
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches({"layer": noncontiguous})
    worker.prepare_forward(_idle_context(), [_state("td", "a", resident=8)])
    assert len(algorithm.observe_calls) == 1
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_algorithm_selection_failure_skips_unsafe_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Rejecting(_FakeAlgorithm):
        def select_kept_token_positions(
            self, layer_keys: Mapping[str, KVReadView]
        ) -> dict[str, torch.Tensor]:
            raise RuntimeError("algorithm selection failed")

    algorithm = _Rejecting(compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})

    worker = TokenDropWorker()
    caches = _new_cache(4)
    original = {name: cache.clone() for name, cache in caches.items()}
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([[3, 1]], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )

    assert worker.compact() == {}
    assert all(torch.equal(caches[name], original[name]) for name in LAYER_NAMES)
    # A failed plugin may have mutated Q history. Never reuse that algorithm.
    calls_before = len(algorithm.compact_calls)
    worker.prepare_forward(SimpleNamespace(), [_state("td", "a", resident=8)])
    assert worker.compact() == {}
    assert len(algorithm.compact_calls) == calls_before
    worker.drop_requests({"td"})
    _prepare_worker_step(
        worker, _metadata([[3, 1]], [1]), [_state("td", "a", resident=8)]
    )
    assert len(algorithm.compact_calls) == calls_before + 1
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_per_layer_per_head_ordered_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    kept = {
        "layer.0": [[6, 2, 7], [5, 1, 3]],
        "layer.1": [[0, 7, 2], [4, 1, 6]],
    }
    algorithm = _FakeAlgorithm(kept=kept, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    caches = _new_cache(4)
    originals = {name: cache.clone() for name, cache in caches.items()}
    block_ids = [3, 1]
    slots = _slots(block_ids, 8)

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )
    assert worker.compact() == {"td": 3}
    for name in LAYER_NAMES:
        for plane in (0, 1):
            for head in range(KV_HEADS):
                actual = _read_slots(caches[name], slots[:3], plane)[:, head]
                expected = _read_slots(originals[name], slots, plane)[
                    kept[name][head], head
                ]
                assert torch.equal(actual, expected)


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("seed", [3, 19, 71, 109])
def test_random_per_head_positions_match_offline_reference(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Offline: valid, unsorted per-head selections preserve exact GPU KV."""
    generator = torch.Generator().manual_seed(seed)
    kept = {
        layer: [
            torch.randperm(8, generator=generator)[:4].tolist() for _ in range(KV_HEADS)
        ]
        for layer in LAYER_NAMES
    }
    # All content-level position checks happen offline, not in the serving path.
    for indices_by_head in kept.values():
        for indices in indices_by_head:
            assert len(indices) == len(set(indices)) == 4
            assert all(0 <= index < 8 for index in indices)

    algorithm = _FakeAlgorithm(kept=kept, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    caches = _new_cache(6)
    originals = {name: cache.clone() for name, cache in caches.items()}
    block_ids = [4, 1]
    slots = _slots(block_ids, 8)

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([block_ids], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )
    assert worker.compact() == {"td": 4}
    for layer in LAYER_NAMES:
        for plane in (0, 1):
            for head, chosen in enumerate(kept[layer]):
                expected = _read_slots(originals[layer], slots, plane)[chosen, head]
                actual = _read_slots(caches[layer], slots[:4], plane)[:, head]
                assert torch.equal(actual, expected)


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_observation_error_falls_back_before_any_kv_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(kept=[0, 2, 4], observe=True, compact=True)
    monkeypatch.setattr(
        algorithm,
        "observe_token_queries",
        lambda *_: (_ for _ in ()).throw(ValueError("bad Q observation")),
    )
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    caches = _new_cache(3)
    before = {name: cache.clone() for name, cache in caches.items()}
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([[0, 1]], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )
    for layer_name in LAYER_NAMES:
        worker.capture_query(
            layer_name,
            torch.randn(1, Q_HEADS, HEAD_DIM, device="cuda"),
        )
    assert worker.compact() == {}
    for name, cache in caches.items():
        assert torch.equal(cache, before[name])


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_post_write_gpu_compaction_failure_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(kept=[1, 3, 4, 7], compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    caches = _new_cache(4)
    original = {name: cache.clone() for name, cache in caches.items()}

    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    _prepare_worker_step(
        worker,
        _metadata([[3, 1]], [1]),
        [_state("td", "a", resident=8, worker_row=0, num_new=1)],
    )

    original_compact = worker_mod.PagedKVSequenceView.compact_kv_in_place
    wrote = []

    def write_then_fail(self, kept_positions: torch.Tensor) -> None:
        original_compact(self, kept_positions)
        wrote.append(True)
        raise RuntimeError("injected post-write failure")

    monkeypatch.setattr(
        worker_mod.PagedKVSequenceView,
        "compact_kv_in_place",
        write_then_fail,
    )

    with pytest.raises(RuntimeError, match="injected post-write failure"):
        worker.compact()

    assert wrote
    assert any(not torch.equal(cache, original[name]) for name, cache in caches.items())


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_failed_observation_planning_leaves_no_backend_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(observe=True, compact=False)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    state = _state("td", "a", resident=8, worker_row=7)

    # Row 7 is absent from query_start_loc; preparation must fail.
    def original(*args: object, **kwargs: object) -> None:
        return None

    layers = {
        name: SimpleNamespace(impl=SimpleNamespace(forward=original))
        for name in LAYER_NAMES
    }
    context = SimpleNamespace(
        attn_metadata={"group": _metadata([[3, 1]], [1])},
        no_compile_layers=layers,
    )
    with pytest.raises(ValueError, match="segmentation mismatch"):
        worker.prepare_forward(context, [state])
    assert all(layer.impl.forward is original for layer in layers.values())
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_finished_compaction_clears_step_and_restores_query_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(kept=[0, 2, 4, 6], observe=1, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    state = _state("td", "a", resident=8, worker_row=0)
    layers = {}
    originals = {}
    for name in LAYER_NAMES:

        def original(
            attn: object,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: object,
            attn_metadata: object,
        ) -> torch.Tensor:
            return query

        layers[name] = SimpleNamespace(
            layer_name=name, impl=SimpleNamespace(forward=original)
        )
        originals[name] = original
    context = SimpleNamespace(
        attn_metadata={"group": _metadata([[3, 1]], [1])},
        no_compile_layers=layers,
    )
    worker.prepare_forward(context, [state])
    assert all(layers[name].impl.forward is not originals[name] for name in layers)
    query = torch.ones(1, Q_HEADS, HEAD_DIM, device="cuda")
    for name, layer in layers.items():
        layer.impl.forward(
            layer, query, query, query, None, context.attn_metadata["group"]
        )
    assert worker.compact() == {"td": 4}
    assert all(layers[name].impl.forward is originals[name] for name in layers)
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_reject_negative_observation_before_installing_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(observe=-1, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    with pytest.raises(ValueError, match="invalid Q observation count"):
        worker.prepare_forward(
            SimpleNamespace(attn_metadata=None, no_compile_layers={}),
            [_state("td", "a", resident=8, worker_row=0)],
        )
    assert worker.compact() == {}


def test_observation_error_quarantines_algorithm_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These CPU tests use fake attention forwards, not a native runner.
    monkeypatch.setattr(_vllm_version, "__version__", "0.25.1")

    class PartiallyMutating(_FakeAlgorithm):
        def __init__(self) -> None:
            super().__init__(observe=True, compact=True)
            self.history: list[Mapping[str, torch.Tensor]] = []

        def observe_token_queries(self, queries: Mapping[str, torch.Tensor]) -> None:
            self.history.append(
                {name: query.clone() for name, query in queries.items()}
            )
            raise ValueError("partial observation failure")

    algorithm = PartiallyMutating()
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches({"layer.0": _layout_only_cache()})
    monkeypatch.setattr(worker_mod, "current_stream", lambda device: None)
    monkeypatch.setattr(worker_mod, "synchronize_stream", lambda *args: None)
    state = _state("td", "a", resident=8)
    metadata = _metadata([[1, 2]], [1], device="cpu")
    _prepare_worker_step(worker, metadata, [state], ["layer.0"])
    worker.capture_query("layer.0", torch.ones(1, Q_HEADS, HEAD_DIM))
    assert worker.compact() == {}
    assert len(algorithm.history) == 1
    assert algorithm.selection_calls == 0
    worker.prepare_forward(SimpleNamespace(), [state])
    assert worker.compact() == {}
    assert len(algorithm.observe_calls) == 1
    worker.drop_requests({"td"})
    _prepare_worker_step(worker, metadata, [state], ["layer.0"])
    assert len(algorithm.observe_calls) == 2
    worker.capture_query("layer.0", torch.ones(1, Q_HEADS, HEAD_DIM))
    assert worker.compact() == {}
    assert len(algorithm.history) == 2


def test_incomplete_query_capture_quarantines_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These CPU tests use fake attention forwards, not a native runner.
    monkeypatch.setattr(_vllm_version, "__version__", "0.25.1")
    algorithm = _FakeAlgorithm(observe=True, compact=True)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches({name: _layout_only_cache() for name in LAYER_NAMES})
    state = _state("td", "a", resident=8)
    metadata = _metadata([[1, 2]], [1], device="cpu")
    _prepare_worker_step(worker, metadata, [state])
    worker.capture_query("layer.0", torch.ones(1, Q_HEADS, HEAD_DIM))
    assert worker.compact() == {}
    assert algorithm.observation_batches == []
    assert algorithm.selection_calls == 0
    worker.prepare_forward(SimpleNamespace(), [state])
    assert worker.compact() == {}
    assert len(algorithm.observe_calls) == 1


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compatible_kv_cache_dtype_accepted(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    algorithm = _FakeAlgorithm()
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    kv = torch.empty(2, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, device="cuda", dtype=dtype)
    worker.register_kv_caches({"layer": kv})
    worker.prepare_forward(_idle_context(), [_state("td", "a", resident=8)])
    assert len(algorithm.observe_calls) == 1
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn])
def test_unsupported_kv_cache_dtype_rejected(dtype: torch.dtype) -> None:
    worker = TokenDropWorker()
    kv = torch.empty(2, 2, BLOCK_SIZE, KV_HEADS, HEAD_DIM, device="cuda", dtype=dtype)
    worker.register_kv_caches({"layer": kv})
    with pytest.raises(ValueError, match="FP16 or BF16 KV"):
        worker.prepare_forward(_idle_context(), [_state("td", "a", resident=8)])
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
@pytest.mark.parametrize("mixed_metadata", [False, True])
@pytest.mark.parametrize("observe, compact", [(True, True), (False, False)])
def test_worker_rejects_non_flash_attention_metadata_before_hooks(
    monkeypatch: pytest.MonkeyPatch, mixed_metadata: bool, observe: bool, compact: bool
) -> None:
    algorithm = _FakeAlgorithm(observe=observe, compact=compact)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches(_new_cache(4))
    request_state = _state("td", "a", resident=8)
    unsupported = SimpleNamespace(
        num_actual_tokens=1, use_cascade=False, slot_mapping=torch.zeros(1)
    )
    attn = {"first": _metadata([[3, 1]], [1])} if mixed_metadata else {}
    attn["unsupported"] = unsupported
    context = SimpleNamespace(
        attn_metadata=attn,
        no_compile_layers={},
    )
    with pytest.raises(ValueError, match="requires FlashAttention metadata"):
        worker.prepare_forward(context, [request_state])
    assert worker.compact() == {}


@pytest.mark.skipif(torch_device_type != "cuda", reason="CUDA required")
def test_plugin_cannot_mutate_native_kv_through_selection_interface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm = _FakeAlgorithm(observe=False, compact=True)
    caches = _new_cache(4)
    original = {name: cache.clone() for name, cache in caches.items()}

    def reject_selection(views: Mapping[str, KVReadView]) -> None:
        for view in views.values():
            assert not hasattr(view, "compact_kv_in_place")
            view.get_keys().zero_()
            view.get_values().zero_()
        raise ValueError("injected selection failure")

    monkeypatch.setattr(algorithm, "select_kept_token_positions", reject_selection)
    _install_algorithms(monkeypatch, {"a": algorithm})
    worker = TokenDropWorker()
    worker.register_kv_caches(caches)
    worker.prepare_forward(
        SimpleNamespace(
            attn_metadata={"group": _metadata([[3, 1]], [1])},
            no_compile_layers={},
        ),
        [_state("td", "a", resident=8, worker_row=0)],
    )
    assert worker.compact() == {}
    for name, cache in caches.items():
        assert torch.equal(cache, original[name])


def test_worker_activation_rejects_unsupported_runner_or_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported native integration fails before installing a runner hook."""
    monkeypatch.setattr(_vllm_version, "__version__", "0.26.0")
    with pytest.raises(RuntimeError, match="Token dropping requires"):
        TokenDropWorker().install_addressing_hooks()

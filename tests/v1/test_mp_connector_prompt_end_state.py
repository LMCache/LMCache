# SPDX-License-Identifier: Apache-2.0
"""``lmcache.mp.store_prompt_end_state_only``: store an align-mode Mamba
group's state only at the prompt end, not at every scheduler step."""

# Standard
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.config import KVTransferConfig, VllmConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402
from vllm.v1.utils import ConstantList  # noqa: E402

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestTracker,
)

CHUNK = 128
BLOCK = 16
# Engine group 0: attention, 16 tokens per block. Engine group 1: align-mode
# Mamba state, one block per chunk.
ATTN, MAMBA = 0, 1
PROMPT = 677
# Prefill steps as (tokens, Mamba state block); each step's state lands on the
# last Mamba block it advanced, the slots it skipped stay null (0).
STEPS = [(256, 501), (256, 503), (128, 504), (37, 505)]
ALIGNED_STEPS = [(128, 501), (256, 503), (128, 504)]
# The last step runs past 512 and 640 at once: a backend that checkpoints
# inside a step leaves those slots null and offers the state at 640 apart.
CHECKPOINT_STEPS = [(256, 501), (421, 505)]
CKPT = 900
ON: dict[str, object] = {"lmcache.mp.store_prompt_end_state_only": True}


@dataclass
class FullAttentionSpec:
    """Double for vLLM's spec, which LMCache detects by class name.

    Attributes:
        block_size: Tokens per block.
    """

    block_size: int


@dataclass
class MambaSpec:
    """Double for vLLM's spec, which LMCache detects by class name.

    Attributes:
        block_size: Tokens per block.
        mamba_cache_mode: vLLM's Mamba prefix-cache mode.
    """

    block_size: int
    mamba_cache_mode: str


def _request(prompt: int, num_tokens: int | None = None) -> SimpleNamespace:
    num_tokens = prompt if num_tokens is None else num_tokens
    return SimpleNamespace(
        request_id="req-0",
        resumable=False,
        status=RequestStatus.WAITING,
        num_computed_tokens=0,
        cache_salt="",
        prompt_token_ids=list(range(prompt)),
        all_token_ids=ConstantList(list(range(num_tokens))),
        num_prompt_tokens=prompt,
        mm_features=[],
        lora_request=None,
        sampling_params=SimpleNamespace(extra_args=None, max_tokens=None),
    )


def _step_blocks(done: int, end: int, state_block: int) -> tuple[list[int], list[int]]:
    """Blocks vLLM newly allocates for a step over tokens [done, end)."""
    new_mamba_slots = -(-end // CHUNK) - -(-done // CHUNK)
    return (
        list(range(-(-done // BLOCK), -(-end // BLOCK))),
        [0] * (new_mamba_slots - 1) + [state_block],
    )


def _store(
    prompt: int,
    steps: list[tuple[int, int]],
    groups: tuple[int, ...],
    *,
    num_tokens: int | None = None,
    save_decode_cache: bool = False,
    cap: int | None = None,
    hit: int = 0,
    offers: dict[int, dict[int, int]] | None = None,
) -> list[list[int]]:
    """Run ``GetStoreMetadata`` after each step and return the stored block
    IDs per group; ``hit`` is a chunk-aligned LMCache hit storing starts at,
    ``offers`` the states vLLM offers on every step."""
    tracker = LMCacheMPRequestTracker(_request(prompt, num_tokens))
    tracker.max_offload_tokens = cap
    tracker.num_lmcache_hit_tokens = hit
    tracker.increase_num_stored_tokens(hit)
    stored: list[list[int]] = [[], []]
    done = hit
    for num_new, state_block in steps:
        end = done + num_new
        tracker.append_block_ids(
            _step_blocks(0 if done == hit else done, end, state_block)
        )
        tracker.increase_num_scheduled_tokens(num_new)
        done = end
        meta = LMCacheMPRequestMetadata.GetStoreMetadata(
            tracker,
            CHUNK,
            [BLOCK, CHUNK],
            save_decode_cache=save_decode_cache,
            prompt_end_state_groups=groups,
            boundary_state_blocks=offers or {},
        )
        if meta is not None:
            for group, ids in enumerate(meta.op.block_ids):
                stored[group].extend(ids)
    return stored


@pytest.mark.parametrize(
    "prompt, steps, kwargs, expected",
    [
        (PROMPT, STEPS, {}, [0, 0, 0, 0, 504]),
        # Chunk-aligned prompt: a resend's lookup stops at the chunk before.
        (512, ALIGNED_STEPS, {}, [0, 0, 503, 504]),
        # Chunks past the prompt (save_decode_cache) are not touched.
        (
            200,
            [(128, 501), (72, 502), (184, 503)],
            {"num_tokens": 384, "save_decode_cache": True},
            [501, 502, 503],
        ),
        # A cap below both kept chunks keeps every step's state ...
        (PROMPT, STEPS, {"cap": 512}, [0, 501, 0, 503]),
        # ... a cap between them leaves the earlier kept chunk last.
        (512, ALIGNED_STEPS, {"cap": 400}, [0, 0, 503]),
        (100, [(100, 501)], {}, []),
        # Chunk ends count from 0 when storing starts at a hit.
        (PROMPT, STEPS[1:], {"hit": 256}, [0, 0, 504]),
        # A null kept slot takes the state vLLM offered for its end ...
        (PROMPT, CHECKPOINT_STEPS, {"offers": {640: {MAMBA: CKPT}}}, [0] * 4 + [CKPT]),
        (
            512,
            [(256, 501), (256, 505)],
            {"offers": {384: {MAMBA: CKPT}}},
            [0, 0, CKPT, 505],
        ),
        # ... but not one offered elsewhere, nor over a slot holding a state.
        (PROMPT, CHECKPOINT_STEPS, {"offers": {512: {MAMBA: CKPT}}}, [0] * 5),
        (PROMPT, STEPS, {"offers": {640: {MAMBA: CKPT}}}, [0, 0, 0, 0, 504]),
    ],
)
def test_only_prompt_end_chunks_keep_a_state(
    prompt: int,
    steps: list[tuple[int, int]],
    kwargs: dict[str, Any],
    expected: list[int],
) -> None:
    """Only the prompt-end chunks keep a Mamba state; attention is unchanged."""
    stored = _store(prompt, steps, (MAMBA,), **kwargs)

    assert stored[MAMBA] == expected
    assert stored[ATTN] == _store(prompt, steps, (), **kwargs)[ATTN]


def test_switch_off_stores_every_step_state() -> None:
    """Off, full chunks read the block table only, as before."""
    offers = {640: {MAMBA: CKPT}}
    assert _store(PROMPT, STEPS, ())[MAMBA] == [0, 501, 0, 503, 504]
    assert _store(PROMPT, CHECKPOINT_STEPS, (), offers=offers)[MAMBA] == [
        0,
        501,
        0,
        0,
        0,
    ]


def _construct_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    extra_config: dict[str, object],
    num_speculative_tokens: int = 0,
    mamba: bool = True,
    mamba_block: int = CHUNK,
    hash_block: int = CHUNK,
) -> LMCacheMPConnector:
    """Build an attention + align-mode Mamba scheduler connector through
    ``__init__``, with the server-facing pieces replaced.

    Args:
        monkeypatch: Replaces the server-facing pieces.
        extra_config: The connector's extra config.
        num_speculative_tokens: Draft tokens per step.
        mamba: Whether the model has the align-mode Mamba group.
        mamba_block: Tokens per Mamba block.
        hash_block: vLLM's prefix-cache hash block size.
    """
    scheduler_adapter = MagicMock(lmcache_tokens_per_chunk=CHUNK)
    scheduler_adapter.check_lookup_result.return_value = 0
    monkeypatch.setattr(
        connector_mod, "LMCacheMPSchedulerAdapter", lambda **kwargs: scheduler_adapter
    )
    monkeypatch.setattr(connector_mod, "print_banner_once", MagicMock())
    monkeypatch.setattr(connector_mod, "vllm_layout_hints", lambda config: {})
    monkeypatch.setattr(
        "vllm.v1.core.kv_cache_utils.resolve_kv_cache_block_sizes",
        lambda kv_cache_config, vllm_config: (CHUNK, hash_block),
    )
    groups = [
        SimpleNamespace(layer_names=["attn"], kv_cache_spec=FullAttentionSpec(BLOCK)),
        SimpleNamespace(
            layer_names=["mamba"],
            kv_cache_spec=MambaSpec(block_size=mamba_block, mamba_cache_mode="align"),
        ),
    ]
    kv_cache_config = SimpleNamespace(
        has_mamba_layers=mamba, kv_cache_groups=groups[: 2 if mamba else 1]
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="test-model", use_mla=False),
        parallel_config=SimpleNamespace(
            world_size=1, rank=0, tensor_parallel_size=1, pipeline_parallel_size=1
        ),
        cache_config=SimpleNamespace(
            block_size=BLOCK,
            enable_prefix_caching=True,
            mamba_cache_mode="align" if mamba else "none",
        ),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=2 * CHUNK
        ),
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
            if num_speculative_tokens
            else None
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra_config,
        ),
    )
    return LMCacheMPConnector(
        cast(VllmConfig, vllm_config),
        KVConnectorRole.SCHEDULER,
        kv_cache_config,  # type: ignore[arg-type]
    )


def _schedule(
    num_tokens: int,
    block_ids: tuple[list[int], ...],
    *,
    new: bool,
    computed: int,
    offloads: list[tuple[int, int, int]],
) -> SchedulerOutput:
    """One step of ``req-0`` with vLLM's ``(group, block, boundary)`` offers."""
    return cast(
        SchedulerOutput,
        SimpleNamespace(
            scheduled_new_reqs=(
                [
                    SimpleNamespace(
                        req_id="req-0",
                        block_ids=block_ids,
                        num_computed_tokens=computed,
                    )
                ]
                if new
                else []
            ),
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[] if new else ["req-0"],
                new_block_ids=[] if new else [block_ids],
                resumed_req_ids=set(),
                num_computed_tokens=[] if new else [computed],
            ),
            num_scheduled_tokens={"req-0": num_tokens},
            total_num_scheduled_tokens=num_tokens,
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={"req-0": offloads}
            ),
        ),
    )


# Per step index, vLLM's offers in the connector tests: a checkpoint (and a
# state inside the last chunk) on the last step, or vLLM's own block-table
# state at every full Mamba block it caches, decode included.
CHECKPOINT = {1: [(MAMBA, CKPT, 640)]}
CHECKPOINT_AND_TAIL = {1: [(MAMBA, CKPT, 640), (MAMBA, CKPT + 1, 672)]}
OWN_BLOCKS = {1: [(MAMBA, 501, 256)], 2: [(MAMBA, 503, 512)], 4: [(MAMBA, 505, 768)]}


@pytest.mark.parametrize(
    "extra_config, steps, offloads, kwargs, expected, pinned",
    [
        ({}, STEPS, {}, {}, [0, 501, 0, 503, 504], []),
        (
            {"lmcache.mp.store_prompt_end_state_only": False},
            STEPS,
            {},
            {},
            [0, 501, 0, 503, 504],
            [],
        ),
        (ON, STEPS, {}, {}, [0, 0, 0, 0, 504], []),
        # The offered checkpoint is stored and pinned until the request is sent.
        (ON, CHECKPOINT_STEPS, CHECKPOINT, {}, [0, 0, 0, 0, CKPT], [CKPT]),
        # vLLM's own block-table blocks are offered too; they need no pin.
        (
            {**ON, "lmcache.mp.save_decode_cache": True},
            STEPS + [(91, 505)],
            OWN_BLOCKS,
            {"num_tokens": PROMPT + 91},
            [0, 0, 0, 0, 504, 505],
            [],
        ),
        # Finer hash grid: the state inside the last chunk goes to the unfull
        # store; each store pins its block once.
        (
            {**ON, "lmcache.mp.save_unfull_chunk": True},
            CHECKPOINT_STEPS,
            CHECKPOINT_AND_TAIL,
            {"hash_block": BLOCK},
            [0, 0, 0, 0, CKPT, CKPT + 1],
            [CKPT, CKPT + 1],
        ),
    ],
)
def test_connector_stores_and_pins_prompt_end_states(
    monkeypatch: pytest.MonkeyPatch,
    extra_config: dict[str, object],
    steps: list[tuple[int, int]],
    offloads: dict[int, list[tuple[int, int, int]]],
    kwargs: dict[str, Any],
    expected: list[int],
    pinned: list[int],
) -> None:
    """Drive a request through the connector until it is sent: the Mamba
    blocks it stores, and the offered blocks pinned and released once each."""
    num_tokens = kwargs.pop("num_tokens", PROMPT)
    connector = _construct_scheduler(monkeypatch, extra_config, **kwargs)
    pool = MagicMock(blocks={block: f"block-{block}" for block in range(1000)})
    connector.bind_gpu_block_pool(pool)
    request = _request(PROMPT, num_tokens)
    connector.get_num_new_matched_tokens(request, 0)
    stored: list[int] = []
    done = 0
    for step, (num_new, state_block) in enumerate(steps):
        end = done + num_new
        block_ids = _step_blocks(done, end, state_block)
        if step == 0:
            connector.update_state_after_alloc(
                request, MagicMock(**{"get_block_ids.return_value": block_ids}), 0
            )
        metadata = connector.build_connector_meta(
            _schedule(
                num_new,
                block_ids,
                new=step == 0,
                computed=done,
                offloads=offloads.get(step, []),
            )
        )
        done = end
        for r_meta in metadata.requests:
            stored.extend(r_meta.op.block_ids[MAMBA])
    connector.request_finished(request, [])
    connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None,
            kv_connector_worker_meta=None,
            finished_sending={"req-0"},
        )
    )

    assert stored == expected
    for method in (pool.touch, pool.free_blocks):
        blocks = sorted(b for call in method.call_args_list for b in call.args[0])
        assert blocks == [f"block-{block}" for block in pinned]


@dataclass
class _OldSchedulerOutput:
    """vLLM scheduler output without boundary-state hand-off.

    Attributes:
        num_scheduled_tokens: Unused.
    """

    num_scheduled_tokens: int


@pytest.mark.parametrize(
    "extra_config, kwargs, error",
    [
        ({"lmcache.mp.store_prompt_end_state_only": "true"}, {}, "must be a boolean"),
        ({"lmcache.mp.store_prompt_end_state_only": 1}, {}, "must be a boolean"),
        (ON, {"num_speculative_tokens": 2}, "does not support speculative decoding"),
        ({**ON, "lmcache.mp.lazy_offload": True}, {}, "not support lmcache.mp.lazy"),
        (ON, {"mamba_block": CHUNK // 2}, "chunk size to equal the Mamba block size"),
        (ON, {"hash_block": BLOCK}, "needs lmcache.mp.save_unfull_chunk"),
        (ON, {"old_vllm": True}, "hands boundary states to connectors"),
        # The checks apply only with the switch on.
        ({"lmcache.mp.lazy_offload": True}, {}, None),
        ({}, {"num_speculative_tokens": 2}, None),
        ({**ON, "lmcache.mp.save_unfull_chunk": True}, {"hash_block": BLOCK}, None),
    ],
)
def test_switch_startup_checks(
    monkeypatch: pytest.MonkeyPatch,
    extra_config: dict[str, object],
    kwargs: dict[str, Any],
    error: str | None,
) -> None:
    """Configurations where the kept chunk could hold no state are refused."""
    if kwargs.pop("old_vllm", False):
        monkeypatch.setattr(connector_mod, "SchedulerOutput", _OldSchedulerOutput)
    if error is None:
        _construct_scheduler(monkeypatch, extra_config, **kwargs).shutdown()
        return
    with pytest.raises(ValueError, match=error):
        _construct_scheduler(monkeypatch, extra_config, **kwargs)


def test_switch_warns_without_align_mode_mamba_groups(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On a model with no align-mode Mamba group the switch does nothing."""
    monkeypatch.setattr(connector_mod.logger, "handlers", [caplog.handler])
    _construct_scheduler(monkeypatch, ON, mamba=False).shutdown()

    assert "store_prompt_end_state_only has no effect" in caplog.text

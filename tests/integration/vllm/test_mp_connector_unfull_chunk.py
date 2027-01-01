# SPDX-License-Identifier: Apache-2.0
"""The MP connector stores, finds and retrieves the unfull chunk."""

# Standard
from collections.abc import Sequence
from types import SimpleNamespace, UnionType
from typing import Union, cast, get_args, get_origin, get_type_hints
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.config import KVTransferConfig, VllmConfig  # noqa: E402
from vllm.config import cache as vllm_cache_config  # noqa: E402
from vllm.config.cache import CacheConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.utils import (  # noqa: E402
    KVOutputAggregator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.v1 import kv_cache_interface  # noqa: E402
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: E402
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402
from vllm.v1.utils import ConstantList  # noqa: E402

_GROUPS_HAVE_MANAGER_CONFIG = hasattr(kv_cache_interface, "KVCacheGroup")
if _GROUPS_HAVE_MANAGER_CONFIG:
    # Third Party
    from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
        FullAttentionManager,
        MambaManager,
    )

    _HAS_MAMBA_CACHE_MODE = (
        "mamba_cache_mode" in MambaManager.Params.__dataclass_fields__
    )
else:
    _HAS_MAMBA_CACHE_MODE = "mamba_cache_mode" in CacheConfig.__dataclass_fields__


def _supports_all_mode_mamba() -> bool:
    """Return whether the installed vLLM still accepts ``mamba_cache_mode='all'``."""
    if not _HAS_MAMBA_CACHE_MODE:
        return False
    mamba_cache_mode_type = getattr(vllm_cache_config, "MambaCacheMode", None)
    if mamba_cache_mode_type is None:
        mamba_cache_mode_type = get_type_hints(
            CacheConfig, localns=vars(vllm_cache_config)
        ).get("mamba_cache_mode")
    if mamba_cache_mode_type is None:
        raise AssertionError(
            "Unexpected vLLM CacheConfig schema: missing mamba_cache_mode"
        )
    candidates = (
        get_args(mamba_cache_mode_type)
        if get_origin(mamba_cache_mode_type) in (Union, UnionType)
        else (mamba_cache_mode_type,)
    )
    literals: list[object] = []
    for candidate in candidates:
        args = get_args(candidate)
        literals.extend(args if args else (candidate,))
    if not any(isinstance(val, str) for val in literals):
        raise AssertionError(
            f"Unexpected mamba_cache_mode schema: {mamba_cache_mode_type!r}"
        )
    return "all" in literals


_SUPPORTS_ALL_MODE_MAMBA = _supports_all_mode_mamba()

# The connector rejects align-mode Mamba with save_unfull_chunk on a vLLM
# that does not hand boundary states to connectors.
_HAS_BOUNDARY_STATE_HANDOFF = (
    "kv_connector_block_state" in SchedulerOutput.__dataclass_fields__
)

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    LMCacheMPWorkerMetadata,
    StorePins,
)
from tests.integration.vllm.test_mp_store_pins import (  # noqa: E402
    aggregate_worker_reports,
)

CHUNK = 128
PROMPT = 337
GRID = 16
# The prompt's last chunk starts at 256; its tail's boundary (a token count)
# is on the 16-token grid below the prompt's last token.
TAIL_BOUNDARY = (PROMPT - 1) // GRID * GRID
# Engine group 0: attention, 16 tokens per block. Engine group 1: Mamba
# state, one block per chunk.
GROUP_TOKENS_PER_BLOCK = [16, CHUNK]
MAMBA_BLOCKS = [500, 501, 502]
BOUNDARY_STATE_BLOCK = 900


def test_mamba_tail_boundary_is_where_vllm_offered_a_boundary_state():
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)

    ((meta, boundary_state_block_ids),) = (
        LMCacheMPRequestMetadata.GetUnfullChunkStoreMetadata(
            tracker,
            CHUNK,
            GROUP_TOKENS_PER_BLOCK,
            GRID,
            {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}},
            (1,),
        )
    )

    assert (meta.op.start, meta.op.end) == (2 * CHUNK, TAIL_BOUNDARY)
    # The Mamba block is vLLM's boundary-state snapshot, not the running block.
    assert meta.op.block_ids == [list(range(16, 21)), [BOUNDARY_STATE_BLOCK]]
    assert boundary_state_block_ids == [BOUNDARY_STATE_BLOCK]
    assert _store_tails(tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}}) == []


def test_prompt_ending_request_also_stores_its_exact_tail():
    """A disaggregated prefill ends at its prompt: its block table describes
    exactly P, where the decode resumes."""
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT)

    metas = _store_tails(tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}})

    assert [(meta.op.end, meta.op.block_ids[1]) for meta in metas] == [
        (TAIL_BOUNDARY, [BOUNDARY_STATE_BLOCK]),
        # The running Mamba block holds the state at P: nothing runs after.
        (PROMPT, MAMBA_BLOCKS[2:]),
    ]


def test_mamba_exact_tail_is_not_stored_under_speculative_decoding():
    """With speculative decoding, an align-mode Mamba model saves only the grid
    tail: draft tokens advance its running state block past the prompt end."""
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT)

    metas = _store_tails(
        tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}}, num_speculative_tokens=2
    )

    assert [(meta.op.end, meta.op.block_ids[1]) for meta in metas] == [
        (TAIL_BOUNDARY, [BOUNDARY_STATE_BLOCK]),
    ]


def test_attention_tails_are_stored_under_speculative_decoding():
    """An attention-only model saves both tails: draft tokens are written
    after the prompt, so the saved rows never change."""
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT)

    metas = _store_tails(
        tracker, {}, boundary_state_groups=(), num_speculative_tokens=2
    )

    assert [meta.op.end for meta in metas] == [TAIL_BOUNDARY, PROMPT]


def test_speculative_decoding_does_not_block_unfull_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unfull chunks can be turned on together with speculative decoding."""
    _construct_scheduler(monkeypatch, num_speculative_tokens=2)


@pytest.mark.skipif(
    not _SUPPORTS_ALL_MODE_MAMBA,
    reason="installed vLLM does not support mamba_cache_mode='all'",
)
def test_unfull_chunk_rejects_draft_tokens_for_all_mode_mamba(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside align mode vLLM offers no boundary-state snapshot, so a tail
    would read the running Mamba block that draft tokens advance."""
    with pytest.raises(ValueError, match="align-mode Mamba"):
        _construct_scheduler(
            monkeypatch, num_speculative_tokens=2, mamba_cache_mode="all"
        )


@pytest.mark.skipif(
    not _SUPPORTS_ALL_MODE_MAMBA,
    reason="installed vLLM does not support mamba_cache_mode='all'",
)
def test_unfull_chunk_accepts_all_mode_mamba_without_draft_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _construct_scheduler(monkeypatch, num_speculative_tokens=0, mamba_cache_mode="all")


@pytest.mark.skipif(
    not _HAS_BOUNDARY_STATE_HANDOFF,
    reason="installed vLLM does not hand boundary states to connectors",
)
def test_unfull_chunk_accepts_align_mode_mamba_with_draft_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Align-mode Mamba snapshots the boundary state, so unfull chunks work
    alongside speculative decoding on both pre- and post-#63830 vLLM."""
    connector = _construct_scheduler(
        monkeypatch, num_speculative_tokens=2, mamba_cache_mode="align"
    )
    assert connector._num_speculative_tokens == 2
    assert connector._boundary_state_groups == [1]
    pool = MagicMock()
    pool.blocks = {BOUNDARY_STATE_BLOCK: "boundary-state-block"}
    connector.bind_gpu_block_pool(pool)
    connector._delay_free_req_ids = set()
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT)
    scheduler_output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
            }
        )
    )
    metadata = MagicMock()

    connector._add_unfull_chunk_stores(scheduler_output, tracker, metadata)

    (r_meta,), _ = metadata.add_request_metadata.call_args
    assert (r_meta.op.start, r_meta.op.end) == (2 * CHUNK, TAIL_BOUNDARY)
    pool.touch.assert_called_once_with(["boundary-state-block"])


def test_exact_tail_waits_for_the_whole_prompt():
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT - 1)

    assert [meta.op.end for meta in _store_tails(tracker, {})] == []


def test_unaligned_apc_hit_stores_the_exact_tail():
    """A vLLM APC hit floored to the hit alignment (208 -> 128, the LCM of the
    block sizes, not the chunk grid) leaves the
    scheduled-plus-hits bound short of the prompt while the engine's projected
    position covers all of it: a request that ends at its prompt must still
    store its grid tail and its exact tail."""
    tracker = _tracker(max_tokens=1)
    tracker.num_vllm_hit_tokens = 208 // CHUNK * CHUNK
    tracker.num_lmcache_hit_tokens = CHUNK
    tracker.num_stored_tokens = CHUNK
    _schedule_step(tracker, PROMPT - 208, num_computed_tokens=208)
    metas = _store_tails(tracker, {}, ())
    assert [(meta.op.start, meta.op.end) for meta in metas] == [
        (2 * CHUNK, TAIL_BOUNDARY),
        (2 * CHUNK, PROMPT),
    ]


def test_unaligned_apc_hit_stores_the_exact_tail_with_boundary_states():
    """The recommended Mamba-hybrid configuration (boundary-state groups, hits
    floored to the prefix-match unit) hits the same short bound: the exact tail
    of a prompt-ending request must still be stored."""
    tracker = _tracker(max_tokens=1)
    tracker.num_vllm_hit_tokens = 208 // CHUNK * CHUNK
    tracker.num_lmcache_hit_tokens = CHUNK
    tracker.num_stored_tokens = CHUNK
    _schedule_step(tracker, PROMPT - 208, num_computed_tokens=208)
    metas = _store_tails(tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}})
    assert [(meta.op.end, meta.op.block_ids[1]) for meta in metas] == [
        (TAIL_BOUNDARY, [BOUNDARY_STATE_BLOCK]),
        (PROMPT, MAMBA_BLOCKS[2:]),
    ]


def test_mamba_tail_needs_a_hand_off_inside_the_last_chunk():
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)

    # A chunk boundary, an earlier chunk, and a missing group all miss.
    hand_offs = {2 * CHUNK: {1: 1}, CHUNK + 16: {1: 2}, TAIL_BOUNDARY: {0: 3}}

    assert _store_tails(tracker, hand_offs) == []


def test_attention_tail_boundary_is_on_the_grid_once_computed():
    tracker = _tracker()
    _schedule_step(tracker, 300)
    assert _store_tails(tracker, {}, boundary_state_groups=()) == []

    _schedule_step(tracker, PROMPT - 300, num_computed_tokens=300)
    (meta,) = _store_tails(tracker, {}, boundary_state_groups=())

    assert (meta.op.start, meta.op.end) == (2 * CHUNK, TAIL_BOUNDARY)
    assert meta.op.block_ids == [list(range(16, 21)), MAMBA_BLOCKS[2:]]


def test_tail_is_stored_while_the_request_keeps_decoding():
    tracker = _tracker(num_tokens=PROMPT + 8)
    _schedule_step(tracker, PROMPT + 8)

    (meta,) = _store_tails(tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}})

    assert meta.op.end == TAIL_BOUNDARY


def test_tail_the_lookup_found_is_not_stored_again():
    connector, _ = _connector(lookup_hit=TAIL_BOUNDARY)
    connector.get_num_new_matched_tokens(_request(), 0)
    tracker = connector.request_trackers["req-0"]
    tracker.append_block_ids((list(range(22)), MAMBA_BLOCKS))
    _schedule_step(tracker, PROMPT - TAIL_BOUNDARY, num_computed_tokens=TAIL_BOUNDARY)

    assert _store_tails(tracker, {TAIL_BOUNDARY: {1: BOUNDARY_STATE_BLOCK}}) == []


def test_chunk_aligned_prompt_has_no_exact_tail():
    """A prompt of whole chunks ends on a full chunk, which the full-chunk
    store covers; its grid tail is still stored."""
    tracker = _tracker(prompt_tokens=2 * CHUNK, max_tokens=1)
    _schedule_step(tracker, 2 * CHUNK)

    metas = _store_tails(tracker, {}, boundary_state_groups=())

    assert [meta.op.end for meta in metas] == [2 * CHUNK - GRID]


def test_full_chunk_stores_stay_aligned():
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, CHUNK, GROUP_TOKENS_PER_BLOCK
    )

    assert meta is not None
    assert meta.op.end == 2 * CHUNK


def test_unaligned_hit_retrieves_the_unfull_chunk():
    tracker = _tracker()
    tracker.num_vllm_hit_tokens = 0
    tracker.num_lmcache_hit_tokens = TAIL_BOUNDARY
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, CHUNK, GROUP_TOKENS_PER_BLOCK
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, TAIL_BOUNDARY)
    assert meta.op.block_ids == [list(range(21)), MAMBA_BLOCKS]


def test_lookup_asks_for_the_unfull_chunk_on_the_grid():
    connector, scheduler_adapter = _connector(lookup_hit=TAIL_BOUNDARY)

    assert connector.get_num_new_matched_tokens(_request(), 0) == (TAIL_BOUNDARY, True)

    lookup_kwargs = scheduler_adapter.maybe_submit_lookup_request.call_args.kwargs
    assert lookup_kwargs["include_unfull_chunk"]
    assert lookup_kwargs["request_configs"]["lmcache.hint.unfull_chunk_grid"] == GRID
    tracker = connector.request_trackers["req-0"]
    assert tracker.num_lmcache_hit_tokens == TAIL_BOUNDARY
    assert tracker.num_stored_tokens == 2 * CHUNK
    assert tracker.unfull_chunk_boundaries == {TAIL_BOUNDARY}


def test_unfull_hit_overlapping_a_vllm_hit_loads_the_rest_of_the_tail():
    """vLLM already holds 288 tokens, inside the tail [256, 336): the hit
    stays at the tail's boundary and only the tokens past vLLM's hit load."""
    connector, scheduler_adapter = _connector(lookup_hit=TAIL_BOUNDARY)

    assert connector.get_num_new_matched_tokens(_request(), 288) == (
        TAIL_BOUNDARY - 288,
        True,
    )

    scheduler_adapter.free_lookup_locks.assert_not_called()
    tracker = connector.request_trackers["req-0"]
    assert tracker.num_lmcache_hit_tokens == TAIL_BOUNDARY
    assert tracker.unfull_chunk_boundaries == {TAIL_BOUNDARY}


def test_free_before_a_tail_retrieve_stops_at_the_tails_chunk():
    """vLLM holds 288 tokens, inside the tail's chunk [256, 336). The
    retrieve loads the tail and releases its lock, so the free sent once vLLM
    allocates ends at that chunk's start: the server releases an unfull chunk
    at any unaligned end, and 288 is not the lookup's hit boundary."""
    connector, scheduler_adapter = _connector(lookup_hit=TAIL_BOUNDARY)
    request = _request()
    need, _ = connector.get_num_new_matched_tokens(request, 288)
    assert need == TAIL_BOUNDARY - 288

    blocks = list(range(-(-TAIL_BOUNDARY // GRID)))
    connector.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: (blocks,)), need
    )
    kwargs = scheduler_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (0, 2 * CHUNK)


def test_retrieve_of_a_tail_vllm_partly_holds_skips_vllms_tokens():
    tracker = _tracker()
    tracker.num_vllm_hit_tokens = 288
    tracker.num_lmcache_hit_tokens = TAIL_BOUNDARY
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, CHUNK, GROUP_TOKENS_PER_BLOCK
    )

    assert meta is not None
    # The range starts at the tail's chunk; vLLM's 32 tokens in it are skipped.
    assert (meta.op.start, meta.op.end, meta.op.skip_first_n_tokens) == (
        2 * CHUNK,
        TAIL_BOUNDARY,
        288 - 2 * CHUNK,
    )


@pytest.mark.parametrize(
    "group_tokens_per_block",
    [
        [GRID],
        # A 32-token group, a scratch group (no tokens) and a 16-token group.
        [2 * GRID, 0, GRID],
    ],
)
@pytest.mark.parametrize(
    "prompt",
    [
        # The tail is the prompt's last token alone (P = 1 mod chunk).
        2 * CHUNK + 1,
        # The last token starts a 16-token block inside the tail.
        2 * CHUNK + GRID + 1,
        # The last token starts a block in every group.
        2 * CHUNK + 2 * GRID + 1,
        # The last token shares a block with the one before.
        2 * CHUNK + 20,
        # The prompt is whole chunks.
        2 * CHUNK,
    ],
)
def test_full_prompt_hit_loads_every_token_into_the_blocks_vllm_allocates(
    prompt: int, group_tokens_per_block: list[int]
):
    """A full-prompt hit reports every prompt token, as vLLM's Offloading and
    Nixl connectors do, so vLLM allocates the whole hit in every group and
    recomputes the last token itself. Holding that token back left its block
    unallocated while the retrieve covered it (#6751)."""
    connector, _ = _connector(lookup_hit=prompt)
    connector._group_tokens_per_block = group_tokens_per_block

    assert connector.get_num_new_matched_tokens(
        _request(prompt_tokens=prompt, max_tokens=1), 0
    ) == (prompt, True)

    tracker = connector.request_trackers["req-0"]
    assert tracker.num_lmcache_hit_tokens == prompt
    assert tracker.num_stored_tokens == 2 * CHUNK
    # LMCache holds the tail, so it is not stored again.
    assert tracker.unfull_chunk_boundaries == ({prompt} if prompt % CHUNK else set())

    # vLLM allocates each group's blocks for the tokens it was told to load.
    blocks = [
        list(range(-(-prompt // span))) if span else []
        for span in group_tokens_per_block
    ]
    tracker.append_block_ids(tuple(blocks))
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD
    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, CHUNK, group_tokens_per_block
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, prompt)
    assert meta.op.block_ids == blocks


@pytest.mark.parametrize(
    "prompt",
    [
        # vLLM holds the whole first two chunks.
        2 * CHUNK + 1,
        # vLLM holds the first block of the tail's chunk too.
        2 * CHUNK + GRID + 1,
    ],
)
def test_full_prompt_hit_past_a_vllm_hit_of_all_but_the_last_token(prompt: int):
    """vLLM's prefix hit stops at P - 1 and it recomputes the last token, so
    nothing is loaded (as on dev) and every lookup lock, the tail's
    included, is freed once vLLM allocates."""
    connector, scheduler_adapter = _connector(lookup_hit=prompt)
    request = _request(prompt_tokens=prompt, max_tokens=1)

    assert connector.get_num_new_matched_tokens(request, prompt - 1) == (0, False)

    blocks = list(range(-(-prompt // GRID)))
    connector.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: (blocks,)), 0
    )
    tracker = connector.request_trackers["req-0"]
    assert tracker.state == LMCacheMPRequestState.READY
    kwargs = scheduler_adapter.free_lookup_locks.call_args.kwargs
    # An end at the hit boundary also frees the unfull chunk ending there.
    assert (kwargs["start"], kwargs["end"]) == (0, prompt)


WINDOW = 64
NULL_BLOCK = 0


def _sliding_window_blocks(num_tokens: int) -> list[int]:
    """vLLM's ``SlidingWindowManager`` allocation for a hit of ``num_tokens``:
    ``cdiv(num_tokens, GRID)`` blocks, the null block for each block wholly
    below ``get_num_skipped_tokens(num_tokens) = num_tokens - WINDOW + 1``."""
    num_skipped = max(0, num_tokens - WINDOW + 1) // GRID
    return [
        NULL_BLOCK if idx < num_skipped else idx + 1
        for idx in range(-(-num_tokens // GRID))
    ]


@pytest.mark.parametrize(
    "prompt",
    [
        # P = WINDOW - 1 (mod GRID): with P reported, the block holding
        # token P - WINDOW, which recomputing token P - 1 reads, is null.
        207,
        223,
        # Token P - 1 starts a block, so P - 1 leaves it unallocated.
        2 * CHUNK + 1,
        2 * CHUNK + GRID + 1,
        # Neither.
        2 * CHUNK + 20,
        2 * CHUNK,
    ],
)
def test_full_prompt_hit_keeps_the_sliding_window_vllm_recomputes_with(prompt: int):
    """With a sliding-window group the hit is P - 1, as in vLLM's Offloading
    connector, so the window of the first token vLLM computes is allocated;
    when token P - 1 starts a block only the full chunks load."""
    connector, scheduler_adapter = _connector(lookup_hit=prompt)
    connector._full_hit_holds_back_last_token = True
    connector._group_tokens_per_block = [GRID]
    request = _request(prompt_tokens=prompt, max_tokens=1)

    need, async_load = connector.get_num_new_matched_tokens(request, 0)
    assert need is not None

    blocks = _sliding_window_blocks(need)
    # vLLM computes from token min(need, P - 1); its window starts WINDOW - 1
    # tokens earlier.
    window_start = min(need, prompt - 1) - WINDOW + 1
    assert blocks[window_start // GRID] != NULL_BLOCK
    full_chunks = prompt // CHUNK * CHUNK
    trimmed = prompt % CHUNK != 0 and (prompt - 1) % GRID == 0
    assert (need, async_load) == (full_chunks if trimmed else prompt - 1, True)
    connector.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: (blocks,)), need
    )
    if trimmed:
        kwargs = scheduler_adapter.free_lookup_locks.call_args.kwargs
        assert kwargs["extra_ranges"] == ((full_chunks, prompt),)
    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        connector.request_trackers["req-0"], CHUNK, [GRID]
    )
    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, full_chunks if trimmed else prompt)
    assert meta.op.block_ids == [blocks[: -(-meta.op.end // GRID)]]


@pytest.mark.parametrize("lazy_offload", [False, True])
@pytest.mark.parametrize(
    "stored_tokens, slot_block_id", [(0, MAMBA_BLOCKS[1]), (CHUNK, 0)]
)
def test_full_chunk_store_uses_detached_mamba_checkpoint(
    lazy_offload: bool, stored_tokens: int, slot_block_id: int
) -> None:
    connector, _ = _connector(lookup_hit=0)
    connector._can_store = True
    connector._vllm_config = MagicMock(kv_transfer_config=None)
    connector._save_unfull_chunk = False
    connector._save_decode_cache = False
    connector.lazy_offload = lazy_offload
    connector._lazy_offload_manager = MagicMock()
    pool = MagicMock(blocks={BOUNDARY_STATE_BLOCK: "boundary-state-block"})
    connector._boundary_state_groups = [1]
    connector.bind_gpu_block_pool(pool)
    connector._group_tokens_per_block = GROUP_TOKENS_PER_BLOCK
    tracker = _tracker()
    tracker.allocated_block_ids[1][1] = slot_block_id
    tracker.increase_num_stored_tokens(stored_tokens)
    tracker.increase_num_scheduled_tokens(stored_tokens)
    connector.request_trackers["req-0"] = tracker
    scheduler_output = MagicMock(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-0"], new_block_ids=[None], num_computed_tokens=[stored_tokens]
        ),
        num_scheduled_tokens={"req-0": PROMPT - stored_tokens},
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [
                    (1, MAMBA_BLOCKS[0], CHUNK),  # Already the right block.
                    (1, BOUNDARY_STATE_BLOCK, 2 * CHUNK),
                    (1, 902, TAIL_BOUNDARY),  # Outside the full-chunk store.
                ]
            }
        ),
    )
    metadata = MagicMock()

    connector._process_cached_requests(scheduler_output, metadata)

    if lazy_offload:
        metadata.add_request_metadata.assert_not_called()
        (store,), _ = connector._lazy_offload_manager.add_store_candidate.call_args
        pool.touch.assert_not_called()
    else:
        (store,), _ = metadata.add_request_metadata.call_args
        pool.touch.assert_called_once_with(["boundary-state-block"])
        assert tracker.store_scheduled
        # The checkpoint goes once the store ended; the request's end later
        # frees nothing more.
        connector.update_connector_output(_reports({store.op.pin_id: 1}, num_workers=1))
        pool.free_blocks.assert_called_once_with(["boundary-state-block"])
        connector.update_connector_output(MagicMock(finished_sending={"req-0"}))
        pool.free_blocks.assert_called_once_with(["boundary-state-block"])
    assert (store.op.start, store.op.end) == (stored_tokens, 2 * CHUNK)
    assert store.op.block_ids[0] == list(
        range(stored_tokens // GRID, 2 * CHUNK // GRID)
    )
    expected = [MAMBA_BLOCKS[0], BOUNDARY_STATE_BLOCK]
    assert store.op.block_ids[1] == expected[stored_tokens // CHUNK :]
    assert tracker.allocated_block_ids[1][1] == slot_block_id


def test_boundary_state_block_is_pinned_until_the_request_is_sent():
    connector, _ = _connector(lookup_hit=0)
    pool = MagicMock()
    pool.blocks = {BOUNDARY_STATE_BLOCK: "boundary-state-block"}
    connector._boundary_state_groups = [1]
    connector.bind_gpu_block_pool(pool)
    connector._group_tokens_per_block = GROUP_TOKENS_PER_BLOCK
    connector._unfull_chunk_grid = GRID
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)
    scheduler_output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
            }
        )
    )
    metadata = MagicMock()

    connector._add_unfull_chunk_stores(scheduler_output, tracker, metadata)

    (r_meta,), _ = metadata.add_request_metadata.call_args
    assert r_meta.op.end == TAIL_BOUNDARY
    pool.touch.assert_called_once_with(["boundary-state-block"])
    connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None,
            kv_connector_worker_meta=None,
            finished_sending={"req-0"},
        )
    )
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])


def test_connector_skips_the_mamba_exact_tail_under_speculative_decoding():
    connector, _ = _connector(lookup_hit=0)
    pool = MagicMock()
    pool.blocks = {BOUNDARY_STATE_BLOCK: "boundary-state-block"}
    connector._boundary_state_groups = [1]
    connector.bind_gpu_block_pool(pool)
    connector._group_tokens_per_block = GROUP_TOKENS_PER_BLOCK
    connector._num_speculative_tokens = 2
    tracker = _tracker(max_tokens=1)
    _schedule_step(tracker, PROMPT)
    scheduler_output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
            }
        )
    )
    metadata = MagicMock()

    connector._add_unfull_chunk_stores(scheduler_output, tracker, metadata)

    assert [
        call.args[0].op.end for call in metadata.add_request_metadata.call_args_list
    ] == [TAIL_BOUNDARY]


@pytest.mark.parametrize("store_ended_before_finish", [False, True])
def test_pinned_boundary_state_block_is_released_after_a_preemption(
    store_ended_before_finish: bool,
):
    """A request stores its tail, is preempted, then hits the whole tail and
    stores nothing more. While its tail's store has not ended everywhere it
    delays its free, so the block it pinned before the preemption is released
    when it is reported sent; once the store ended, nothing is left to wait
    for."""
    connector, scheduler_adapter = _connector(lookup_hit=2 * CHUNK)
    pool = MagicMock()
    pool.blocks = {BOUNDARY_STATE_BLOCK: "boundary-state-block"}
    connector._boundary_state_groups = [1]
    connector.bind_gpu_block_pool(pool)
    connector._group_tokens_per_block = GROUP_TOKENS_PER_BLOCK
    connector._delay_free_req_ids = set()
    scheduler_output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
            }
        )
    )
    request = _request()
    metadata = MagicMock()
    for status, hit in (
        (RequestStatus.WAITING, 2 * CHUNK),
        (RequestStatus.PREEMPTED, TAIL_BOUNDARY),
    ):
        request.status = status
        scheduler_adapter.check_lookup_result.return_value = hit
        connector.get_num_new_matched_tokens(request, 0)
        tracker = connector.request_trackers["req-0"]
        tracker.append_block_ids((list(range(-(-PROMPT // 16))), MAMBA_BLOCKS))
        _schedule_step(tracker, PROMPT - hit, num_computed_tokens=hit)
        tracker.state = LMCacheMPRequestState.READY
        connector._add_unfull_chunk_stores(scheduler_output, tracker, metadata)

    assert not tracker.store_scheduled
    if store_ended_before_finish:
        (tail,), _ = metadata.add_request_metadata.call_args
        connector.update_connector_output(_reports({tail.op.pin_id: 1}, num_workers=1))
        pool.free_blocks.assert_called_once_with(["boundary-state-block"])
        assert connector.request_finished(request, []) == (False, None)
        return
    assert connector.request_finished(request, []) == (True, None)
    connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None,
            kv_connector_worker_meta=None,
            finished_sending={"req-0"},
        )
    )
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])


def _pin_a_tail(num_workers: int) -> tuple[LMCacheMPConnector, MagicMock, int]:
    """Queue a tail store that pins its boundary-state block; return the
    connector, the pool and the pin's id."""
    connector, _ = _connector(lookup_hit=0)
    connector._store_pins = StorePins(num_workers=num_workers)
    pool = MagicMock()
    pool.blocks = {BOUNDARY_STATE_BLOCK: "boundary-state-block"}
    connector.bind_gpu_block_pool(pool)
    connector._boundary_state_groups = [1]
    connector._group_tokens_per_block = GROUP_TOKENS_PER_BLOCK
    connector._delay_free_req_ids = set()
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)
    scheduler_output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(
            boundary_state_offloads={
                "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
            }
        )
    )
    metadata = MagicMock()
    connector._add_unfull_chunk_stores(scheduler_output, tracker, metadata)
    (r_meta,), _ = metadata.add_request_metadata.call_args
    assert r_meta.op.end == TAIL_BOUNDARY
    assert r_meta.op.pin_id is not None
    pool.touch.assert_called_once_with(["boundary-state-block"])
    return connector, pool, r_meta.op.pin_id


def _reports(ended_pins: dict[int, int], num_workers: int = 8) -> KVConnectorOutput:
    """One step's output in which ``ended_pins[pin_id]`` of the
    ``num_workers`` workers reported the pin's store ended, merged by vLLM."""
    return aggregate_worker_reports(
        KVOutputAggregator(expected_finished_count=num_workers),
        [
            [pin_id for pin_id, count in ended_pins.items() if worker < count]
            for worker in range(num_workers)
        ],
    )


def test_tail_pin_is_released_once_every_worker_stored_the_tail():
    """The tail's boundary-state block goes back to vLLM as soon as all eight
    workers have stored it, long before the request ends."""
    connector, pool, pin_id = _pin_a_tail(num_workers=8)

    connector.update_connector_output(_reports({pin_id: 5}))
    pool.free_blocks.assert_not_called()
    connector.update_connector_output(_reports({pin_id: 3}))
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])

    connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None,
            kv_connector_worker_meta=None,
            finished_sending={"req-0"},
        )
    )
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])


@pytest.mark.skipif(
    not _HAS_BOUNDARY_STATE_HANDOFF,
    reason="installed vLLM does not hand boundary states to connectors",
)
def test_scheduler_pins_wait_for_every_vllm_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scheduler built for eight workers frees a tail's pinned block only
    once all eight reported its store."""
    connector = _construct_scheduler(
        monkeypatch, num_speculative_tokens=0, mamba_cache_mode="align", world_size=8
    )
    pool = MagicMock(blocks={BOUNDARY_STATE_BLOCK: "boundary-state-block"})
    connector.bind_gpu_block_pool(pool)
    tracker = _tracker()
    _schedule_step(tracker, PROMPT)
    metadata = MagicMock()
    connector._add_unfull_chunk_stores(
        SimpleNamespace(
            kv_connector_block_state=SimpleNamespace(
                boundary_state_offloads={
                    "req-0": [(1, BOUNDARY_STATE_BLOCK, TAIL_BOUNDARY)]
                }
            )
        ),
        tracker,
        metadata,
    )
    (r_meta,), _ = metadata.add_request_metadata.call_args
    pool.touch.assert_called_once_with(["boundary-state-block"])

    connector.update_connector_output(_reports({r_meta.op.pin_id: 7}))
    pool.free_blocks.assert_not_called()
    connector.update_connector_output(_reports({r_meta.op.pin_id: 1}))
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])


def test_pin_outlives_an_aborted_request_until_it_is_sent():
    """A request aborted while a worker is still storing its tail keeps its
    blocks until it is reported sent; the last report, arriving later, frees
    nothing twice."""
    connector, pool, pin_id = _pin_a_tail(num_workers=8)
    connector.update_connector_output(_reports({pin_id: 7}))

    assert connector.request_finished(_request(), []) == (True, None)
    pool.free_blocks.assert_not_called()
    connector.update_connector_output(
        SimpleNamespace(
            kv_cache_events=None,
            kv_connector_worker_meta=None,
            finished_sending={"req-0"},
        )
    )
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])
    connector.update_connector_output(_reports({pin_id: 1}))
    pool.free_blocks.assert_called_once_with(["boundary-state-block"])


@pytest.mark.parametrize("ended_pins", [[], [4, 9]])
def test_worker_reports_ended_pins_without_lazy_offload(ended_pins: list[int]):
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.lazy_offload = False
    connector.worker_adapter = MagicMock()
    connector.worker_adapter.pop_ended_pins.return_value = ended_pins

    meta = connector.build_connector_worker_meta()

    connector.worker_adapter.get_completed_store_requests.assert_not_called()
    if not ended_pins:
        assert meta is None
        return
    assert meta == LMCacheMPWorkerMetadata(
        completed_store_requests={}, ended_pins={4: 1, 9: 1}
    )


def _construct_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    num_speculative_tokens: int,
    mamba_cache_mode: str | None = None,
    world_size: int = 1,
) -> LMCacheMPConnector:
    """Build a scheduler connector with ``save_unfull_chunk`` through
    ``__init__``, for ``world_size`` tensor-parallel workers; with
    ``mamba_cache_mode``, the model is an attention + Mamba hybrid in that
    mode."""
    monkeypatch.setattr(
        connector_mod,
        "LMCacheMPSchedulerAdapter",
        lambda **kwargs: MagicMock(lmcache_tokens_per_chunk=CHUNK),
    )
    monkeypatch.setattr(connector_mod, "print_banner_once", MagicMock())
    monkeypatch.setattr(connector_mod, "vllm_layout_hints", lambda config: {})
    cache_config = SimpleNamespace(
        block_size=GRID,
        enable_prefix_caching=True,
        prefix_match_unit=None,
    )
    kv_cache_config = None
    if mamba_cache_mode is not None:
        if _HAS_MAMBA_CACHE_MODE:
            cache_config.mamba_cache_mode = mamba_cache_mode
        attn_spec_cls = getattr(
            kv_cache_interface, "FullAttentionSpec", kv_cache_interface.AttentionSpec
        )
        attn_spec = attn_spec_cls(
            block_size=GRID,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float32,
        )
        mamba_kwargs: dict[str, object] = {
            "block_size": CHUNK,
            "shapes": ((128,),),
            "dtypes": (torch.bfloat16,),
        }
        if "mamba_cache_mode" in kv_cache_interface.MambaSpec.__dataclass_fields__:
            mamba_kwargs["mamba_cache_mode"] = mamba_cache_mode
        if (
            "num_speculative_blocks"
            in kv_cache_interface.MambaSpec.__dataclass_fields__
        ):
            mamba_kwargs["num_speculative_blocks"] = num_speculative_tokens
        mamba_spec = kv_cache_interface.MambaSpec(**mamba_kwargs)  # type: ignore[arg-type]
        kv_cache_groups: Sequence[object]
        if _GROUPS_HAVE_MANAGER_CONFIG:
            mamba_param_kwargs: dict[str, object] = (
                {"mamba_cache_mode": mamba_cache_mode}
                if _HAS_MAMBA_CACHE_MODE
                else {"enable_prefix_caching": mamba_cache_mode == "align"}
            )
            if "num_speculative_blocks" in MambaManager.Params.__dataclass_fields__:
                mamba_param_kwargs["num_speculative_blocks"] = num_speculative_tokens
            mamba_params = MambaManager.Params(**mamba_param_kwargs)  # type: ignore[arg-type]
            kv_cache_groups = [
                kv_cache_interface.KVCacheGroup(
                    kv_cache_specs={"attn": attn_spec},
                    manager_config=kv_cache_interface.ManagerConfig(
                        FullAttentionManager, FullAttentionManager.Params()
                    ),
                    block_size=GRID,
                ),
                kv_cache_interface.KVCacheGroup(
                    kv_cache_specs={"mamba": mamba_spec},
                    manager_config=kv_cache_interface.ManagerConfig(
                        MambaManager, mamba_params
                    ),
                    block_size=CHUNK,
                    dcp_sharded=False,
                ),
            ]
        else:
            kv_cache_groups = [
                kv_cache_interface.KVCacheGroupSpec(["attn"], attn_spec),
                kv_cache_interface.KVCacheGroupSpec(["mamba"], mamba_spec),
            ]
        kv_cache_config = SimpleNamespace(
            has_mamba_layers=True,
            kv_cache_groups=kv_cache_groups,
        )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="test-model", use_mla=False),
        parallel_config=SimpleNamespace(
            world_size=world_size,
            rank=0,
            tensor_parallel_size=world_size,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            max_dcp_size=1,
        ),
        cache_config=cache_config,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=True,
            max_num_batched_tokens=CHUNK,
        ),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.save_unfull_chunk": True},
        ),
    )
    return LMCacheMPConnector(
        cast(VllmConfig, vllm_config),
        KVConnectorRole.SCHEDULER,
        kv_cache_config,  # type: ignore[arg-type]
    )


def _connector(lookup_hit: int) -> tuple[LMCacheMPConnector, MagicMock]:
    scheduler_adapter = MagicMock()
    scheduler_adapter.lmcache_tokens_per_chunk = CHUNK
    scheduler_adapter.check_lookup_result.return_value = lookup_hit
    scheduler_adapter.get_full_hit_tokens.return_value = lookup_hit
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector._request_snapshot_enabled = False
    connector.request_trackers = {}
    connector.scheduler_adapter = scheduler_adapter
    connector._role = KVConnectorRole.SCHEDULER
    connector._store_pins = StorePins(num_workers=1)
    connector._reserve_last_token_for_lookup = True
    connector._save_unfull_chunk = True
    connector._hit_alignment_tokens = 16
    connector._boundary_state_groups = []
    connector._unfull_chunk_grid = GRID
    connector._connector_stats = MagicMock()
    connector.lazy_offload = False
    connector._prefix_replay_tokens = 0
    connector._full_hit_holds_back_last_token = False
    return connector, scheduler_adapter


def _request(
    num_tokens: int | None = None,
    max_tokens: int = 16,
    prompt_tokens: int = PROMPT,
) -> SimpleNamespace:
    num_tokens = prompt_tokens if num_tokens is None else num_tokens
    return SimpleNamespace(
        request_id="req-0",
        resumable=False,
        status=RequestStatus.WAITING,
        num_computed_tokens=0,
        cache_salt="",
        prompt_token_ids=list(range(prompt_tokens)),
        all_token_ids=ConstantList(list(range(num_tokens))),
        num_prompt_tokens=prompt_tokens,
        mm_features=[],
        lora_request=None,
        sampling_params=SimpleNamespace(extra_args=None, max_tokens=max_tokens),
    )


def _tracker(
    num_tokens: int | None = None,
    max_tokens: int = 16,
    prompt_tokens: int = PROMPT,
) -> LMCacheMPRequestTracker:
    num_tokens = prompt_tokens if num_tokens is None else num_tokens
    tracker = LMCacheMPRequestTracker(_request(num_tokens, max_tokens, prompt_tokens))
    tracker.append_block_ids(
        (
            list(range(-(-num_tokens // 16))),
            MAMBA_BLOCKS[: -(-num_tokens // CHUNK)],
        )
    )
    return tracker


def _schedule_step(
    tracker: LMCacheMPRequestTracker,
    num_new_tokens: int,
    num_computed_tokens: int = 0,
) -> None:
    """Record one scheduled step the way the connector does."""
    tracker.increase_num_scheduled_tokens(num_new_tokens)
    tracker.update_num_engine_computed_tokens(num_computed_tokens, num_new_tokens)


def _store_tails(
    tracker: LMCacheMPRequestTracker,
    boundary_state_blocks: dict[int, dict[int, int]],
    boundary_state_groups: tuple[int, ...] = (1,),
    num_speculative_tokens: int = 0,
) -> list[LMCacheMPRequestMetadata]:
    stores = LMCacheMPRequestMetadata.GetUnfullChunkStoreMetadata(
        tracker,
        CHUNK,
        GROUP_TOKENS_PER_BLOCK,
        GRID,
        boundary_state_blocks,
        boundary_state_groups,
        num_speculative_tokens=num_speculative_tokens,
    )
    return [meta for meta, _block_ids in stores]

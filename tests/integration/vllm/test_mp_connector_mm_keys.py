# SPDX-License-Identifier: Apache-2.0
"""Tests for multimodal-aware cache-key token ids in the MP connector.

vLLM emits identical placeholder token ids for every image, so the MP
connector must overwrite placeholder spans with mm_hash-derived values
before token ids are used for key derivation (lookup, store, retrieve,
lock release). These tests exercise the public tracker/metadata
interfaces of ``lmcache_mp_connector``.
"""

# Standard
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.v1.request import Request, RequestStatus  # noqa: E402
from vllm.v1.utils import ConstantList  # noqa: E402

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
)
from lmcache.integration.vllm.utils import mm_hash_to_token_values  # noqa: E402
from lmcache.v1.common.token_codec import (  # noqa: E402
    pack_token_ids,
    unpack_token_ids,
)

IMAGE_PLACEHOLDER_ID = 99


@dataclass
class _FakePlaceholder:
    offset: int
    length: int


@dataclass
class _FakeMMFeature:
    identifier: str
    mm_position: _FakePlaceholder


@dataclass
class _FakeSamplingParams:
    extra_args: dict[str, object] | None = None
    max_tokens: int | None = None


class _FakeRequest:
    """Duck-typed vLLM Request carrying only what the tracker reads."""

    def __init__(
        self,
        prompt_token_ids: Sequence[int],
        mm_features: list[_FakeMMFeature] | None = None,
        cache_salt: str = "",
        sampling_params_extra_args: dict[str, object] | None = None,
    ):
        self.request_id = "req-0"
        self.resumable = False
        self.status = RequestStatus.WAITING
        self.cache_salt = cache_salt
        self.lora_request = None
        self.prompt_token_ids: Sequence[int] = list(prompt_token_ids)
        self.num_prompt_tokens = len(prompt_token_ids)
        self._live_token_ids = list(prompt_token_ids)
        self.all_token_ids = ConstantList(self._live_token_ids)
        self.prefill_token_ids: Sequence[int] = self._live_token_ids
        self.mm_features = mm_features or []
        self.sampling_params = _FakeSamplingParams(
            extra_args=sampling_params_extra_args
        )
        # Read by the version-pinned (vendored) tracker variants only.
        self.block_hashes: list = []

    def append_decode_token(self, token_id: int):
        """Simulate vLLM appending a decode token to the live token list."""
        self._live_token_ids.append(token_id)


def _make_mm_request(
    prompt_token_ids: list[int],
    identifier: str,
    offset: int,
    length: int,
) -> _FakeRequest:
    mm_features = [_FakeMMFeature(identifier, _FakePlaceholder(offset, length))]
    return _FakeRequest(prompt_token_ids, mm_features=mm_features)


def test_text_only_request_uses_raw_token_ids():
    prompt = list(range(100, 108))
    tracker = LMCacheMPRequestTracker(_FakeRequest(prompt))
    assert tracker.get_token_ids(0, len(prompt)) == prompt


def test_text_only_request_returns_mutable_copy():
    prompt = list(range(100, 108))
    tracker = LMCacheMPRequestTracker(_FakeRequest(prompt))
    token_ids = tracker.get_token_ids(0, len(prompt))
    token_ids[0] = -1
    assert tracker.get_token_ids(0, len(prompt)) == prompt


def test_array_backed_all_tokens_pack_with_a_decode_tail():
    prompt = list(range(100, 108))
    request = _FakeRequest(prompt)
    tracker = LMCacheMPRequestTracker(request)
    request.append_decode_token(500)
    request.prefill_token_ids = array("i", [*prompt, 500])

    assert unpack_token_ids(tracker.packed_token_ids()) == [*prompt, 500]


def test_real_vllm_prefill_token_ids_uses_int32_buffer():
    """The optimized vLLM token source qualifies for bulk packing."""
    if not hasattr(Request, "prefill_token_ids"):
        pytest.skip("vLLM does not expose prefill_token_ids")

    # Third Party
    from vllm import SamplingParams

    request = Request(
        request_id="request",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    token_ids = request.prefill_token_ids

    assert not isinstance(token_ids, list)
    assert isinstance(token_ids, array)
    assert token_ids.typecode == "i"
    assert token_ids.itemsize == 4


def test_real_vllm_request_packs_tokens_after_streaming_session_update() -> None:
    """Pack live streaming-request tokens across vLLM scheduler versions."""
    if not hasattr(Request, "prefill_token_ids"):
        pytest.skip("vLLM does not expose prefill_token_ids")

    # Third Party
    from vllm import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import StreamingUpdate

    session = Request(
        request_id="session",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        resumable=True,
    )
    tracker = LMCacheMPRequestTracker(session)
    assert unpack_token_ids(tracker.packed_token_ids()) == [1, 2, 3]

    session.append_output_token_ids([10, 11])
    session.num_computed_tokens = 4
    assert unpack_token_ids(tracker.packed_token_ids()) == [1, 2, 3, 10, 11]

    update = StreamingUpdate(
        mm_features=None,
        prompt_token_ids=[4, 5],
        max_tokens=4,
        arrival_time=1.0,
        sampling_params=SamplingParams(max_tokens=4),
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.hash_block_size = 16
    scheduler.max_model_len = 32
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.log_stats = False
    scheduler.collect_stats = False
    scheduler.queued_workload_tally = None
    scheduler.num_waiting_for_streaming_input = 0
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.max_model_len = 128
    scheduler._update_request_as_session(session, update)

    expected = list(session.all_token_ids)
    assert list(session.prefill_token_ids) == expected
    assert unpack_token_ids(tracker.packed_token_ids()) == expected


def test_mm_request_overwrites_placeholder_span():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 3 + [3, 4, 5]
    tracker = LMCacheMPRequestTracker(
        _make_mm_request(prompt, identifier="0xabcd", offset=2, length=3)
    )
    v = list(mm_hash_to_token_values("0xabcd", 3))
    assert tracker.get_token_ids(0, len(prompt)) == [1, 2, *v, 3, 4, 5]


def test_different_images_produce_different_key_tokens():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 3 + [3, 4, 5]
    tracker_a = LMCacheMPRequestTracker(
        _make_mm_request(prompt, identifier="0xaaaa", offset=2, length=3)
    )
    tracker_b = LMCacheMPRequestTracker(
        _make_mm_request(prompt, identifier="0xbbbb", offset=2, length=3)
    )
    assert tracker_a.get_token_ids(0, len(prompt)) != tracker_b.get_token_ids(
        0, len(prompt)
    )


def test_decode_tokens_appended_unchanged():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 2 + [3]
    request = _make_mm_request(prompt, identifier="0xabcd", offset=2, length=2)
    tracker = LMCacheMPRequestTracker(request)
    request.append_decode_token(500)
    request.append_decode_token(501)
    v = list(mm_hash_to_token_values("0xabcd", 2))
    assert tracker.get_token_ids(0, len(request.all_token_ids)) == [
        1,
        2,
        *v,
        3,
        500,
        501,
    ]


def test_tracker_extracts_request_configs():
    tracker = LMCacheMPRequestTracker(
        _FakeRequest(
            [1, 2, 3, 4],
            sampling_params_extra_args={
                "kv_transfer_params": {
                    "lmcache.skip_save": True,
                    "lmcache.max_offload_tokens": 4,
                    "lmcache.priority": "high",
                    "lmcache.hint.engine_computed_tokens": 0,
                    "temperature": 0.8,
                }
            },
        )
    )

    assert tracker.request_configs == {
        "lmcache.skip_save": True,
        "lmcache.max_offload_tokens": 4,
        "lmcache.priority": "high",
    }
    assert tracker.max_offload_tokens == 4


@pytest.mark.parametrize("value", ["4", [4], 4.5, True, False, -1, None])
def test_tracker_ignores_invalid_offload_limits(value: object) -> None:
    tracker = LMCacheMPRequestTracker(
        _FakeRequest(
            [1, 2, 3, 4],
            sampling_params_extra_args={
                "kv_transfer_params": {
                    "lmcache.max_offload_tokens": value,
                    "lmcache.skip_save": True,
                }
            },
        )
    )

    assert tracker.max_offload_tokens is None
    assert tracker.request_configs == {"lmcache.skip_save": True}


def test_tracker_accepts_zero_offload_limit() -> None:
    tracker = LMCacheMPRequestTracker(
        _FakeRequest(
            [1, 2, 3, 4],
            sampling_params_extra_args={
                "kv_transfer_params": {"lmcache.max_offload_tokens": 0}
            },
        )
    )

    assert tracker.max_offload_tokens == 0
    assert tracker.request_configs == {"lmcache.max_offload_tokens": 0}


def test_tracker_ignores_max_offload_tokens_outside_request_configs():
    request = _FakeRequest(
        [1, 2, 3, 4],
        sampling_params_extra_args={
            "kv_transfer_params": {
                "max_offload_tokens": 4,
                "lmcache.skip_save": True,
            }
        },
    )
    request.kv_transfer_params = {"lmcache.max_offload_tokens": 4}

    tracker = LMCacheMPRequestTracker(request)

    assert tracker.max_offload_tokens is None
    assert tracker.request_configs == {"lmcache.skip_save": True}


def test_eager_prefetch_forwards_request_configs():
    request = _FakeRequest(
        [1, 2, 3],
        sampling_params_extra_args={
            "kv_transfer_params": {"lmcache.skip_save": True},
        },
    )
    tracker = LMCacheMPRequestTracker(request)
    scheduler_adapter = MagicMock()
    connector = SimpleNamespace(
        role=KVConnectorRole.SCHEDULER,
        _eager_prefetch=True,
        _request_snapshot_enabled=False,
        _reserve_last_token_for_lookup=False,
        _save_unfull_chunk=False,
        scheduler_adapter=scheduler_adapter,
        _get_or_create_request_tracker=MagicMock(return_value=tracker),
    )

    LMCacheMPConnector.on_new_request(connector, request)

    scheduler_adapter.maybe_submit_lookup_request.assert_called_once_with(
        request.request_id,
        packed_token_ids=pack_token_ids([1, 2, 3]),
        cache_salt="",
        request_configs={"lmcache.skip_save": True},
        reserve_last_token=False,
        include_unfull_chunk=False,
    )
    assert tracker.lookup_started_at is not None


def test_lookup_hint_carries_vllm_prefix_hit() -> None:
    """The scheduler-time lookup reports vLLM's prefix-cache hit to the
    server's load policy, overriding any client-supplied value."""
    request = _FakeRequest(
        list(range(128)),
        sampling_params_extra_args={
            "kv_transfer_params": {
                "lmcache.skip_load": True,
                "lmcache.hint.engine_computed_tokens": 999,
            },
        },
    )
    scheduler_adapter = MagicMock()
    scheduler_adapter.lmcache_tokens_per_chunk = 64
    scheduler_adapter.check_lookup_result.return_value = None
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {}
    connector.scheduler_adapter = scheduler_adapter
    connector._reserve_last_token_for_lookup = False
    connector._save_unfull_chunk = False
    connector.lazy_offload = False
    connector._hit_alignment_tokens = 64
    connector._boundary_state_groups = []

    assert connector.get_num_new_matched_tokens(request, 16) == (None, True)
    assert scheduler_adapter.maybe_submit_lookup_request.call_args.kwargs[
        "request_configs"
    ] == {"lmcache.skip_load": True, "lmcache.hint.engine_computed_tokens": 16}


def test_recurrent_lookup_reserves_final_prompt_token() -> None:
    """A recurrent full hit stops at the preceding checkpoint boundary."""
    request = _FakeRequest(list(range(128)))
    scheduler_adapter = MagicMock()
    scheduler_adapter.lmcache_tokens_per_chunk = 64
    scheduler_adapter.check_lookup_result.return_value = 64
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {}
    connector.scheduler_adapter = scheduler_adapter
    connector._reserve_last_token_for_lookup = True
    connector._save_unfull_chunk = False
    connector._hit_alignment_tokens = 64
    connector._boundary_state_groups = []
    connector._connector_stats = MagicMock()
    connector.lazy_offload = False

    matched_tokens, load_async = connector.get_num_new_matched_tokens(request, 0)

    assert (matched_tokens, load_async) == (64, True)
    scheduler_adapter.maybe_submit_lookup_request.assert_called_once_with(
        request.request_id,
        packed_token_ids=pack_token_ids(range(128)),
        cache_salt="",
        request_configs={"lmcache.hint.engine_computed_tokens": 0},
        reserve_last_token=True,
        include_unfull_chunk=False,
        start=0,
    )
    tracker = connector.request_trackers[request.request_id]
    assert tracker.num_lmcache_hit_tokens == 64


def _prepare_storable_tracker(request: _FakeRequest) -> LMCacheMPRequestTracker:
    """Give the tracker enough scheduled tokens and blocks to emit one
    store op covering the whole 8-token prompt (chunk size 4)."""
    tracker = LMCacheMPRequestTracker(request)
    tracker.allocated_block_ids = {0: [0, 1]}
    tracker.num_scheduled_tokens = 8
    tracker.num_engine_computed_tokens = 8
    return tracker


def test_store_metadata_uses_mm_adjusted_token_ids():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 2 + [3, 4, 5, 6]
    request = _make_mm_request(prompt, identifier="0xabcd", offset=2, length=2)
    tracker = _prepare_storable_tracker(request)

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, lmcache_tokens_per_chunk=4, group_tokens_per_block=[4]
    )

    assert metadata is not None
    v = list(mm_hash_to_token_values("0xabcd", 2))
    assert unpack_token_ids(metadata.op.token_bytes) == [1, 2, *v, 3, 4, 5, 6]
    assert metadata.op.start == 0
    assert metadata.op.end == 8


def test_store_metadata_preserves_request_configs():
    tracker = _prepare_storable_tracker(
        _FakeRequest(
            list(range(8)),
            sampling_params_extra_args={
                "kv_transfer_params": {"lmcache.skip_save": True}
            },
        )
    )

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, lmcache_tokens_per_chunk=4, group_tokens_per_block=[4]
    )

    assert metadata is not None
    assert metadata.request_configs == {"lmcache.skip_save": True}


def test_store_metadata_respects_max_offload_tokens():
    tracker = _prepare_storable_tracker(
        _FakeRequest(
            list(range(8)),
            sampling_params_extra_args={
                "kv_transfer_params": {"lmcache.max_offload_tokens": 4}
            },
        )
    )

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, lmcache_tokens_per_chunk=4, group_tokens_per_block=[4]
    )

    assert metadata is not None
    assert metadata.op.start == 0
    assert metadata.op.end == 4
    assert tracker.num_stored_tokens == 4
    assert (
        LMCacheMPRequestMetadata.GetStoreMetadata(
            tracker, lmcache_tokens_per_chunk=4, group_tokens_per_block=[4]
        )
        is None
    )


@pytest.mark.parametrize("prompt_length", [0, 34, 256, 290, 512])
@pytest.mark.parametrize("output_length", [100, 250])
@pytest.mark.parametrize("save_decode_cache", [False, True])
def test_store_metadata_decode_chunk_boundary(
    prompt_length: int, output_length: int, save_decode_cache: bool
) -> None:
    """Warm prompts must not write new chunks merely because decode fills one."""
    request = _FakeRequest(list(range(prompt_length)))
    tracker = LMCacheMPRequestTracker(request)
    tracker.num_stored_tokens = prompt_length // 256 * 256
    tracker.num_lmcache_hit_tokens = tracker.num_stored_tokens
    for token_id in range(output_length):
        request.append_decode_token(1000 + token_id)
    total_tokens = prompt_length + output_length
    tracker.num_scheduled_tokens = total_tokens - tracker.num_lmcache_hit_tokens
    tracker.num_engine_computed_tokens = total_tokens
    tracker.allocated_block_ids = {0: list(range((total_tokens + 15) // 16))}
    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, 256, [16], save_decode_cache=save_decode_cache
    )

    if save_decode_cache and total_tokens // 256 > prompt_length // 256:
        assert metadata is not None
        assert metadata.op.start == prompt_length // 256 * 256
        assert metadata.op.end == total_tokens // 256 * 256
        assert unpack_token_ids(metadata.op.token_bytes)[:prompt_length] == list(
            range(prompt_length)
        )
    else:
        assert metadata is None
        assert tracker.num_stored_tokens == prompt_length // 256 * 256


def test_retrieve_metadata_uses_mm_adjusted_token_ids():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 2 + [3, 4, 5, 6]
    request = _make_mm_request(prompt, identifier="0xabcd", offset=2, length=2)
    tracker = LMCacheMPRequestTracker(request)
    tracker.allocated_block_ids = {0: [0, 1]}
    tracker.num_lmcache_hit_tokens = 8
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    metadata = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, lmcache_tokens_per_chunk=4, group_tokens_per_block=[4]
    )

    assert metadata is not None
    v = list(mm_hash_to_token_values("0xabcd", 2))
    assert unpack_token_ids(metadata.op.token_bytes) == [1, 2, *v, 3, 4, 5, 6]
    assert metadata.op.start == 0
    assert metadata.op.end == 8


def test_recreated_tracker_keeps_original_prompt_boundary() -> None:
    """Recomputing a preempted request must not cache its old output tokens."""
    request = _FakeRequest(list(range(290)))
    for token_id in range(250):
        request.append_decode_token(1000 + token_id)
    tracker = LMCacheMPRequestTracker(request)
    tracker.allocated_block_ids = {0: list(range(34))}
    tracker.num_scheduled_tokens = 540
    tracker.num_engine_computed_tokens = 540

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 256, [16])

    assert metadata is not None
    assert (metadata.op.start, metadata.op.end) == (0, 256)
    assert LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 256, [16]) is None


def test_decode_cache_opt_in_preserves_per_request_store_limit() -> None:
    """Opting into output caching cannot override a per-request write budget."""
    request = _FakeRequest(
        list(range(290)),
        sampling_params_extra_args={
            "kv_transfer_params": {"lmcache.max_offload_tokens": 300}
        },
    )
    for token_id in range(250):
        request.append_decode_token(1000 + token_id)
    tracker = LMCacheMPRequestTracker(request)
    tracker.allocated_block_ids = {0: list(range(34))}
    tracker.num_scheduled_tokens = 540
    tracker.num_engine_computed_tokens = 540

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, 256, [16], save_decode_cache=True
    )

    assert metadata is not None
    assert (metadata.op.start, metadata.op.end) == (0, 256)


def test_store_metadata_ignores_scratch_groups():
    """Qwen3.8-Flash-Next geometry: the one-block QSA ring (group 1) must
    not cap the storable prefix at its eight slots."""
    tracker = LMCacheMPRequestTracker(_FakeRequest(list(range(3200))))
    tracker.allocated_block_ids = {0: [0, 1], 1: [9], 2: [2, 3], 3: [4, 5]}
    tracker.num_scheduled_tokens = 3200
    tracker.num_engine_computed_tokens = 3200

    metadata = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker,
        lmcache_tokens_per_chunk=1600,
        group_tokens_per_block=[1600, 0, 1600, 1600],
    )

    assert metadata is not None
    assert (metadata.op.start, metadata.op.end) == (0, 3200)
    assert metadata.op.block_ids == [[0, 1], [], [2, 3], [4, 5]]


def test_packed_token_ids_matches_one_shot_for_a_multimodal_request():
    prompt = [1, 2] + [IMAGE_PLACEHOLDER_ID] * 3 + [3, 4, 5]
    request = _make_mm_request(prompt, identifier="0xabcd", offset=2, length=3)
    request.prompt_token_ids = array("i", prompt)
    tracker = LMCacheMPRequestTracker(request)
    assert unpack_token_ids(tracker.packed_token_ids()) == tracker.get_token_ids(
        0, len(tracker.all_token_ids)
    )

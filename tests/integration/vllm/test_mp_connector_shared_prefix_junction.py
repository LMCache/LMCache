# SPDX-License-Identifier: Apache-2.0
"""The MP connector tells vLLM where a shared prefix lacks a recurrent state."""

# Standard
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.v1.common.custom_types import PrefetchHit  # noqa: E402

CHUNK = 16
PROMPT = list(range(6 * CHUNK))


@pytest.mark.parametrize(
    ("hit", "engine_hit", "engine_boundary", "hybrid", "expected"),
    [
        pytest.param((0, 3), 0, 0, True, 3, id="miss"),
        pytest.param((2, 4), 0, 0, True, 4, id="partial_hit"),
        pytest.param((2, 4), 2, 0, True, 4, id="past_the_engine_hit"),
        pytest.param((3, 0), 0, 0, True, 0, id="no_state_missing"),
        pytest.param((0, 3), 0, 4, True, 4, id="engine_boundary_is_deeper"),
        pytest.param((0, 3), 0, 1, True, 3, id="engine_boundary_is_shallower"),
        pytest.param((0, 3), 0, 0, False, 0, id="model_without_recurrent_state"),
    ],
)
def test_boundary_is_set_on_every_poll(
    hit: tuple[int, int],
    engine_hit: int,
    engine_boundary: int,
    hybrid: bool,
    expected: int,
) -> None:
    """All values are in chunks. vLLM resets the field on each poll, and polls
    again when it had no free blocks to admit the request."""
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {}
    connector.scheduler_adapter = MagicMock(lmcache_tokens_per_chunk=CHUNK)
    connector.scheduler_adapter.check_lookup_result.return_value = PrefetchHit(
        hit[0] * CHUNK, hit[1] * CHUNK
    )
    connector.lazy_offload = False
    connector._reserve_last_token_for_lookup = True
    connector._save_unfull_chunk = False
    connector._hit_alignment_tokens = CHUNK
    connector._connector_stats = MagicMock()
    connector._boundary_state_groups = [1] if hybrid else []
    request: Any = SimpleNamespace(
        request_id="req",
        status=None,
        cache_salt="",
        lora_request=None,
        prompt_token_ids=PROMPT,
        all_token_ids=PROMPT,
        num_prompt_tokens=len(PROMPT),
        num_computed_tokens=0,
        mm_features=[],
    )

    for _ in range(2):
        request.shared_prefix_boundary = engine_boundary * CHUNK
        connector.get_num_new_matched_tokens(request, engine_hit * CHUNK)
        assert request.shared_prefix_boundary == expected * CHUNK

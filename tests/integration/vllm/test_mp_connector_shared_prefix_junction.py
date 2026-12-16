# SPDX-License-Identifier: Apache-2.0
"""The MP connector tells vLLM where a shared prefix lacks a recurrent state."""

# Standard
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.v1.request import RequestStatus  # noqa: E402

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.v1.common.custom_types import PrefetchStatus  # noqa: E402
from tests.v1.mp_scheduler_adapter_test_utils import (  # noqa: E402
    make_request_client,
    make_scheduler_adapter,
    ready_future,
)

CHUNK = 16
PROMPT = 6 * CHUNK


def _connector(
    monkeypatch: pytest.MonkeyPatch, *statuses: PrefetchStatus, hybrid: bool = True
) -> LMCacheMPConnector:
    """Return a connector over one server per status."""
    clients = {f"s{i}": make_request_client(CHUNK) for i in range(len(statuses))}
    for client, status in zip(clients.values(), statuses, strict=True):
        client.lookup.return_value = ready_future(None)
        client.query_prefetch_status.return_value = ready_future(status)
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {}
    connector.scheduler_adapter = make_scheduler_adapter(monkeypatch, clients, CHUNK)
    connector.lazy_offload = False
    connector._reserve_last_token_for_lookup = True
    connector._save_unfull_chunk = False
    connector._hit_alignment_tokens = CHUNK
    connector._connector_stats = MagicMock()
    connector._boundary_state_groups = [1] if hybrid else []
    return connector


def _request() -> Any:
    return SimpleNamespace(
        request_id="req",
        status=RequestStatus.WAITING,
        cache_salt="",
        lora_request=None,
        prompt_token_ids=list(range(PROMPT)),
        all_token_ids=list(range(PROMPT)),
        num_prompt_tokens=PROMPT,
        num_computed_tokens=0,
        mm_features=[],
        sampling_params=None,
        shared_prefix_boundary=0,
    )


def _poll(
    connector: LMCacheMPConnector,
    request: Any,
    engine_hit: int = 0,
    engine_junction: int = 0,
) -> tuple[int | None, bool]:
    """Poll as vLLM does: its own lookup rewrites the junction first."""
    request.shared_prefix_boundary = engine_junction
    return connector.get_num_new_matched_tokens(cast(Any, request), engine_hit)


def test_miss_with_stored_attention_data_sets_the_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _connector(monkeypatch, PrefetchStatus(0, 3 * CHUNK))
    request = _request()

    assert _poll(connector, request) == (0, False)
    assert request.shared_prefix_boundary == 3 * CHUNK


def test_junction_survives_a_failed_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out of blocks, vLLM keeps the request waiting and polls it again, with
    the junction reset by its own lookup."""
    connector = _connector(monkeypatch, PrefetchStatus(0, 3 * CHUNK))
    request = _request()

    for _ in range(3):
        assert _poll(connector, request) == (0, False)
        assert request.shared_prefix_boundary == 3 * CHUNK


def test_partial_hit_sets_a_junction_past_the_loaded_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _connector(monkeypatch, PrefetchStatus(2 * CHUNK, 4 * CHUNK))
    request = _request()

    assert _poll(connector, request) == (2 * CHUNK, True)
    assert request.shared_prefix_boundary == 4 * CHUNK


@pytest.mark.parametrize(
    ("status", "engine_hit", "engine_junction", "expected"),
    [
        pytest.param(PrefetchStatus(3 * CHUNK, 3 * CHUNK), 0, 0, 0, id="full_hit"),
        pytest.param(PrefetchStatus(0, 0), 0, 0, 0, id="nothing_stored"),
        pytest.param(PrefetchStatus(0), 0, 0, 0, id="server_without_the_field"),
        pytest.param(
            PrefetchStatus(0, 3 * CHUNK), 0, 4 * CHUNK, 4 * CHUNK, id="engine_is_deeper"
        ),
        pytest.param(
            PrefetchStatus(0, 3 * CHUNK), 0, CHUNK, 3 * CHUNK, id="lmcache_is_deeper"
        ),
        pytest.param(
            PrefetchStatus(2 * CHUNK, 2 * CHUNK), 2 * CHUNK, 0, 0, id="engine_hit_only"
        ),
        pytest.param(
            PrefetchStatus(2 * CHUNK, 4 * CHUNK),
            2 * CHUNK,
            0,
            4 * CHUNK,
            id="past_the_engine_hit",
        ),
    ],
)
def test_junction_is_the_deepest_prefix_without_a_state(
    monkeypatch: pytest.MonkeyPatch,
    status: PrefetchStatus,
    engine_hit: int,
    engine_junction: int,
    expected: int,
) -> None:
    connector = _connector(monkeypatch, status)
    request = _request()

    _poll(connector, request, engine_hit, engine_junction)

    assert request.shared_prefix_boundary == expected


def test_one_server_holding_the_state_does_not_hide_the_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every server must serve the prefix, so the one without a state counts."""
    connector = _connector(
        monkeypatch, PrefetchStatus(3 * CHUNK, 3 * CHUNK), PrefetchStatus(0, 3 * CHUNK)
    )
    request = _request()

    assert _poll(connector, request) == (0, False)
    assert request.shared_prefix_boundary == 3 * CHUNK


def test_model_without_recurrent_state_gets_no_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _connector(monkeypatch, PrefetchStatus(0, 3 * CHUNK), hybrid=False)
    request = _request()

    assert _poll(connector, request) == (0, False)
    assert request.shared_prefix_boundary == 0

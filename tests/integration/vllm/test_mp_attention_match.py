# SPDX-License-Identifier: Apache-2.0
"""The MP connector asks vLLM to save a recurrent state for a shared prefix.

Covers the client side of ``QUERY_ATTENTION_MATCH``: the scheduler adapter
that sends it, and the connector that sets ``request.shared_prefix_boundary``
from the answer.
"""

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
from lmcache.v1.transport.futures import MessagingFuture  # noqa: E402
from tests.v1.mp_scheduler_adapter_test_utils import (  # noqa: E402
    make_request_client,
    make_scheduler_adapter,
    ready_future,
)

CHUNK = 16
PROMPT = 5 * CHUNK


def _adapter(monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any]):
    """A scheduler adapter whose servers answer QUERY_ATTENTION_MATCH."""
    clients = {url: make_request_client(CHUNK) for url in answers}
    for url, answer in answers.items():
        clients[url].query_attention_match.return_value = answer
    return make_scheduler_adapter(monkeypatch, clients, CHUNK)


def test_adapter_returns_the_smallest_answer_of_all_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(
        monkeypatch,
        {"a": ready_future(3 * CHUNK), "b": ready_future(2 * CHUNK)},
    )

    assert adapter.check_attention_match("req-0") == 2 * CHUNK


def test_adapter_does_not_wait_for_a_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slow: MessagingFuture[int] = MessagingFuture()
    adapter = _adapter(monkeypatch, {"a": ready_future(3 * CHUNK), "b": slow})

    assert adapter.check_attention_match("req-0") is None
    assert adapter.check_attention_match("req-0") is None
    slow.set_result(2 * CHUNK)

    assert adapter.check_attention_match("req-0") == 2 * CHUNK
    # Each server was asked once.
    adapter.req_clients["b"].query_attention_match.assert_called_once_with("req-0")


def test_adapter_returns_zero_when_a_reply_is_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(monkeypatch, {"a": MessagingFuture()})
    adapter._mq_timeout = 0.0

    assert adapter.check_attention_match("req-0") == 0


def test_adapter_returns_zero_when_a_server_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed: MessagingFuture[int] = MessagingFuture()
    failed.set_exception(RuntimeError("server error"))
    adapter = _adapter(monkeypatch, {"a": ready_future(3 * CHUNK), "b": failed})

    assert adapter.check_attention_match("req-0") == 0


def test_adapter_does_not_ask_an_unhealthy_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(monkeypatch, {"a": ready_future(3 * CHUNK)})
    adapter._health_events["a"].clear()

    assert adapter.check_attention_match("req-0") == 0
    adapter.req_clients["a"].query_attention_match.assert_not_called()


def test_adapter_forgets_a_request_that_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(monkeypatch, {"a": MessagingFuture()})
    assert adapter.check_attention_match("req-0") is None

    adapter.cleanup_lookup_result("req-0")

    assert adapter._attention_matches == {}


def _connector(attention_match: int | None, hybrid: bool = True):
    """A connector whose lookup misses, and the request it is polled with.

    Args:
        attention_match: Answer of QUERY_ATTENTION_MATCH, in tokens; None
            while the answer is awaited.
        hybrid: Whether the model has an align-mode recurrent-state group.
    """
    adapter = MagicMock()
    adapter.lmcache_tokens_per_chunk = CHUNK
    adapter.check_lookup_result.return_value = 0
    adapter.check_attention_match.return_value = attention_match
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {}
    connector.scheduler_adapter = adapter
    connector._reserve_last_token_for_lookup = False
    connector._save_unfull_chunk = False
    connector._hit_alignment_tokens = CHUNK
    connector._connector_stats = MagicMock()
    connector.lazy_offload = False
    connector._boundary_state_groups = [1] if hybrid else []
    request = SimpleNamespace(
        request_id="req-0",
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
    return connector, adapter, cast(Any, request)


def test_miss_with_attention_data_sets_the_boundary() -> None:
    connector, _, request = _connector(attention_match=3 * CHUNK)

    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)

    assert request.shared_prefix_boundary == 3 * CHUNK


def test_request_waits_while_the_answer_is_awaited() -> None:
    connector, adapter, request = _connector(attention_match=None)

    # vLLM does not schedule the request yet and asks again.
    assert connector.get_num_new_matched_tokens(request, 0) == (None, True)
    assert request.shared_prefix_boundary == 0

    adapter.check_attention_match.return_value = 3 * CHUNK
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    assert request.shared_prefix_boundary == 3 * CHUNK


def test_server_is_asked_once_for_each_request() -> None:
    connector, adapter, request = _connector(attention_match=3 * CHUNK)

    connector.get_num_new_matched_tokens(request, 0)
    connector.get_num_new_matched_tokens(request, 0)

    adapter.check_attention_match.assert_called_once_with("req-0")


def test_model_without_recurrent_state_does_not_ask() -> None:
    connector, adapter, request = _connector(attention_match=3 * CHUNK, hybrid=False)

    connector.get_num_new_matched_tokens(request, 0)

    adapter.check_attention_match.assert_not_called()
    assert request.shared_prefix_boundary == 0


def test_hit_in_the_vllm_prefix_cache_does_not_ask() -> None:
    # vLLM found the prefix in its own cache and applies its own rule.
    connector, adapter, request = _connector(attention_match=3 * CHUNK)

    connector.get_num_new_matched_tokens(request, 2 * CHUNK)

    adapter.check_attention_match.assert_not_called()


def test_boundary_that_vllm_set_further_is_kept() -> None:
    connector, _, request = _connector(attention_match=2 * CHUNK)
    request.shared_prefix_boundary = 3 * CHUNK

    connector.get_num_new_matched_tokens(request, 0)

    assert request.shared_prefix_boundary == 3 * CHUNK


def test_attention_data_for_the_whole_prompt_sets_no_boundary() -> None:
    # vLLM saves a state at the end of the prompt in any case.
    connector, _, request = _connector(attention_match=PROMPT)

    connector.get_num_new_matched_tokens(request, 0)

    assert request.shared_prefix_boundary == 0


def test_vllm_without_the_field_is_left_alone() -> None:
    connector, adapter, request = _connector(attention_match=3 * CHUNK)
    del request.shared_prefix_boundary

    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)

    adapter.check_attention_match.assert_not_called()
    assert not hasattr(request, "shared_prefix_boundary")

# SPDX-License-Identifier: Apache-2.0
"""Per-request external KV lookup bypass for token dropping."""

# Future
from __future__ import annotations

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_module
from lmcache.v1.common.token_codec import pack_token_ids
from tests.v1.test_token_drop_store_bypass import make_connector, make_request


def test_token_drop_skips_eager_and_scheduler_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, _ = make_connector(monkeypatch)
    admitted = []
    monkeypatch.setattr(
        connector_module,
        "admit_token_drop_request",
        lambda request, *args: admitted.append(request),
    )
    request = make_request()
    connector.on_new_request(request)
    assert admitted == [request]
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()
    connector.scheduler_adapter.check_lookup_result.assert_not_called()


def test_normal_request_still_submits_eager_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, _ = make_connector(monkeypatch)
    request = make_request()
    request.sampling_params.extra_args = None
    connector.on_new_request(request)
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_called_once_with(
        "req",
        packed_token_ids=pack_token_ids([1, 2, 3]),
        cache_salt="",
        request_configs=None,
        reserve_last_token=False,
        include_unfull_chunk=False,
    )


def test_mixed_requests_bypass_only_token_drop_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, _ = make_connector(monkeypatch)
    token_drop_request = make_request()
    token_drop_request.request_id = "td"
    connector.on_new_request(token_drop_request)
    assert connector.get_num_new_matched_tokens(token_drop_request, 0) == (0, False)
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()

    normal_request = make_request()
    normal_request.sampling_params.extra_args = None
    connector.on_new_request(normal_request)
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_called_once_with(
        "req",
        packed_token_ids=pack_token_ids([1, 2, 3]),
        cache_salt="",
        request_configs=None,
        reserve_last_token=False,
        include_unfull_chunk=False,
    )

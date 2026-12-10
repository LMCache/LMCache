# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the vLLM MP connector's bounded SWA replay opt-in."""

# Third Party
import pytest

_CONNECTOR_MODULE = "lmcache.integration.vllm.lmcache_mp_connector"


@pytest.mark.parametrize(
    "extra_config, expected",
    [
        ({}, False),
        ({"lmcache.mp.rebuild_sliding_window": True}, True),
        ({"lmcache.mp.rebuild_sliding_window": False}, False),
        ({"lmcache.mp.rebuild_sliding_window": "false"}, False),
    ],
)
def test_connector_requests_sliding_window_replay(
    extra_config: dict[str, bool | str], expected: bool
) -> None:
    """vLLM's connector factory exposes the configured replay opt-in."""
    pytest.importorskip(_CONNECTOR_MODULE, reason="requires vLLM")

    # Third Party
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    config = KVTransferConfig(
        kv_connector="LMCacheMPConnector",
        kv_role="kv_both",
        kv_connector_module_path=_CONNECTOR_MODULE,
        kv_connector_extra_config=extra_config,
    )
    connector_cls = KVConnectorFactory.get_connector_class(config)

    assert connector_cls.requests_sliding_window_replay(config) is expected

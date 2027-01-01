# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``max_capacity_gb`` warning of the native_plugin and
resp L2 adapter configs (no native extension required).

``max_capacity_gb`` only declares capacity for usage accounting; eviction runs
only when the adapter spec also carries an ``eviction`` block. These tests pin
the warning that makes that non-enforcement visible, as the fs_native adapter
already does.
"""

# Standard
from unittest.mock import patch

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters import (
    native_plugin_l2_adapter,
    resp_l2_adapter,
)

CASES = [
    pytest.param(
        native_plugin_l2_adapter,
        native_plugin_l2_adapter.NativePluginL2AdapterConfig,
        {
            "type": "native_plugin",
            "module_path": "my_ext.connector",
            "class_name": "MyConnectorClient",
        },
        "my_ext.connector",
        id="native_plugin",
    ),
    pytest.param(
        resp_l2_adapter,
        resp_l2_adapter.RESPL2AdapterConfig,
        {"type": "resp", "host": "localhost", "port": 6379},
        "localhost",
        id="resp",
    ),
]


def _from_dict(module, config_cls, base, **extra):
    """Parse a config spec, returning (config, warning_calls)."""
    with patch.object(module.logger, "warning") as warn:
        cfg = config_cls.from_dict({**base, **extra})
    return cfg, warn.call_args_list


@pytest.mark.parametrize("module,config_cls,base,ident", CASES)
class TestCapacityEvictionWarning:
    def test_capacity_without_eviction_warns(self, module, config_cls, base, ident):
        cfg, warnings = _from_dict(module, config_cls, base, max_capacity_gb=4000)
        assert cfg.max_capacity_gb == 4000
        assert len(warnings) == 1
        msg = warnings[0][0][0] % tuple(warnings[0][0][1:])
        assert "eviction" in msg
        assert "4000" in msg
        assert ident in msg

    def test_capacity_with_eviction_does_not_warn(
        self, module, config_cls, base, ident
    ):
        cfg, warnings = _from_dict(
            module,
            config_cls,
            base,
            max_capacity_gb=4000,
            eviction={"eviction_policy": "LRU"},
        )
        assert cfg.max_capacity_gb == 4000
        assert warnings == []

    def test_no_capacity_does_not_warn(self, module, config_cls, base, ident):
        cfg, warnings = _from_dict(module, config_cls, base)
        assert cfg.max_capacity_gb == 0
        assert warnings == []

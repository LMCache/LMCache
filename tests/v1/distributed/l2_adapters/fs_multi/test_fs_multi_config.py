# SPDX-License-Identifier: Apache-2.0
"""Config parsing for the fs_multi L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 1-9).
"""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2AdapterConfig,
)


def _cfg(spec: dict) -> FSMultiL2AdapterConfig:
    merged = {"type": "fs_multi", **spec}
    return FSMultiL2AdapterConfig.from_dict(merged)


class TestPathsParsing:
    def test_list_and_comma_forms_parse_identically(self) -> None:
        from_list = _cfg({"paths": ["/mnt/d0/lmc", "/mnt/d1/lmc"]})
        from_comma = _cfg({"paths": " /mnt/d0/lmc , /mnt/d1/lmc "})

        assert from_list.paths == ["/mnt/d0/lmc", "/mnt/d1/lmc"]
        assert from_comma.paths == from_list.paths
        assert from_comma.per_disk_capacity_gb == from_list.per_disk_capacity_gb
        assert from_comma.selection_algo == from_list.selection_algo

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param({}, id="missing"),
            pytest.param({"paths": []}, id="empty-list"),
            pytest.param({"paths": ["/a", ""]}, id="empty-element"),
            pytest.param({"paths": ["/a", 3]}, id="non-string-element"),
            pytest.param({"paths": "/a,,/b"}, id="comma-empty-element"),
            pytest.param({"paths": 5}, id="not-a-list-or-string"),
        ],
    )
    def test_invalid_paths_are_rejected(self, spec: dict) -> None:
        with pytest.raises(ValueError, match="paths"):
            FSMultiL2AdapterConfig.from_dict({"type": "fs_multi", **spec})

    def test_duplicate_paths_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            _cfg({"paths": ["/a", "/a"]})
        with pytest.raises(ValueError):
            _cfg({"paths": "/a, /a"})


class TestFieldValidation:
    def test_per_disk_capacity_gb_validation(self) -> None:
        with pytest.raises(ValueError):
            _cfg({"paths": ["/a"], "per_disk_capacity_gb": -1.0})
        with pytest.raises(ValueError):
            _cfg({"paths": ["/a"], "per_disk_capacity_gb": True})
        with pytest.raises(ValueError):
            _cfg({"paths": ["/a"], "per_disk_capacity_gb": "10"})
        assert _cfg({"paths": ["/a"]}).per_disk_capacity_gb == 0.0

    def test_selection_algo_validation(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            _cfg({"paths": ["/a"], "selection_algo": "round_robin"})
        assert "uniform_random" in str(excinfo.value)
        assert _cfg({"paths": ["/a"]}).selection_algo == "uniform_random"
        assert (
            _cfg({"paths": ["/a"], "selection_algo": "uniform_random"}).selection_algo
            == "uniform_random"
        )


class TestRejectedCommonKeys:
    def test_eviction_block_is_rejected(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            _cfg(
                {
                    "paths": ["/a"],
                    "eviction": {
                        "eviction_policy": "LRU",
                        "trigger_watermark": 0.8,
                        "eviction_ratio": 0.2,
                    },
                }
            )
        assert "per-disk" in str(excinfo.value).lower()

    def test_shared_is_rejected(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            _cfg({"paths": ["/a"], "shared": True})
        message = str(excinfo.value).lower()
        assert "shared" in message
        assert "accounting" in message

    def test_help_covers_fields_and_rejections(self) -> None:
        text = FSMultiL2AdapterConfig.help()
        for token in (
            "paths",
            "per_disk_capacity_gb",
            "selection_algo",
            "uniform_random",
            "eviction",
            "shared",
        ):
            assert token in text

    def test_optional_keys_are_accepted(self) -> None:
        cfg = _cfg(
            {
                "paths": ["/a"],
                "serde": {"type": "fp8", "fp8_dtype": "float8_e4m3fn"},
                "persist_enabled": False,
                "random_seed": 7,
            }
        )
        assert cfg.paths == ["/a"]
        assert cfg.random_seed == 7
        cfg = _cfg({"paths": ["/a"], "persist_enabled": True})
        assert cfg.paths == ["/a"]
        assert cfg.random_seed is None

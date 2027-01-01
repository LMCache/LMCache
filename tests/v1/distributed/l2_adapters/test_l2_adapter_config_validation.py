# SPDX-License-Identifier: Apache-2.0
"""Regression tests for L2 adapter config numeric, boolean, and port validation."""

# Standard
import math

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.bigtable_l2_adapter import (
    BigtableL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.nixl_native_l2_adapter import (
    NixlNativeL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.s3_l2_adapter import S3L2AdapterConfig
from lmcache.v1.distributed.l2_adapters.valkey_l2_adapter import ValkeyL2AdapterConfig

NON_FINITE_VALUES = [float("nan"), float("inf"), float("-inf")]


class TestValkeyConfigValidation:
    @pytest.mark.parametrize("bad_port", [0, -1, 65536, 99999])
    def test_rejects_out_of_range_ports_from_dict(self, bad_port: int) -> None:
        with pytest.raises(ValueError, match="port"):
            ValkeyL2AdapterConfig.from_dict({"startup_nodes": f"127.0.0.1:{bad_port}"})

    @pytest.mark.parametrize("bad_port", [0, -1, 65536, 99999])
    def test_rejects_out_of_range_ports_in_init(self, bad_port: int) -> None:
        with pytest.raises(ValueError, match="startup_nodes"):
            ValkeyL2AdapterConfig(startup_nodes=[("127.0.0.1", bad_port)])

    def test_accepts_boundary_valid_ports(self) -> None:
        cfg = ValkeyL2AdapterConfig.from_dict({"startup_nodes": "127.0.0.1:1,h:65535"})
        assert cfg.startup_nodes == [("127.0.0.1", 1), ("h", 65535)]

    @pytest.mark.parametrize("bad_val", [-1.0, *NON_FINITE_VALUES])
    def test_rejects_negative_or_non_finite_capacity_from_dict(
        self, bad_val: float
    ) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            ValkeyL2AdapterConfig.from_dict(
                {"startup_nodes": "127.0.0.1:6379", "max_capacity_gb": bad_val}
            )

    @pytest.mark.parametrize(
        "bad_val", [True, False, -1.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_rejects_bool_negative_or_non_finite_capacity_in_init(
        self, bad_val: object
    ) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            ValkeyL2AdapterConfig(
                startup_nodes=[("127.0.0.1", 6379)],
                max_capacity_gb=bad_val,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("field", ["request_timeout", "connection_timeout"])
    @pytest.mark.parametrize(
        "bad_val",
        [True, False, 0, -1.0, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_timeouts(self, field: str, bad_val: object) -> None:
        with pytest.raises(ValueError, match=field):
            ValkeyL2AdapterConfig.from_dict(
                {"startup_nodes": "127.0.0.1:6379", field: bad_val}
            )
        with pytest.raises(ValueError, match=field):
            ValkeyL2AdapterConfig(
                startup_nodes=[("127.0.0.1", 6379)],
                **{field: bad_val},  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("bad_val", [True, False, -1, 1.5, "2"])
    def test_rejects_invalid_database_id(self, bad_val: object) -> None:
        with pytest.raises(ValueError, match="database_id"):
            ValkeyL2AdapterConfig.from_dict(
                {"startup_nodes": "127.0.0.1:6379", "database_id": bad_val}
            )
        if not isinstance(bad_val, str):
            with pytest.raises(ValueError, match="database_id"):
                ValkeyL2AdapterConfig(
                    startup_nodes=[("127.0.0.1", 6379)],
                    database_id=bad_val,  # type: ignore[arg-type]
                )


class TestS3ConfigValidation:
    @pytest.mark.parametrize(
        "bad_val",
        [True, False, -0.5, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_max_capacity_gb(self, bad_val: object) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            S3L2AdapterConfig.from_dict(
                {
                    "s3_endpoint": "s3://my-bucket.s3.us-east-1.amazonaws.com",
                    "s3_region": "us-east-1",
                    "max_capacity_gb": bad_val,
                }
            )


class TestFSNativeConfigValidation:
    @pytest.mark.parametrize("field", ["num_workers", "read_ahead_size"])
    @pytest.mark.parametrize("bad_val", [True, False])
    def test_rejects_bool_for_int_fields(self, field: str, bad_val: bool) -> None:
        with pytest.raises(ValueError, match=field):
            FSNativeL2AdapterConfig.from_dict(
                {"base_path": "/tmp/cache", field: bad_val}
            )

    @pytest.mark.parametrize(
        "bad_val",
        [True, False, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_bool_or_non_finite_max_capacity_gb(self, bad_val: object) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            FSNativeL2AdapterConfig.from_dict(
                {"base_path": "/tmp/cache", "max_capacity_gb": bad_val}
            )


class TestNixlNativeConfigValidation:
    @pytest.mark.parametrize("bad_val", NON_FINITE_VALUES)
    def test_rejects_non_finite_max_capacity_gb(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            NixlNativeL2AdapterConfig.from_dict(
                {"backend": "POSIX", "max_capacity_gb": bad_val}
            )

    def test_accepts_finite_non_negative_capacity(self) -> None:
        cfg = NixlNativeL2AdapterConfig.from_dict(
            {"backend": "POSIX", "max_capacity_gb": 10.5}
        )
        assert math.isfinite(cfg.max_capacity_gb)
        assert cfg.max_capacity_gb == 10.5


class TestBigtableConfigValidation:
    @staticmethod
    def _base_dict() -> dict[str, object]:
        return {
            "bigtable_project_id": "proj",
            "bigtable_instance_id": "inst",
            "bigtable_table_name": "tbl",
        }

    @pytest.mark.parametrize(
        "bad_val",
        [True, False, -1.0, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_max_capacity_gb(self, bad_val: object) -> None:
        with pytest.raises(ValueError, match="max_capacity_gb"):
            BigtableL2AdapterConfig.from_dict(
                {**self._base_dict(), "max_capacity_gb": bad_val}
            )

    @pytest.mark.parametrize("bad_val", [True, False, -1, 1.5, "2"])
    def test_rejects_invalid_layer_group_size(self, bad_val: object) -> None:
        with pytest.raises(ValueError, match="layer_group_size"):
            BigtableL2AdapterConfig.from_dict(
                {**self._base_dict(), "layer_group_size": bad_val}
            )

    def test_allows_zero_layer_group_size(self) -> None:
        cfg = BigtableL2AdapterConfig.from_dict(
            {**self._base_dict(), "layer_group_size": 0}
        )
        assert cfg.layer_group_size == 0

    @pytest.mark.parametrize("field", ["num_layers", "kv_size"])
    @pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5, "2"])
    def test_rejects_invalid_positive_int_fields(
        self, field: str, bad_val: object
    ) -> None:
        with pytest.raises(ValueError, match=field):
            BigtableL2AdapterConfig.from_dict({**self._base_dict(), field: bad_val})

# SPDX-License-Identifier: Apache-2.0
"""Validation tests for ``AerospikeL2AdapterConfig.from_dict``."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.factory import ensure_adapter_loaded


class TestAerospikeConfigValidation:
    """Numeric type and finiteness validation for Aerospike adapter configs."""

    @pytest.mark.parametrize(
        "field,value",
        [
            ("num_workers", True),
            ("num_workers", False),
            ("num_workers", 1.5),
            ("read_timeout_ms", True),
            ("read_timeout_ms", False),
            ("write_timeout_ms", True),
            ("write_timeout_ms", False),
            ("default_ttl_seconds", True),
            ("default_ttl_seconds", False),
            ("target_segment_bytes", True),
            ("target_segment_bytes", False),
            ("max_record_bytes", True),
            ("max_record_bytes", False),
        ],
    )
    def test_integer_fields_reject_booleans_and_floats(
        self, field: str, value: object
    ) -> None:
        ensure_adapter_loaded("aerospike")
        # First Party
        from lmcache.v1.distributed.l2_adapters.aerospike_l2_adapter import (
            AerospikeL2AdapterConfig,
        )

        with pytest.raises(ValueError, match=field):
            AerospikeL2AdapterConfig.from_dict(
                {"type": "aerospike", "hosts": "h:3000", field: value}
            )

    @pytest.mark.parametrize(
        "value",
        [True, False, float("nan"), float("inf"), float("-inf"), -1, "10"],
    )
    def test_max_capacity_gb_rejects_booleans_and_non_finite_values(
        self, value: object
    ) -> None:
        ensure_adapter_loaded("aerospike")
        # First Party
        from lmcache.v1.distributed.l2_adapters.aerospike_l2_adapter import (
            AerospikeL2AdapterConfig,
        )

        with pytest.raises(ValueError, match="max_capacity_gb"):
            AerospikeL2AdapterConfig.from_dict(
                {"type": "aerospike", "hosts": "h:3000", "max_capacity_gb": value}
            )

    def test_valid_numeric_values_are_accepted(self) -> None:
        ensure_adapter_loaded("aerospike")
        # First Party
        from lmcache.v1.distributed.l2_adapters.aerospike_l2_adapter import (
            AerospikeL2AdapterConfig,
        )

        cfg = AerospikeL2AdapterConfig.from_dict(
            {
                "type": "aerospike",
                "hosts": "h:3000",
                "num_workers": 4,
                "read_timeout_ms": 500,
                "write_timeout_ms": 1500,
                "default_ttl_seconds": 0,
                "target_segment_bytes": 0,
                "max_record_bytes": 0,
                "max_capacity_gb": 12.5,
            }
        )
        assert cfg.num_workers == 4
        assert cfg.max_capacity_gb == 12.5

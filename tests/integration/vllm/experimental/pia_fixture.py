# SPDX-License-Identifier: Apache-2.0
"""Interchange example shared by the scheduler and contract tests."""

# Standard
from typing import Any
import hashlib


def pia_example() -> dict[str, Any]:
    """Return an independent example of a completed, unsafe selection replay."""
    return {
        "schema": "lmcache.pia.v1",
        "model": "test-model",
        "rules": [
            {
                "algorithm": "selector",
                "adapter_version": "1",
                "registration_sha256": "1" * 64,
                "config_sha256": hashlib.sha256(b'{"budget_k":2}').hexdigest(),
                "budget_k": 2,
                "run_id": "run-" + "2" * 32,
                "result_sha256": "3" * 64,
                "evidence_kind": "synthetic_control",
                "classification": "DANGEROUS_FOR_PREFIX_SHARING",
                "status": "FAIL",
                "repeatable": True,
            }
        ],
    }

# SPDX-License-Identifier: Apache-2.0
"""Deny publication of request-local KV and its descendants."""

# Standard
from collections.abc import Mapping
from enum import Enum
import hashlib
import json

# First Party
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
from lmcache.integration.vllm.experimental.token_drop import parse_token_drop_spec


class PrefixRoute(Enum):
    """Permitted operations on the dense namespace for an entire request."""

    DENSE = "dense"
    PRIVATE = "private"
    RESTORE_ONLY = "restore_only"


def prefix_route(
    report: PIAReport, configs: Mapping[str, object] | None
) -> PrefixRoute:
    """Choose how a request uses dense storage.

    Args:
        report: Scheduler's immutable PIA report.
        configs: Extracted LMCache request fields.

    Returns:
        Dense for ordinary requests, read-only on a pinned rule match, or
        private recompute for every other selection, including invalid ones.
    """
    if report.requires_continuation:
        return PrefixRoute.PRIVATE
    if not configs:
        return PrefixRoute.DENSE
    if "lmcache.mp.rkv_budget" in configs:
        return PrefixRoute.PRIVATE
    if "lmcache.token_drop" not in configs:
        return PrefixRoute.DENSE
    if not report.candidates:
        return PrefixRoute.PRIVATE
    try:
        spec = parse_token_drop_spec(configs)
        if spec is None or type(spec.config.get("budget_k")) is not int:
            return PrefixRoute.PRIVATE
        data = json.dumps(
            spec.config, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    except (TypeError, ValueError, RecursionError):
        # Malformed requests must never fall through to dense publication.
        return PrefixRoute.PRIVATE
    key = (spec.algorithm, hashlib.sha256(data).hexdigest(), spec.config["budget_k"])
    if key in report.candidates:
        return PrefixRoute.RESTORE_ONLY
    return PrefixRoute.PRIVATE

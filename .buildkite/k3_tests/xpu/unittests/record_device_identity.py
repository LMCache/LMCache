# SPDX-License-Identifier: Apache-2.0
"""Check the single-XPU allocation before running unit tests."""

# Standard
from datetime import datetime, timezone
from uuid import UUID
import os
import sys

_LOG_PREFIX = "[intel-xpu-unit-tests]"
_UUID_LOG_DEADLINE = datetime(2026, 12, 29, 5, 34, tzinfo=timezone.utc)


def main() -> None:
    """Require one usable XPU with a readable runtime UUID."""
    try:
        # Third Party
        import torch
    except (ImportError, OSError, RuntimeError):
        raise SystemExit(f"{_LOG_PREFIX} ERROR: Cannot load PyTorch") from None

    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise SystemExit(f"{_LOG_PREFIX} ERROR: Intel XPU is not available")
        device_count = xpu.device_count()
    except (AssertionError, OSError, RuntimeError):
        raise SystemExit(f"{_LOG_PREFIX} ERROR: Cannot query Intel XPU") from None

    if device_count != 1:
        raise SystemExit(
            f"{_LOG_PREFIX} ERROR: Expected exactly one allocated XPU, found "
            f"{device_count}"
        )

    try:
        uuid = getattr(xpu.get_device_properties(0), "uuid", None)
        runtime_uuid = str(uuid).strip() if uuid is not None else ""
    except (AssertionError, OSError, RuntimeError):
        raise SystemExit(f"{_LOG_PREFIX} ERROR: Cannot read Level Zero UUID") from None
    if not runtime_uuid:
        raise SystemExit(
            f"{_LOG_PREFIX} ERROR: Level Zero UUID is unavailable for XPU 0"
        )

    if (
        os.environ.get("BUILDKITE_AGENT_META_DATA_QUEUE") != "intel-xpu"
        or datetime.now(timezone.utc) >= _UUID_LOG_DEADLINE
    ):
        return

    try:
        public_uuid = UUID(runtime_uuid)
    except ValueError:
        print(
            f"{_LOG_PREFIX} WARNING: Unexpected UUID format; not logged",
            file=sys.stderr,
        )
        return

    print(f"{_LOG_PREFIX} level_zero_uuid={public_uuid}", flush=True)


if __name__ == "__main__":
    main()

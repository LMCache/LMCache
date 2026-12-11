# SPDX-License-Identifier: Apache-2.0
"""Select two free Ascend NPUs using ``torch.npu``.

Prints ``<id0>,<id1>`` (logical device IDs for ``ASCEND_RT_VISIBLE_DEVICES``)
to stdout and exits non-zero if two free NPUs are not available.

An explicit ID list may name more than two devices (a slice). The first two
under 10% HBM are printed.

Works on 910B, 910C, and inside containers with a subset of ``/dev/davinci*``
nodes without ``npu-smi`` or DCMI ``ctypes`` bindings.

Usage: python3 pick_free_npus.py [ASCEND_RT_VISIBLE_DEVICES]
"""

# Standard
from typing import Any
import os
import sys

# Clear any inherited mask before importing torch_npu so device indices match
# the full set of NPUs visible to the container.
os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)

# Third Party
import torch

if not hasattr(torch, "npu"):
    # Third Party
    import torch_npu  # type: ignore[import-not-found]  # noqa: F401

_NPU: Any = getattr(torch, "npu", None)
if _NPU is None:
    raise SystemExit("torch.npu is unavailable")


def _is_busy(idx: int) -> bool:
    try:
        free_b, total_b = _NPU.mem_get_info(idx)
    except RuntimeError:
        return True
    if total_b == 0:
        return True
    return (total_b - free_b) * 10 > total_b


def main() -> None:
    count = _NPU.device_count()
    raw = sys.argv[1] if len(sys.argv) > 1 else ""
    requested = [x.strip() for x in raw.split(",") if x.strip()]

    if requested:
        if (
            len(requested) < 2
            or not all(x.isdigit() for x in requested)
            or len(set(requested)) != len(requested)
        ):
            raise SystemExit(
                f"Ascend e2e needs at least two distinct NPU IDs, got {raw!r}"
            )
        candidates = [int(x) for x in requested]
        for idx in candidates:
            if idx >= count:
                raise SystemExit(f"NPU {idx} is not visible ({count} visible)")
        chosen = [idx for idx in candidates if not _is_busy(idx)][:2]
        if len(chosen) < 2:
            raise SystemExit("Ascend e2e needs two free NPUs")
    else:
        chosen = []
        for idx in range(count):
            if not _is_busy(idx):
                chosen.append(idx)
                if len(chosen) == 2:
                    break
        if len(chosen) < 2:
            raise SystemExit("Ascend e2e needs two free NPUs")

    print(f"{chosen[0]},{chosen[1]}")


if __name__ == "__main__":
    main()

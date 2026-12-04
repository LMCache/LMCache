# SPDX-License-Identifier: Apache-2.0
"""RawBlock must keep writing the version-1 checkpoint key bytes."""

# Standard
from pathlib import Path
import json

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from tests.v1.distributed.l2_adapters.raw_block.test_raw_block_l2_adapter import (
    _make_config,
    _run_store,
    requires_raw_block_ext,
)
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    legacy_raw_block_key,
    make_memory_obj,
    make_raw_block_file,
)


@requires_raw_block_ext
def test_rust_checkpoint_preserves_legacy_key_bytes(tmp_path: Path) -> None:
    # Third Party
    from lmcache_rust_raw_block_io import RawBlockDevice

    path = make_raw_block_file(tmp_path)
    adapter = create_l2_adapter_from_registry(_make_config(str(path)))
    keys = [
        ObjectKey(b"\x00\x81", "org/model", 42),
        ObjectKey(b"\x00\x81", "org/model", 42, 1),
        ObjectKey(b"\x00\x81", "org/model", 42, 1, "tenant"),
        ObjectKey(b"\x00\x81", "org/model", 42, 1, tags={"layout": "f8"}),
        ObjectKey(
            b"\x00\x81",
            "路径/a+%!-SEP-~",
            -(1 << 80),
            1 << 72,
            "租户",
            tags={"é": "😀", "ascii": '\x00\x1f\n\t\r\b\f"\\\u2028'},
        ),
    ]
    try:
        assert _run_store(adapter, keys, [make_memory_obj(b"payload")] * len(keys))
    finally:
        adapter.close()

    device = RawBlockDevice(str(path), writable=False, use_odirect=False)
    try:
        checkpoint = device.read_checkpoint(1024 * 1024, b"LMCIDX01", 1)
        assert checkpoint is not None
        _, payload = checkpoint
        assert set(json.loads(payload)["entries"]) == {
            legacy_raw_block_key(key) for key in keys
        }
    finally:
        device.close()

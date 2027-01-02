# SPDX-License-Identifier: Apache-2.0
"""Child process for the FS crash harness.

Run as a script so an injected crash can call ``os._exit`` mid-syscall: the
parent then inspects the directory exactly as a crashed process would leave it.
"""

# Standard
from typing import cast
import argparse
import os
import sys
import time

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

PAYLOAD = b"x" * 4096


class _Buf:
    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=i.to_bytes(32, "little"), model_name="m", kv_rank=0)


def _long_key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def _install(crash_op: str, crash_at: int, mode: str) -> None:
    """Crash on the Nth logical filesystem call of one kind.

    Store now runs its path/exists/open/replace calls on the adapter's executor
    thread through ``os``; delete still goes through the ``aiofiles`` coroutine
    wrappers. Patch the family the mode actually uses so one call still counts
    as one operation, not as the ``os`` call a wrapper happens to make.
    """

    counter = 0

    def wrap(name: str, fn):  # type: ignore[no-untyped-def]
        def inner(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal counter
            counter += 1
            if name == crash_op and counter == crash_at:
                os._exit(42)
            return fn(*args, **kwargs)

        return inner

    if mode == "store":
        os.path.exists = wrap("exists", os.path.exists)
        os.open = wrap("open", os.open)
        os.replace = wrap("replace", os.replace)
        return

    # Third Party
    import aiofiles
    import aiofiles.os

    aiofiles.os.path.exists = wrap("exists", aiofiles.os.path.exists)
    aiofiles.open = wrap("open", aiofiles.open)
    aiofiles.os.replace = wrap("replace", aiofiles.os.replace)
    aiofiles.os.stat = wrap("stat", aiofiles.os.stat)
    aiofiles.os.unlink = wrap("unlink", aiofiles.os.unlink)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--keys", type=int, default=4)
    ap.add_argument("--mode", choices=("store", "delete"), default="store")
    ap.add_argument("--crash-op", default="")
    ap.add_argument("--crash-at", type=int, default=0)
    ap.add_argument("--long", action="store_true")
    args = ap.parse_args()

    adp = FSL2Adapter(FSL2AdapterConfig(base_path=args.dir))
    key_builder = _long_key if args.long else _key
    keys = [key_builder(i) for i in range(args.keys)]
    if args.mode == "delete":
        # Populate without injection, then crash the delete.
        task = adp.submit_store_task(
            keys, cast("list[MemoryObj]", [_Buf(PAYLOAD) for _ in keys])
        )
        while task not in adp.pop_completed_store_tasks():
            time.sleep(0.002)
        _install(args.crash_op, args.crash_at, args.mode)
        adp.delete(keys)
    else:
        _install(args.crash_op, args.crash_at, args.mode)
        task = adp.submit_store_task(
            keys, cast("list[MemoryObj]", [_Buf(PAYLOAD) for _ in keys])
        )
        deadline = time.monotonic() + 5
        while task not in adp.pop_completed_store_tasks():
            if time.monotonic() > deadline:
                break
            time.sleep(0.002)
    time.sleep(0.1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for MP unfull-chunk persistence and the normal L1 lock path."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import argparse
import ast
import json
import os
import subprocess
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.kv_layer_groups import KernelGroupInfo, ObjectGroupInfo
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess import native_completion
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    add_mp_server_args,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.unfull_tail_store import _TailKey, _UnfullTailStore
from tests.import_utils import lmcache_path, lmcache_subprocess_env

_CHUNK = 256
_LAYOUT = MemoryLayoutDesc([torch.Size((2, 1, _CHUNK, 4))], [torch.float16])


def _config(*args: str) -> MPServerConfig:
    """Parse the real server flags."""
    parser = add_mp_server_args(argparse.ArgumentParser())
    return parse_args_to_mp_server_config(parser.parse_args(args))


def _key(end: int, request: str) -> IPCCacheServerKey:
    """A lookup for a prompt with a 32-token hit grid."""
    return IPCCacheServerKey(
        model_name="model",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(range(end)),
        start=0,
        end=end,
        request_id=request,
        request_configs={"lmcache.hint.unfull_chunk_grid": 32},
    )


@contextmanager
def _server(
    config: MPServerConfig,
) -> Iterator[tuple[ModuleBuildContext, LookupModule]]:
    """Start a fresh real storage manager, layout registry and lookup module."""
    storage = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(size_in_bytes=2**20, use_lazy=False)
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        unfull_chunk_l1_size_in_bytes=2**20,
    )
    ctx = MPCacheServerContext(storage, chunk_size=128)
    try:
        ctx.layout_desc_registry.register(
            "model", 1, _LAYOUT, _CHUNK, ctx.hash_algorithm_name
        )
        build = ModuleBuildContext(ctx, config, CoordinatorConfig())
        lookup = LookupModule.create(build)
        assert isinstance(lookup, LookupModule)
        try:
            yield build, lookup
        finally:
            lookup.close()
    finally:
        ctx.close()


def _store(
    build: ModuleBuildContext,
    monkeypatch: pytest.MonkeyPatch,
    temporary: bool,
    *,
    fail_copy: bool = False,
    end: int = 96,
) -> None:
    """Run a STORE with CPU tensors and deferred stream completion.

    Leave stale bytes in the padded blocks. Only the final three blocks of
    this right-aligned object are part of the prompt.
    """
    queued: list[tuple[str, bytes]] = []
    copies: list[torch.Tensor] = []

    def drain() -> list[tuple[str, bytes]]:
        for tensor in copies:
            tensor[..., -96:, :].fill_(42)
        return queued

    def copy(
        context: object,
        ids: object,
        skips: list[int],
        leads: list[int],
        obj: MemoryObj,
        group: int,
        buffer: torch.Tensor,
        direction: object,
    ) -> int:
        tensor = obj.get_tensor(0)
        assert tensor is not None
        tensor.fill_(-7)
        copies.append(tensor)
        if fail_copy:
            raise RuntimeError("injected transfer failure")
        return obj.get_size()

    monkeypatch.setattr(
        native_completion,
        "_device_ops",
        SimpleNamespace(
            record_completion_on_stream=lambda ptr, kind, data: queued.append(
                (kind, data)
            ),
            drain_recorded_completions=drain,
        ),
    )
    monkeypatch.setattr(
        native_completion.DeviceHostFuncDispatcher, "start", lambda self: None
    )
    monkeypatch.setattr(transfer, "fd_channel_path", lambda port: "")
    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    monkeypatch.setattr(
        transfer, "downsample_and_stage_block_ids", lambda ctx, ids: ids
    )
    monkeypatch.setattr(transfer, "transfer_unfull_chunk", copy)
    cache = MagicMock()
    cache.lmcache_tokens_per_chunk = _CHUNK
    cache.calculate_num_blocks.side_effect = lambda tokens, group: -(-tokens // 32)
    cache.get_kernel_group_shape_dtype.return_value = (_LAYOUT.shapes[0], torch.float16)
    cache.hold_imported_event.return_value = 1
    cache.kv_layer_groups_manager = SimpleNamespace(
        num_object_groups=1,
        num_kernel_groups=1,
        object_groups=[ObjectGroupInfo(kernel_group_indices=[0])],
        kernel_groups=[
            KernelGroupInfo([0], MagicMock(bs=32), torch.float16, tokens_per_block=32)
        ],
        get_subchunk_sw_size_tokens=lambda group: _CHUNK,
    )
    ctx = build.engine_context
    entry = transfer.ContextEntry(
        cache_context=cache,
        model_name="model",
        world_size=1,
        event_backend=MagicMock(),
        token_hasher=ctx.layout_desc_registry.get_token_hasher("model", 1),
    )
    module = transfer.LMCacheDrivenTransferModule.create(build)
    assert isinstance(module, transfer.LMCacheDrivenTransferModule)
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda instance: entry)
    key = replace(
        _key(end, "store"),
        start=end - end % _CHUNK,
        worker_id=0,
        request_configs={"lmcache.temporary_unfull_chunk": temporary},
    )
    try:
        _, success, mask = module.store_with_chunk_mask(key, 1, [[1, 2, 3]], b"event")
        assert (success, mask) == (not fail_copy, [not fail_copy])
        assert len(copies) == 1
    finally:
        # Drains the real MessagePack completion queue after the simulated copy.
        module.close()


def _lookup(
    lookup: LookupModule, request: str, expected: int, *, cold: bool = False
) -> None:
    """Check the public token result, locked contents and owner-routed release."""
    key = _key(143, request)
    lookup.lookup(key, tp_size=1)
    assert lookup.wait_prefetch_status(request, timeout=5) == expected
    if expected:
        ctx = lookup.context
        owners = ctx.get_read_owners(request)
        assert owners and len(owners) == 1
        _, objects = ctx.storage_manager.unsafe_read(list(owners), l1_owners=owners)
        (obj,) = objects
        tensor = obj.get_tensor(0)
        assert tensor is not None
        assert (tensor[..., -expected:, :] == 42).all()
        if cold:
            assert not tensor[..., :-expected, :].any()
        lookup.free_lookup_locks(replace(key, end=expected), tp_size=1)


@pytest.mark.parametrize("enabled", [False, True], ids=["default-off", "persist"])
def test_mp_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """The same grid hit survives a server restart only with the opt-in."""
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "tails"
    config = (
        _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(directory))
        if enabled
        else _config()
    )
    with _server(config) as (build, lookup):
        _store(build, monkeypatch, False)
        _lookup(lookup, "warm", 96)
    with _server(config) as (_, lookup):
        _lookup(lookup, "restart", 96 if enabled else 0, cold=True)
    if not enabled:
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("warm", [False, True])
def test_mp_temporary_consumed_on_first_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm: bool
) -> None:
    """A warm L1 hit must not leave a second read behind on disk."""
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    with _server(config) as (build, lookup):
        _store(build, monkeypatch, True)
        if warm:
            _lookup(lookup, "warm", 96)
    with _server(config) as (_, lookup):
        if not warm:
            _lookup(lookup, "cold", 96, cold=True)
        _lookup(lookup, "consumed", 0)


def test_exact_tail_after_full_prefix_excludes_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An 83-token tail occupies three blocks after an engine-held full prefix."""
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    end = _CHUNK + 83
    with _server(config) as (build, _):
        _store(build, monkeypatch, False, end=end)
    with _server(config) as (_, lookup):
        key = replace(_key(end, "exact"), start=_CHUNK, request_configs=None)
        lookup.lookup(key, 1)
        assert lookup.wait_prefetch_status("exact", 5) == end
        owners = lookup.context.get_read_owners("exact")
        assert owners and len(owners) == 1
        _, objects = lookup.context.storage_manager.unsafe_read(
            list(owners), l1_owners=owners
        )
        (obj,) = objects
        tensor = obj.get_tensor(0)
        assert tensor is not None
        assert not tensor[..., :160, :].any()
        assert (tensor[..., 160:243, :] == 42).all()
        assert not tensor[..., 243:, :].any()
        lookup.free_lookup_locks(key, 1)


def test_failed_copy_is_never_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    with _server(config) as (build, lookup):
        _store(build, monkeypatch, False, fail_copy=True)
        _lookup(lookup, "aborted", 0)
    assert not list(tmp_path.iterdir())


def test_eviction_reload_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold fetch refills L1, while an explicit server clear removes both tiers."""
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    with _server(config) as (build, lookup):
        _store(build, monkeypatch, False)
        build.engine_context.storage_manager.clear()
        _lookup(lookup, "reloaded", 96, cold=True)
        management = ManagementModule.create(build)
        assert isinstance(management, ManagementModule)
        try:
            management.clear()
            _lookup(lookup, "cleared", 0)
        finally:
            management.close()


def _spec(tensors: tuple[torch.Tensor, ...], length: int = 96) -> _TailKey:
    """Build a trusted layout independently of the file's contents."""
    layout = MemoryLayoutDesc([t.shape for t in tensors], [t.dtype for t in tensors])
    return _TailKey(ObjectKey(b"same-hash", "model", 0), length, _CHUNK, layout)


@pytest.mark.parametrize("length", [32, 96, 224])
def test_restart_keeps_exact_bytes_and_length(tmp_path: Path, length: int) -> None:
    tensors = (
        torch.arange(4 * length, dtype=torch.float32).reshape(4, length).T,
        torch.randn(2, 3, dtype=torch.bfloat16),
    )
    key = _spec(tensors, length)
    _UnfullTailStore(tmp_path, 65536).save(key, tensors)
    loaded = _UnfullTailStore(tmp_path, 65536).load(key)
    assert loaded is not None and loaded.valid_tokens == length
    for source, actual in zip(tensors, loaded.tensors, strict=True):
        assert actual.is_contiguous()
        assert torch.equal(
            source.contiguous().view(torch.uint8), actual.view(torch.uint8)
        )
        assert (actual.shape, actual.dtype) == (source.shape, source.dtype)


@pytest.mark.parametrize("length", [-1, 0, 256, 257, True])
def test_reject_non_tail_lengths(length: int) -> None:
    with pytest.raises(ValueError, match="valid_tokens"):
        _spec((torch.zeros(1),), length)


def test_layout_and_identity_are_part_of_the_key(tmp_path: Path) -> None:
    store = _UnfullTailStore(tmp_path, 65536)
    tensors = (torch.ones(16),)
    spec = _spec(tensors)
    store.save(spec, tensors)
    for other in (
        replace(spec, valid_tokens=32),
        replace(spec, chunk_size=512),
        replace(spec, key=ObjectKey(b"same-hash", "model", 0, cache_salt="other")),
        replace(spec, key=ObjectKey(b"same-hash", "model", 1)),
        replace(spec, key=ObjectKey(b"same-hash", "model", 0, 1)),
        _spec((torch.ones(4, 4),)),
        _spec((torch.ones(16, dtype=torch.int32),)),
    ):
        assert store.load(other) is None
    with pytest.raises(ValueError):
        store.save(spec, (torch.ones(4, 4),))
    assert store.load(spec) is not None


@pytest.mark.parametrize(
    "damage",
    [
        "checksum",
        "truncated",
        "extra",
        "json",
        "oversized",
        "version",
        "shape",
        "dtype",
        "valid_tokens",
        "chunk_size",
        "temporary_unfull_chunk",
    ],
)
def test_malformed_entry_is_a_miss(tmp_path: Path, damage: str) -> None:
    store = _UnfullTailStore(tmp_path, 65536)
    tensors = (torch.arange(4),)
    key = _spec(tensors)
    store.save(key, tensors)
    (path,) = tmp_path.iterdir()
    header, payload = path.read_bytes().split(b"\n", 1)
    if damage == "checksum":
        payload = bytes([payload[0] ^ 1]) + payload[1:]
    elif damage == "truncated":
        payload = payload[:-1]
    elif damage == "extra":
        payload += b"!"
    elif damage == "json":
        header = b"{"
    elif damage == "oversized":
        header = b" " * 65536 + header
    else:
        metadata = json.loads(header)
        metadata[damage] = {
            "version": 2,
            "shape": [[2, 2]],
            "dtype": ["torch.float64"],
            "valid_tokens": 0,
            "chunk_size": 96,
            "temporary_unfull_chunk": True,
        }[damage]
        header = json.dumps(metadata, separators=(",", ":")).encode()
    path.write_bytes(header + b"\n" + payload)
    assert store.load(key) is None


def test_atomic_failure_preserves_previous_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _UnfullTailStore(tmp_path, 65536)
    tensors = (torch.ones(8),)
    key = _spec(tensors)
    store.save(key, tensors)

    def fail_replace(src: object, dst: object) -> None:
        raise OSError("injected rename failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected rename failure"):
        store.save(key, (torch.zeros(8),))
    assert len(list(tmp_path.iterdir())) == 1
    previous = store.load(key)
    assert previous is not None and torch.equal(previous.tensors[0], tensors[0])


def test_restart_cleans_staging_files_and_rejects_links(tmp_path: Path) -> None:
    """Crash leftovers can be discarded without following links out of the cache."""
    directory = tmp_path / "cache"
    store = _UnfullTailStore(directory, 65536)
    tensors = (torch.ones(8),)
    key = _spec(tensors)
    store.save(key, tensors)
    (path,) = directory.iterdir()
    outside = path.rename(tmp_path / "other")
    path.symlink_to(outside)
    leftover = directory / ".lmcache-tail-interrupted.tmp"
    leftover.write_bytes(b"incomplete")
    fresh = _UnfullTailStore(directory, 65536)
    assert not leftover.exists()
    assert fresh.load(key) is None
    fresh.clear()
    assert outside.is_file()


def test_read_once_and_idle_expiry(tmp_path: Path) -> None:
    store = _UnfullTailStore(tmp_path, 65536, ttl_seconds=30)
    tensors = (torch.ones(8),)
    key = _spec(tensors)
    store.save(key, tensors, temporary_unfull_chunk=True)
    assert store.load(key) is not None
    assert store.load(key) is None
    store.save(key, tensors)
    (path,) = tmp_path.iterdir()
    os.utime(path, (1, 1))
    assert store.load(key) is None
    assert not path.exists()


def test_lru_counts_headers_and_survives_restart(tmp_path: Path) -> None:
    tensors = (torch.ones(512),)
    first, second, third = [_spec(tensors, n) for n in (32, 64, 96)]
    store = _UnfullTailStore(tmp_path, 65536)
    store.save(first, tensors)
    (path,) = tmp_path.iterdir()
    capacity = path.stat().st_size * 2
    store.save(second, tensors)
    (other,) = set(tmp_path.iterdir()) - {path}
    os.utime(other, (2, 2))
    os.utime(path, (1, 1))
    assert store.load(first) is not None
    store = _UnfullTailStore(tmp_path, capacity)
    store.save(third, tensors)
    assert store.load(second) is None
    assert store.load(first) is not None
    assert store.load(third) is not None
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= capacity


def test_oversize_entry_does_not_evict_a_fitting_tail(tmp_path: Path) -> None:
    small = (torch.ones(32),)
    large = (torch.ones(512),)
    store = _UnfullTailStore(tmp_path, 1024)
    store.save(_spec(small), small)
    store.save(_spec(large), large)
    assert store.load(_spec(large)) is None
    assert store.load(_spec(small)) is not None


def test_no_unsafe_serialization_imports() -> None:
    """Cover every source file in the persistence change, including this test."""
    root = lmcache_path("v1", "multiprocess")
    paths = [
        root / name
        for name in (
            "config.py",
            "engine_module.py",
            "modules/lmcache_driven_transfer.py",
            "modules/lookup.py",
            "modules/management.py",
            "unfull_tail_store.py",
        )
    ]
    for path in [*paths, Path(__file__)]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [node.module or ""]
            else:
                continue
            assert not any(
                name.split(".")[0] in {"pickle", "_pickle"} for name in imports
            ), path


def test_disabled_config_still_imports_without_torch() -> None:
    """The CLI-only wheel can parse MP options without a tensor backend."""
    script = """
import sys
sys.modules["torch"] = None
from lmcache.v1.multiprocess.config import MPServerConfig
assert not MPServerConfig().persist_unfull_chunks
"""
    subprocess.run(
        [sys.executable, "-c", script], check=True, env=lmcache_subprocess_env()
    )


def test_directory_alone_does_not_enable_persistence(tmp_path: Path) -> None:
    """Even a configured directory is never opened without the opt-in flag."""
    directory = tmp_path / "unused"
    config = _config("--unfull-chunk-dir", str(directory))
    with _server(config) as (build, _):
        assert build.unfull_tail_store is None
    assert not directory.exists()


def test_invalid_opt_in_does_not_start_a_partial_server(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--unfull-chunk-dir"):
        _config("--persist-unfull-chunks")
    with pytest.raises(ValueError, match="LMCache-driven"):
        _config(
            "--persist-unfull-chunks",
            "--unfull-chunk-dir",
            str(tmp_path),
            "--supported-transfer-mode",
            "engine_driven",
        )
    cfg = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    empty = MagicMock(stores_unfull_chunks=False)
    with pytest.raises(ValueError, match="--unfull-chunk-l1-size-gb"):
        LookupModule.create(ModuleBuildContext(empty, cfg, CoordinatorConfig()))
    for capacity, ttl in [(0, 1.0), (1, -1.0), (1, float("nan"))]:
        with pytest.raises(ValueError):
            _UnfullTailStore(tmp_path, capacity, ttl)


def test_disk_failure_still_admits_the_l1_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    with _server(config) as (build, lookup):
        assert build.unfull_tail_store is not None
        monkeypatch.setattr(
            build.unfull_tail_store, "save", MagicMock(side_effect=OSError("disk full"))
        )
        _store(build, monkeypatch, False)
        _lookup(lookup, "warm-after-error", 96)
    with _server(config) as (_, lookup):
        _lookup(lookup, "restart-after-error", 0)


def test_grouped_hit_consumes_temporary_files_only_when_complete(
    tmp_path: Path,
) -> None:
    """One missing group must not consume another group's read-once copy."""
    config = _config("--persist-unfull-chunks", "--unfull-chunk-dir", str(tmp_path))
    with _server(config) as (build, lookup):
        ctx = lookup.context
        registry = ctx.layout_desc_registry
        registry.unregister("model", 1)
        registry.register(
            "model",
            1,
            _LAYOUT,
            _CHUNK,
            ctx.hash_algorithm_name,
            attn_desc=AttnWindowDesc([-1, 1]),
        )
        keys = ctx.resolve_unfull_chunk_obj_keys(
            replace(_key(96, "writer"), worker_id=0),
            [0, 1],
            registry.get_token_hasher("model", 1),
        )
        store = build.unfull_tail_store
        assert store is not None
        for index, key in enumerate(keys):
            tensor = torch.full(_LAYOUT.shapes[0], index + 1, dtype=torch.float16)
            store.save(
                _TailKey(key, 96, _CHUNK, _LAYOUT),
                (tensor,),
                temporary_unfull_chunk=True,
            )
            if index == 0:
                _lookup(lookup, "incomplete", 0)
                ctx.storage_manager.clear()
        lookup.lookup(_key(143, "both"), 1)
        assert lookup.wait_prefetch_status("both", 5) == 96
        owners = ctx.get_read_owners("both")
        assert owners and set(owners) == set(keys)
        _, objects = ctx.storage_manager.unsafe_read(keys, l1_owners=owners)
        assert len(objects) == 2
        for index, obj in enumerate(objects):
            region = obj.get_tensor(0)
            assert region is not None and (region == index + 1).all()
        lookup.free_lookup_locks(_key(96, "both"), 1)
        _lookup(lookup, "used", 0)


def test_temporary_load_is_atomic_across_store_instances(tmp_path: Path) -> None:
    stores = [_UnfullTailStore(tmp_path, 65536) for _ in range(4)]
    tensors = (torch.arange(32),)
    key = _spec(tensors)
    stores[0].save(key, tensors, temporary_unfull_chunk=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hits = list(pool.map(lambda store: store.load(key), stores))
    assert sum(hit is not None for hit in hits) == 1

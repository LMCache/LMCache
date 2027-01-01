# SPDX-License-Identifier: Apache-2.0
"""Tests for ``lmcache.v1.platform.devices.cpu.shm``.

Validates that the POSIX-SHM-backed wrapper can round-trip a CPU
tensor in-process: the constructed wrapper's ``to_tensor()`` view
sees writes made through the original tensor.
"""

# Standard
import os

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.platform.devices.cpu.shm import (
    CpuShmTensorWrapper,
    migrate_to_shm_and_wrap,
    shm_create_readwrite,
)
from lmcache.v1.platform.posix_shm import shm_unlink


def test_shm_create_unlink_roundtrip():
    """``shm_create_readwrite`` succeeds and ``shm_unlink`` cleans up."""
    name = "/lmcache_test_%d" % os.getpid()
    addr = shm_create_readwrite(name, 4096)
    try:
        assert addr not in (0, None)
    finally:
        shm_unlink(name)


def test_migrate_to_shm_and_wrap_zero_copy_view():
    """After migrate, writes via the original tensor are visible via wrapper."""
    src = torch.zeros((2, 4, 4), dtype=torch.float32)
    wrapper = migrate_to_shm_and_wrap(src)
    try:
        assert isinstance(wrapper, CpuShmTensorWrapper)
        assert wrapper.shape == (2, 4, 4)
        assert wrapper.dtype == torch.float32
        # Mutate via the migrated source tensor; its storage is now the
        # SHM segment, so the wrapper's reconstructed view must see it.
        src.add_(7.0)
        view = wrapper.to_tensor()
        assert torch.equal(view, src)
    finally:
        shm_unlink(wrapper.shm_name)


def test_migrate_normalizes_layout_in_place_on_caller_tensor():
    """Layout normalization must not detach migration from the caller's tensor.

    ``attempt_permute_to_contiguous_view`` returns a *new view* object; the
    migration must still re-point the caller's tensor (its storage, and its
    shape/stride to the stride-truthful layout) and key the unlink finalizer
    on it. Regression for the premature-unlink bug where the finalizer was
    attached to the temporary view and the segment vanished on return.
    """
    # Torch-contiguous, but the size-1 dims hide the true inner extent:
    # the stride-truthful layout is (8, 32, 1, 1).
    src = torch.zeros(8 * 32, dtype=torch.float32).as_strided(
        (8, 1, 1, 32), (32, 1, 1, 1)
    )
    wrapper = migrate_to_shm_and_wrap(src)
    try:
        assert tuple(src.shape) == (8, 32, 1, 1)
        assert wrapper.shape == (8, 32, 1, 1)
        # Writes via the caller's tensor land in the SHM segment.
        src.add_(3.0)
        view = wrapper.to_tensor()
        assert torch.equal(view, src)
    finally:
        shm_unlink(wrapper.shm_name)


def test_migrate_handles_empty_tensor():
    """Empty tensors must not call ``mmap`` (length 0 is EINVAL).

    Regression for the case where ``nbytes == 0``: the wrapper carries
    an empty ``shm_name`` and ``to_tensor`` rebuilds the empty view in
    process without touching POSIX shared memory.
    """
    src = torch.empty((0, 4), dtype=torch.float32)
    wrapper = migrate_to_shm_and_wrap(src)
    assert isinstance(wrapper, CpuShmTensorWrapper)
    assert wrapper.shm_name == ""
    assert wrapper.nbytes == 0
    view = wrapper.to_tensor()
    assert view.shape == (0, 4)
    assert view.dtype == torch.float32


def test_migrate_is_idempotent_on_same_tensor():
    """Re-wrapping the same tensor reuses the existing SHM segment."""
    src = torch.zeros((3, 5), dtype=torch.float32)
    w1 = migrate_to_shm_and_wrap(src)
    try:
        w2 = migrate_to_shm_and_wrap(src)
        assert w1.shm_name == w2.shm_name
    finally:
        shm_unlink(w1.shm_name)


def test_rejects_non_cpu_tensor():
    """Construction rejects tensors that are not on CPU."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available; cannot synthesize a non-cpu tensor")
    src = torch.zeros((2, 2), device="mps")
    with pytest.raises(ValueError, match="CPU tensor"):
        CpuShmTensorWrapper(src, "/lmcache_test_should_not_exist")


def test_migrate_finalizer_unlinks_on_gc():
    """Once the migrated tensor is GC-ed, its SHM segment is unlinked."""
    # Standard
    import gc

    # First Party
    from lmcache.v1.platform.devices.cpu.shm import shm_map_readwrite

    src = torch.zeros((2, 2), dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    name = w.shm_name
    nbytes = w.nbytes
    # Drop both references; the weakref.finalize hook should unlink.
    del src, w
    gc.collect()
    with pytest.raises(OSError):
        shm_map_readwrite(name, nbytes)


def test_shm_create_cleans_up_on_existing_name():
    """If ``shm_open(O_EXCL)`` fails the helper must not leave the fd open.

    We exercise the failure path by creating a segment, then asking
    ``shm_create_readwrite`` to recreate the same name -- it must
    raise without leaking the file descriptor it briefly held.
    """
    name = "/lmcache_test_excl_%d" % os.getpid()
    addr = shm_create_readwrite(name, 4096)
    try:
        with pytest.raises(OSError):
            shm_create_readwrite(name, 4096)
    finally:
        shm_unlink(name)
    # And after unlink, the name is reusable again.
    addr2 = shm_create_readwrite(name, 4096)
    assert addr2 not in (0, None)
    shm_unlink(name)
    _ = addr  # silence unused-variable hint


def test_to_tensor_view_carries_munmap_finalizer():
    """``to_tensor`` returns a tensor whose storage releases its mmap on GC."""
    # Standard
    import gc
    import weakref

    # First Party
    from lmcache.v1.platform import posix_shm

    src = torch.zeros((2, 2), dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        before = set(posix_shm._ADDR_TO_MMAP)
        view = w.to_tensor()
        added = set(posix_shm._ADDR_TO_MMAP) - before
        assert len(added) == 1
        mapped_addr = next(iter(added))
        ref = weakref.ref(view)
        storage_ref = weakref.ref(view.untyped_storage())
        del view
        gc.collect()
        assert ref() is None
        assert storage_ref() is None
        assert mapped_addr not in posix_shm._ADDR_TO_MMAP
    finally:
        del src
        gc.collect()
        shm_unlink(w.shm_name)


def test_to_tensor_view_survives_reshape_after_original_is_gced():
    """A reshape view must keep working after the original tensor is GC-ed.

    Regression for the CI ``cpu_e2e_validation (server-side copy)`` segfault
    where ``normalize_kv_and_discover_format`` reshapes the unwrapped 4D
    tensor into the canonical 5D ``[NB, NH, BS, 2, HS]`` and the original
    4D tensor goes out of scope. The reshape view shares the same storage
    but used to be left without a lifetime hook, so the next read after GC
    landed on an already-``munmap``-ed page and crashed the LMCache server.
    """
    # Standard
    import gc

    # First Party
    from lmcache.v1.platform import posix_shm

    NB, NH, BS, HS = 8, 4, 16, 8
    src = torch.zeros((NB, NH, BS, 2 * HS), dtype=torch.bfloat16)
    w = migrate_to_shm_and_wrap(src)
    try:
        before = set(posix_shm._ADDR_TO_MMAP)
        unwrapped = [w.to_tensor()]
        added = set(posix_shm._ADDR_TO_MMAP) - before
        assert len(added) == 1
        mapped_addr = next(iter(added))
        normalized = [
            layer.reshape(*layer.shape[:3], 2, layer.shape[3] // 2)
            for layer in unwrapped
        ]
        # Drop every reference to the 4D unwrapped tensor; only the 5D
        # reshape view keeps the storage alive now.
        del unwrapped
        gc.collect()
        assert mapped_addr in posix_shm._ADDR_TO_MMAP

        # These ops would segfault before the fix because the SHM mapping
        # had been munmap-ed when the 4D tensor's finalizer ran.
        idx = torch.tensor([0, 3, 5], dtype=torch.long)
        gathered = normalized[0].index_select(0, idx)
        assert tuple(gathered.shape) == (3, NH, BS, 2, HS)
        # The SHM segment is freshly mmap'd zeros; just make sure the
        # bytes are addressable end-to-end so the kernel does not fault.
        assert gathered.float().abs().sum().item() == 0.0

        del normalized, gathered
        gc.collect()
        assert mapped_addr not in posix_shm._ADDR_TO_MMAP
    finally:
        del src
        gc.collect()
        shm_unlink(w.shm_name)


def test_to_tensor_replays_stride_and_storage_offset():
    """``to_tensor`` rebuilds the view via stride+offset (not reshape)."""
    src = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).contiguous()
    w = migrate_to_shm_and_wrap(src)
    try:
        view = w.to_tensor()
        assert tuple(view.stride()) == w.stride
        assert int(view.storage_offset()) == w.storage_offset
        assert torch.equal(view, src)
    finally:
        del src, view
        shm_unlink(w.shm_name)


def test_wrap_kv_caches_unlinks_partial_batch_on_failure(monkeypatch):
    """If wrapping the N-th tensor raises, earlier SHM names are unlinked.

    Drives :func:`wrap_kv_caches` with two CPU tensors and forces the
    second factory call to raise; the first iteration's SHM segment
    must be ``shm_unlink``-ed so the named segment does not outlive
    the failed batch.
    """
    # First Party
    from lmcache.v1.platform import kv_wrap
    from lmcache.v1.platform.devices.cpu.shm import shm_map_readwrite

    real_wrap = kv_wrap.wrap_one_kv_cache
    state = {"n": 0, "first_name": None}

    def flaky_wrap(tensor):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("simulated migration failure")
        w = real_wrap(tensor)
        state["first_name"] = w.shm_name
        return w

    monkeypatch.setattr(kv_wrap, "wrap_one_kv_cache", flaky_wrap)

    t1 = torch.zeros((2, 2), dtype=torch.float32)
    t2 = torch.zeros((2, 2), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="simulated migration failure"):
        kv_wrap.wrap_kv_caches({"a": t1, "b": t2})

    # The first iteration's SHM segment must no longer be openable.
    nbytes = t1.numel() * t1.element_size()
    with pytest.raises(OSError):
        shm_map_readwrite(state["first_name"], nbytes)


def test_migrate_shares_one_segment_across_views_of_one_storage():
    """Views of one backing buffer share a single SHM segment.

    Engines may register every KV layer as a strided view into one
    shared allocation (nonzero ``storage_offset``): migration must key
    on the backing storage so every view lands in one segment, keeps
    its own offset, and stays aliased to the same bytes. Regression
    for the storage_offset assert crash in ``cpu_e2e_validation
    (server_copy)``.
    """
    layers, layer_numel = 4, 1024
    base = torch.zeros(layers * layer_numel, dtype=torch.bfloat16)
    views = [
        base[i * layer_numel : (i + 1) * layer_numel].view(4, 16, 16)
        for i in range(layers)
    ]

    wrappers = [migrate_to_shm_and_wrap(v) for v in views]
    try:
        # One segment for all views, each keeping its own offset.
        names = {w.shm_name for w in wrappers}
        assert len(names) == 1
        segment_nbytes = layers * layer_numel * base.element_size()
        for i, w in enumerate(wrappers):
            assert w.storage_offset == i * layer_numel
            assert w.nbytes == segment_nbytes

        # All migrated views share the SHM-backed storage.
        storages = {id(v.untyped_storage()) for v in views}
        assert len(storages) == 1

        # Aliasing survives the round-trip in both directions.
        views[2].fill_(3.0)
        rebuilt = wrappers[2].to_tensor()
        assert torch.equal(rebuilt, views[2])
        rebuilt.add_(1.0)
        assert views[2].float().max().item() == 4.0
        # Sibling views are untouched (offsets do not overlap).
        assert views[1].float().abs().sum().item() == 0.0
    finally:
        shm_unlink(wrappers[0].shm_name)


def test_migrate_preserves_nonzero_storage_offset_roundtrip():
    """A lone offset view wraps, ships its offset, and round-trips data."""
    base = torch.arange(300, dtype=torch.float32)
    view = base[100:200]
    w = migrate_to_shm_and_wrap(view)
    try:
        assert w.storage_offset == 100
        assert w.nbytes == 300 * 4  # whole backing storage
        rebuilt = w.to_tensor()
        assert torch.equal(rebuilt, torch.arange(100, 200, dtype=torch.float32))
    finally:
        shm_unlink(w.shm_name)


def test_migrate_is_idempotent_across_sibling_views():
    """Wrapping sibling views (or re-wrapping one) reuses the segment."""
    base = torch.zeros(2 * 64, dtype=torch.float32)
    v1, v2 = base[:64], base[64:]
    w1 = migrate_to_shm_and_wrap(v1)
    try:
        w2 = migrate_to_shm_and_wrap(v2)
        w1_again = migrate_to_shm_and_wrap(v1)
        assert w1.shm_name == w2.shm_name == w1_again.shm_name
    finally:
        shm_unlink(w1.shm_name)


def test_migrate_segment_unlinks_only_after_last_view_dies():
    """The shared segment must outlive every view, not just the first."""
    # Standard
    import gc

    # First Party
    from lmcache.v1.platform.devices.cpu.shm import shm_map_readwrite, shm_munmap

    base = torch.zeros(2 * 64, dtype=torch.float32)
    v1, v2 = base[:64], base[64:]
    w1 = migrate_to_shm_and_wrap(v1)
    w2 = migrate_to_shm_and_wrap(v2)
    name, nbytes = w1.shm_name, w1.nbytes

    del base, v1, w1, w2
    gc.collect()
    # v2 still holds the SHM-backed storage: the segment must survive.
    addr = shm_map_readwrite(name, nbytes)
    shm_munmap(addr, nbytes)

    del v2
    gc.collect()
    with pytest.raises(OSError):
        shm_map_readwrite(name, nbytes)


def test_wrapper_rejects_view_larger_than_segment():
    """A view whose end lies past the declared segment must be refused."""
    base = torch.zeros(200, dtype=torch.float32)
    view = base[100:200]
    with pytest.raises(ValueError, match="segment"):
        CpuShmTensorWrapper(view, "/lmcache_test_never_created", segment_nbytes=100 * 4)


def test_migrate_ignores_stale_entry_from_id_reuse():
    """A cached entry whose weakref is dead must not be reused.

    Simulates CPython recycling an object id by injecting a stale
    ``(dead_ref, old_name)`` tuple keyed by the live tensor's id,
    then calling :func:`migrate_to_shm_and_wrap`. The factory must
    treat the dead entry as a miss and allocate a fresh SHM segment
    -- if it blindly reused the cached name, ``shm_create_readwrite``
    would crash with ``EEXIST`` (and even worse, the fresh tensor
    would be silently bound to the wrong SHM name).
    """
    # Standard
    import gc
    import weakref as _wr

    # First Party
    from lmcache.v1.platform.devices.cpu.shm import inject_stale_cache_entry_for_test

    # Build a tensor we will let die so we have a guaranteed-dead ref.
    ghost = torch.zeros((1,), dtype=torch.float32)
    dead_ref = _wr.ref(ghost)
    del ghost
    gc.collect()
    assert dead_ref() is None

    live = torch.zeros((2, 2), dtype=torch.float32)
    stale_name = "/lmcache_test_stale_%d" % os.getpid()
    inject_stale_cache_entry_for_test(live, dead_ref, stale_name)

    w = migrate_to_shm_and_wrap(live)
    try:
        assert w.shm_name != stale_name
    finally:
        shm_unlink(w.shm_name)


def test_cpu_shm_wire_preserves_shared_storage() -> None:
    """The new descriptor still reconstructs the actual shared tensor view."""
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    wrapper = CpuShmTensorWrapper.wrap(tensor)
    restored = DeviceIPCWrapper.Deserialize(DeviceIPCWrapper.Serialize(wrapper))
    view = restored.to_tensor()
    torch.testing.assert_close(view, tensor)
    view[0, 0] = 42
    assert tensor[0, 0].item() == 42


def test_cpu_cache_context_teardown_unmaps_shm_segments() -> None:
    """Dropping a closed ``CPUCacheContext`` unmaps every server SHM mapping."""
    # Standard
    import gc
    import weakref

    # First Party
    from lmcache.v1.platform import posix_shm
    from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext

    base = torch.zeros(2 * 4 * 2 * 16 * 8, dtype=torch.bfloat16)
    layer0 = base[: 4 * 2 * 16 * 8].view(4, 2, 16, 8)
    layer1 = base[4 * 2 * 16 * 8 :].view(4, 2, 16, 8)
    w0 = migrate_to_shm_and_wrap(layer0)
    w1 = migrate_to_shm_and_wrap(layer1)
    shm_name = w0.shm_name
    try:
        before = set(posix_shm._ADDR_TO_MMAP)
        rw0 = CpuShmTensorWrapper.from_wire(w0.to_wire())
        rw1 = CpuShmTensorWrapper.from_wire(w1.to_wire())
        ctx = CPUCacheContext([rw0, rw1], lmcache_tokens_per_chunk=16)
        ctx_ref = weakref.ref(ctx)
        storage_refs = [weakref.ref(t.untyped_storage()) for t in ctx.kv_caches_]
        server_addrs = set(posix_shm._ADDR_TO_MMAP) - before
        assert len(server_addrs) == 2

        proc_maps = "/proc/self/maps"
        maps_before_close = None
        if os.path.exists(proc_maps):
            with open(proc_maps) as f:
                maps_before_close = sum(1 for line in f if shm_name in line)
            assert maps_before_close >= 3

        ctx.close()
        del ctx, rw0, rw1
        gc.collect()

        assert ctx_ref() is None
        assert all(ref() is None for ref in storage_refs)
        assert not (server_addrs & set(posix_shm._ADDR_TO_MMAP))
        if maps_before_close is not None:
            with open(proc_maps) as f:
                maps_after_close = sum(1 for line in f if shm_name in line)
            assert maps_after_close == maps_before_close - 2
    finally:
        del base, layer0, layer1, w0, w1
        gc.collect()
        shm_unlink(shm_name)


def test_to_tensor_unmaps_on_view_construction_error() -> None:
    """A malformed descriptor that fails during view build must not leak mmap."""
    # First Party
    from lmcache.v1.platform import posix_shm

    src = torch.zeros((4,), dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        bad = CpuShmTensorWrapper.from_wire(w.to_wire())
        # Force ``torch.as_strided`` to fail after ``shm_map_readwrite`` succeeds.
        bad.shape = (1000,)
        bad.stride = (1,)
        before = set(posix_shm._ADDR_TO_MMAP)
        with pytest.raises(RuntimeError):
            bad.to_tensor()
        assert set(posix_shm._ADDR_TO_MMAP) == before
    finally:
        del src
        shm_unlink(w.shm_name)


def test_unlink_shm_segment_removes_name_keeps_mapping_and_evicts_registry() -> None:
    """Unlinking drops ``/dev/shm`` name and registry entry while tensor stays live."""
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        shm_map_readwrite,
        unlink_shm_segment,
    )

    src = torch.arange(16, dtype=torch.float32)
    w1 = migrate_to_shm_and_wrap(src)
    old_name = w1.shm_name
    try:
        unlink_shm_segment(old_name)
        with pytest.raises(OSError):
            shm_map_readwrite(old_name, w1.nbytes)

        # Existing mapping remains readable and writable in this process.
        src.add_(1.0)
        assert torch.equal(src, torch.arange(1, 17, dtype=torch.float32))

        # Re-wrapping must allocate a fresh segment instead of reusing old_name.
        w2 = migrate_to_shm_and_wrap(src)
        try:
            assert w2.shm_name != old_name
        finally:
            shm_unlink(w2.shm_name)
    finally:
        shm_unlink(old_name)


def test_unlink_shm_segments_for_tensors_handles_mixed_and_nested() -> None:
    """Helper unlinks migrated CPU tensors in flat or nested sequences safely."""
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        shm_map_readwrite,
        unlink_shm_segments_for_tensors,
    )

    t_direct = torch.zeros((4,), dtype=torch.float32)
    t_nested_a = torch.zeros((4,), dtype=torch.float32)
    t_nested_b = torch.zeros((4,), dtype=torch.float32)
    t_plain = torch.zeros((4,), dtype=torch.float32)
    w_direct = migrate_to_shm_and_wrap(t_direct)
    w_nested_a = migrate_to_shm_and_wrap(t_nested_a)
    w_nested_b = migrate_to_shm_and_wrap(t_nested_b)
    try:
        unlink_shm_segments_for_tensors(
            [
                t_direct,
                (t_nested_a, [t_nested_b, "ignored", b"bytes", object()]),
                t_plain,
                None,
            ]
        )
        for w in (w_direct, w_nested_a, w_nested_b):
            with pytest.raises(OSError):
                shm_map_readwrite(w.shm_name, w.nbytes)
    finally:
        for w in (w_direct, w_nested_a, w_nested_b):
            shm_unlink(w.shm_name)

# SPDX-License-Identifier: Apache-2.0
"""Tests for ``lmcache.v1.platform.devices.cpu.shm``.

Validates that the POSIX-SHM-backed wrapper can round-trip a CPU
tensor in-process: the constructed wrapper's ``to_tensor()`` view
sees writes made through the original tensor.
"""

# Standard
import os
import shutil
import subprocess
import sys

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
from tests.import_utils import lmcache_subprocess_env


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

    src = torch.zeros((2, 2), dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        view = w.to_tensor()
        ref = weakref.ref(view)
        del view
        gc.collect()
        assert ref() is None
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

    NB, NH, BS, HS = 8, 4, 16, 8
    src = torch.zeros((NB, NH, BS, 2 * HS), dtype=torch.bfloat16)
    w = migrate_to_shm_and_wrap(src)
    try:
        unwrapped = [w.to_tensor()]
        normalized = [
            layer.reshape(*layer.shape[:3], 2, layer.shape[3] // 2)
            for layer in unwrapped
        ]
        # Drop every reference to the 4D unwrapped tensor; only the 5D
        # reshape view keeps the storage alive now.
        del unwrapped
        gc.collect()

        # These ops would segfault before the fix because the SHM mapping
        # had been munmap-ed when the 4D tensor's finalizer ran.
        idx = torch.tensor([0, 3, 5], dtype=torch.long)
        gathered = normalized[0].index_select(0, idx)
        assert tuple(gathered.shape) == (3, NH, BS, 2, HS)
        # The SHM segment is freshly mmap'd zeros; just make sure the
        # bytes are addressable end-to-end so the kernel does not fault.
        assert gathered.float().abs().sum().item() == 0.0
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


def _mapped_shm_segments() -> int:
    """Count this process's mappings of ``lmcache_kv_*`` SHM segments."""
    with open("/proc/self/maps") as maps:
        return sum(1 for line in maps if "/lmcache_kv_" in line)


shm_maps_only = pytest.mark.skipif(
    not os.path.exists("/proc/self/maps"),
    reason="mapping counts are read from /proc/self/maps",
)


@shm_maps_only
def test_to_tensor_unmaps_segment_once_all_views_are_dropped():
    """The server-side mapping must go away once every view of it is gone.

    Regression for LMCache#7859: ``to_tensor`` pinned the base ``flat``
    tensor in ``_CPU_SHM_KEEP_ALIVE``. ``flat`` shares storage with the
    returned tensor, so the storage finalizer that calls ``munmap`` could
    never run and the LMCache server kept every unregistered engine's KV
    cache mapped.
    """
    # Standard
    import gc

    src = torch.arange(4096, dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        baseline = _mapped_shm_segments()
        out = w.to_tensor()
        assert _mapped_shm_segments() == baseline + 1
        view = out[100:].reshape(2, -1)
        del out
        gc.collect()
        # The view still owns the storage, so the mapping must stay.
        assert _mapped_shm_segments() == baseline + 1
        expected = torch.arange(100, 4096, dtype=torch.float32)
        assert torch.equal(view.reshape(-1), expected)
        del view
        gc.collect()
        assert _mapped_shm_segments() == baseline
    finally:
        del src
        gc.collect()
        shm_unlink(w.shm_name)


def test_to_tensor_view_survives_serialization_roundtrip():
    """Serializing a ``to_tensor`` view keeps working and does not unmap early."""
    # Standard
    import gc
    import io

    src = torch.arange(1024, dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        out = w.to_tensor()
        view = out[10:]
        del out
        gc.collect()
        buf = io.BytesIO()
        torch.save(view, buf)
        buf.seek(0)
        restored = torch.load(buf)
        expected = torch.arange(10, 1024, dtype=torch.float32)
        assert torch.equal(restored, expected)
        assert torch.equal(view, expected)
    finally:
        del src
        gc.collect()
        shm_unlink(w.shm_name)


def _shm_file_exists(shm_name: str) -> bool:
    return os.path.exists("/dev/shm/" + shm_name.lstrip("/"))


_UNSHARE_PID_NS = [
    "unshare",
    "--user",
    "--map-root-user",
    "--pid",
    "--fork",
    "--mount-proc",
]


def _pid_namespace_inode() -> int | None:
    """Return this process's PID-namespace inode, or ``None`` if unavailable."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _peer_pid_namespace_supported() -> bool:
    """Whether this host can spawn a peer PID namespace that shares ``/dev/shm``."""
    if sys.platform != "linux" or shutil.which("unshare") is None:
        return False
    if _pid_namespace_inode() is None or not os.path.isdir("/dev/shm"):
        return False
    try:
        proc = subprocess.run(
            [*_UNSHARE_PID_NS, "true"],
            capture_output=True,
            timeout=10,
        )
    except OSError:
        return False
    return proc.returncode == 0


def _unused_pid() -> int:
    """Return a PID that is not alive in this namespace."""
    pid_max_path = "/proc/sys/kernel/pid_max"
    try:
        with open(pid_max_path) as pid_max_file:
            candidate = int(pid_max_file.read().strip())
    except OSError:
        candidate = 999999
    for pid in range(candidate, 1, -1):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except OSError:
            continue
    raise RuntimeError("no unused PID found for the SHM orphan sweep test")


def _create_segment_in_child_that_is_killed() -> str:
    """Create a CPU KV SHM segment in a child killed by SIGKILL.

    SIGKILL skips the child's exit cleanup, like a vLLM worker stopped with
    ``--shutdown-timeout 0``, so the segment name is left behind. The child
    uses :func:`migrate_to_shm_and_wrap` so the leftover name matches the
    production format.
    """
    code = (
        "import os, signal, torch\n"
        "from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap\n"
        "src = torch.zeros(1024, dtype=torch.float32)\n"
        "wrapper = migrate_to_shm_and_wrap(src)\n"
        "print(wrapper.shm_name, flush=True)\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=lmcache_subprocess_env(),
    )
    assert proc.returncode == -9, proc.stderr
    return proc.stdout.strip()


shm_files_only = pytest.mark.skipif(
    not os.path.isdir("/dev/shm"), reason="POSIX SHM names are listed in /dev/shm"
)


@shm_files_only
def test_sweep_unlinks_segment_left_by_killed_creator():
    """A segment whose creating process was killed must be unlinked.

    Regression for LMCache#7859: with ``--shutdown-timeout 0`` the vLLM
    worker is killed before it can unlink its ``/dev/shm/lmcache_kv_*``
    segment.
    """
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        sweep_orphaned_cpu_shm_segments,
    )

    name = _create_segment_in_child_that_is_killed()
    try:
        assert _shm_file_exists(name)
        # Either this explicit sweep or the background sweeper unlinks it.
        sweep_orphaned_cpu_shm_segments()
        assert not _shm_file_exists(name)
    finally:
        shm_unlink(name)


@shm_files_only
def test_sweep_keeps_segment_of_live_creator():
    """Segments of a live creator (e.g. an engine that sleeps) are kept."""
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        sweep_orphaned_cpu_shm_segments,
    )

    src = torch.zeros(1024, dtype=torch.float32)
    w = migrate_to_shm_and_wrap(src)
    try:
        assert w.shm_name not in sweep_orphaned_cpu_shm_segments()
        assert _shm_file_exists(w.shm_name)
    finally:
        del src
        shm_unlink(w.shm_name)


@shm_files_only
def test_sweep_keeps_dead_pid_segment_mapped_by_another_process():
    """A dead-looking creator PID is not enough if another process maps it.

    Covers PID reuse: if a live process other than the sweeper still maps
    the segment, its name must stay so the engine can register it again.
    """
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        sweep_orphaned_cpu_shm_segments,
    )

    # The creator stays alive until the mapper has attached, so the
    # background sweeper cannot unlink the segment in between.
    creator = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, torch\n"
                "from lmcache.v1.platform.devices.cpu.shm import "
                "migrate_to_shm_and_wrap\n"
                "src = torch.zeros(1024, dtype=torch.float32)\n"
                "wrapper = migrate_to_shm_and_wrap(src)\n"
                "print(wrapper.shm_name, flush=True)\n"
                "sys.stdin.read()\n"
            ),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=lmcache_subprocess_env(),
    )
    mapper = None
    name = ""
    try:
        assert creator.stdout is not None
        name = creator.stdout.readline().strip()
        assert name.startswith("/lmcache_kv_")
        mapper = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "from lmcache.v1.platform.posix_shm import shm_map_readwrite\n"
                    "shm_map_readwrite(%r, 4096)\n"
                    "print('mapped', flush=True)\n"
                    "sys.stdin.read()\n"
                )
                % name,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=lmcache_subprocess_env(),
        )
        assert mapper.stdout is not None
        assert mapper.stdout.readline().strip() == "mapped"
        # Kill the creator without cleanup, like ``--shutdown-timeout 0``.
        creator.kill()
        creator.wait(timeout=60)
        assert name not in sweep_orphaned_cpu_shm_segments()
        assert _shm_file_exists(name)
        mapper.stdin.close()
        mapper.wait(timeout=60)
        # Once no process maps it any more, the segment is unlinked, either
        # by this explicit sweep or by the background sweeper.
        sweep_orphaned_cpu_shm_segments()
        assert not _shm_file_exists(name)
    finally:
        for proc in (creator, mapper):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=60)
        if name:
            shm_unlink(name)


@shm_files_only
def test_migrate_segment_name_includes_pid_namespace_when_available():
    """Production names carry the creator PID-namespace inode when it can be read.

    Format on Linux: ``/lmcache_kv_<pid_ns_inode>_<pid>_<counter>``. When
    ``/proc/self/ns/pid`` cannot be read, the fallback is
    ``/lmcache_kv_<pid>_<counter>``. The filename must fit in POSIX
    ``NAME_MAX`` (255).
    """
    src = torch.zeros(16, dtype=torch.float32)
    wrapper = migrate_to_shm_and_wrap(src)
    try:
        name = wrapper.shm_name
        assert name.startswith("/lmcache_kv_")
        assert len(name.lstrip("/")) <= 255
        ns_inode = _pid_namespace_inode()
        if ns_inode is None:
            assert name.startswith("/lmcache_kv_%d_" % os.getpid())
            assert name.count("_") == 3
        else:
            prefix = "/lmcache_kv_%d_%d_" % (ns_inode, os.getpid())
            assert name.startswith(prefix)
            counter = name[len(prefix) :]
            assert counter.isdigit()
    finally:
        del src
        shm_unlink(wrapper.shm_name)


@shm_files_only
def test_sweep_skips_segment_tagged_with_foreign_pid_namespace():
    """A foreign PID-namespace tag is enough to keep a segment.

    The encoded PID is unused in this namespace and no local process maps
    the segment, matching a sweeper that cannot see the creator's container.
    """
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        sweep_orphaned_cpu_shm_segments,
    )

    ns_inode = _pid_namespace_inode()
    if ns_inode is None:
        pytest.skip("PID namespace inode is required to tag a foreign segment")
    name = "/lmcache_kv_%d_%d_0" % (ns_inode + 1, _unused_pid())
    addr = shm_create_readwrite(name, 4096)
    try:
        assert addr not in (0, None)
        assert name not in sweep_orphaned_cpu_shm_segments()
        assert _shm_file_exists(name)
    finally:
        shm_unlink(name)


@shm_files_only
def test_sweep_skips_untagged_legacy_segment_when_pid_namespace_is_known():
    """Untagged names are not unlinked once this process knows its PID namespace.

    A legacy ``/lmcache_kv_<pid>_<n>`` name does not record which namespace
    created it, so a dead-looking PID is not proof that the creator is gone.
    """
    # First Party
    from lmcache.v1.platform.devices.cpu.shm import (
        sweep_orphaned_cpu_shm_segments,
    )

    if _pid_namespace_inode() is None:
        pytest.skip("legacy-name skip applies only when the PID namespace is known")
    name = "/lmcache_kv_%d_0" % _unused_pid()
    addr = shm_create_readwrite(name, 4096)
    try:
        assert addr not in (0, None)
        assert name not in sweep_orphaned_cpu_shm_segments()
        assert _shm_file_exists(name)
    finally:
        shm_unlink(name)


peer_pid_ns_only = pytest.mark.skipif(
    not _peer_pid_namespace_supported(),
    reason="peer PID namespaces sharing /dev/shm are required",
)


@shm_files_only
@peer_pid_ns_only
def test_sweep_in_peer_pid_namespace_keeps_live_engine_segment():
    """A sweeper in another PID namespace must not unlink a live engine's segment.

    Regression for the Docker MP layout in ``docs/source/mp/deployment.rst``:
    LMCache and vLLM share ``/dev/shm`` with ``--ipc host`` but not a PID
    namespace. The peer sweeper cannot see the creator PID or its ``/proc``
    mappings, which is the case independently reproduced on PR #7864.
    """
    creator_code = (
        "import os, sys, torch\n"
        "from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap\n"
        # Fresh PID namespaces number processes from 1; raise the creator PID
        # so a peer sweeper cannot treat a coincidental local PID as alive.
        "while os.getpid() < 20:\n"
        "    child = os.fork()\n"
        "    if child > 0:\n"
        "        os.waitpid(child, 0)\n"
        "        raise SystemExit(0)\n"
        "src = torch.arange(16, dtype=torch.float32)\n"
        "wrapper = migrate_to_shm_and_wrap(src)\n"
        "print(wrapper.shm_name, flush=True)\n"
        "print(os.stat('/proc/self/ns/pid').st_ino, flush=True)\n"
        "sys.stdin.read()\n"
        "view = wrapper.to_tensor()\n"
        "print(int(view.sum().item()), flush=True)\n"
    )
    sweeper_code = (
        "import os, sys\n"
        "from lmcache.v1.platform.devices.cpu.shm import "
        "sweep_orphaned_cpu_shm_segments\n"
        "name = sys.argv[1]\n"
        "unlinked = sweep_orphaned_cpu_shm_segments()\n"
        "exists = os.path.exists('/dev/shm/' + name.lstrip('/'))\n"
        "print('kept' if exists and name not in unlinked else 'unlinked', flush=True)\n"
        "print(os.stat('/proc/self/ns/pid').st_ino, flush=True)\n"
    )
    creator = subprocess.Popen(
        [*_UNSHARE_PID_NS, sys.executable, "-c", creator_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=lmcache_subprocess_env(),
    )
    name = ""
    try:
        assert creator.stdout is not None
        name = creator.stdout.readline().strip()
        creator_ns = creator.stdout.readline().strip()
        creator_err = ""
        if not name.startswith("/lmcache_kv_") and creator.stderr is not None:
            creator_err = creator.stderr.read()
        assert name.startswith("/lmcache_kv_"), creator_err
        assert creator_ns.isdigit()
        assert int(creator_ns) != _pid_namespace_inode()
        sweeper = subprocess.run(
            [*_UNSHARE_PID_NS, sys.executable, "-c", sweeper_code, name],
            capture_output=True,
            text=True,
            timeout=60,
            env=lmcache_subprocess_env(),
        )
        assert sweeper.returncode == 0, sweeper.stderr
        sweeper_lines = sweeper.stdout.strip().splitlines()
        assert sweeper_lines[0] == "kept"
        assert sweeper_lines[1] != creator_ns
        assert _shm_file_exists(name)
        # The creator can still reopen the same name after the peer sweep.
        assert creator.stdin is not None
        creator.stdin.close()
        creator.wait(timeout=60)
        # Teardown in a user+PID namespace can SIGSEGV after native load;
        # the reopen result is what this regression checks.
        assert creator.stdout.readline().strip() == str(sum(range(16)))
    finally:
        if creator.poll() is None:
            creator.kill()
            creator.wait(timeout=60)
        if name:
            shm_unlink(name)

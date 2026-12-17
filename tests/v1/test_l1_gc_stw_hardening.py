# SPDX-License-Identifier: Apache-2.0
"""Tests for L1 Gen-2 GC STW hardening (slots, gc.freeze/tuning, tracebacks)."""

# Standard
from collections.abc import Iterator
from dataclasses import fields, replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any
import copy
import gc
import importlib
import os
import pickle  # noqa: TID251
import subprocess
import sys
import types
import weakref

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.common.frozen_dict import FrozenDict, freeze_dict
from lmcache.v1.common.identity import ObjectKeyIdentity
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_observability.gc_monitor import (
    DEFAULT_GC_THRESHOLDS_3GEN,
    DEFAULT_GC_THRESHOLDS_INCREMENTAL,
    SavedGCState,
    configure_server_gc,
    restore_server_gc,
)
from lmcache.v1.multiprocess.affinity_pool import (
    AffinityThreadPool,
    _HeldKey,
    _Resume,
    _Task,
)
from lmcache.v1.multiprocess.deferred import Deferred
from lmcache.v1.transport.futures import MessagingFuture, clear_exception_traceback


class _AttrTokenEnum:
    """Fallback namespace returning distinct int tokens for native enum attributes."""

    def __init__(self) -> None:
        self._values: dict[str, int] = {}

    def __getattr__(self, name: str) -> int:
        return self._values.setdefault(name, len(self._values) + 1)


@pytest.fixture(scope="module")
def l1_memory_modules() -> Iterator[tuple[types.ModuleType, types.ModuleType, Any]]:
    """Import memory_management and l1_manager.base, shimming native/optional
    deps only in source-only environments without compiled extensions."""
    injected_modules: list[str] = []
    preexisting = set(sys.modules)
    added_device_ops = False

    # First Party
    import lmcache

    if find_spec("lmcache.lmcache_native") is None and (
        "lmcache.lmcache_native" not in sys.modules
    ):
        native = types.ModuleType("lmcache.lmcache_native")

        class _FallbackTTLLock:
            __slots__ = ("_ttl", "_count")

            def __init__(self, ttl: int = 300) -> None:
                self._ttl = ttl
                self._count = 0

            def lock(self) -> None:
                self._count += 1

            def unlock(self) -> None:
                self._count = max(0, self._count - 1)

            def is_locked(self) -> bool:
                return self._count > 0

        native_any: Any = native
        native_any.TTLLock = _FallbackTTLLock
        native_any.EngineKVFormat = _AttrTokenEnum()
        native_any.Bitmap = type("Bitmap", (), {})
        native_any.PageBufferShapeDesc = type("PageBufferShapeDesc", (), {})
        native_any.KernelGroupSpec = type("KernelGroupSpec", (), {})
        native_any.cache_flush_supported = lambda: False
        sys.modules["lmcache.lmcache_native"] = native
        injected_modules.append("lmcache.lmcache_native")

    if find_spec("sortedcontainers") is None and "sortedcontainers" not in sys.modules:
        sc = types.ModuleType("sortedcontainers")
        sc_any: Any = sc
        sc_any.SortedList = list
        sys.modules["sortedcontainers"] = sc
        injected_modules.append("sortedcontainers")

    if find_spec("cryptography") is None and "cryptography" not in sys.modules:
        crypto_pkgs = (
            "cryptography",
            "cryptography.hazmat",
            "cryptography.hazmat.primitives",
            "cryptography.hazmat.primitives.ciphers",
            "cryptography.hazmat.primitives.ciphers.aead",
            "cryptography.hazmat.primitives.hashes",
            "cryptography.hazmat.primitives.kdf",
            "cryptography.hazmat.primitives.kdf.hkdf",
        )
        for pkg_name in crypto_pkgs:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = []
            sys.modules[pkg_name] = mod
            injected_modules.append(pkg_name)
        aead_any: Any = sys.modules["cryptography.hazmat.primitives.ciphers.aead"]
        aead_any.AESGCM = type("AESGCM", (), {})
        hashes_any: Any = sys.modules["cryptography.hazmat.primitives.hashes"]
        hashes_any.SHA256 = type("SHA256", (), {})
        hkdf_any: Any = sys.modules["cryptography.hazmat.primitives.kdf.hkdf"]
        hkdf_any.HKDF = type("HKDF", (), {})

    if find_spec("cachetools") is None and "cachetools" not in sys.modules:
        ct = types.ModuleType("cachetools")
        ct_any: Any = ct
        ct_any.TTLCache = dict
        sys.modules["cachetools"] = ct
        injected_modules.append("cachetools")

    if not hasattr(lmcache, "device_ops"):
        lmcache_any: Any = lmcache
        lmcache_any.device_ops = types.SimpleNamespace()
        added_device_ops = True

    try:
        common_mm = importlib.import_module("lmcache.v1.common.memory_management")
        mm = importlib.import_module("lmcache.v1.memory_management")
        l1_base = importlib.import_module("lmcache.v1.distributed.l1_manager.base")
        yield common_mm, mm, l1_base
    finally:
        if injected_modules:
            for name in list(sys.modules):
                if name not in preexisting:
                    sys.modules.pop(name, None)
        if added_device_ops and hasattr(lmcache, "device_ops"):
            delattr(lmcache, "device_ops")


# ---------------------------------------------------------------------------
# 1. __slots__ and GC-tracked container reduction
# ---------------------------------------------------------------------------


def test_object_key_and_identity_have_slots_and_no_dict() -> None:
    identity = ObjectKeyIdentity(
        chunk_hash=b"chunk-0",
        kv_rank=1,
        model_name="llama",
        object_group_id=2,
        cache_salt="tenant",
    )
    key = ObjectKey(identity=identity)

    assert hasattr(ObjectKeyIdentity, "__slots__")
    assert hasattr(ObjectKey, "__slots__")
    assert hasattr(FrozenDict, "__slots__")

    assert not hasattr(identity, "__dict__")
    assert not hasattr(key, "__dict__")
    assert not hasattr(identity.tags, "__dict__")

    # Empty tags reuse the shared immutable singleton (no per-key FrozenDict).
    other_identity = ObjectKeyIdentity(
        chunk_hash=b"chunk-1", kv_rank=1, model_name="llama"
    )
    assert identity.tags is other_identity.tags
    assert freeze_dict({}) is identity.tags

    non_empty = freeze_dict({"tenant": "a"})
    assert not hasattr(non_empty, "__dict__")
    assert non_empty == {"tenant": "a"}

    with pytest.raises((AttributeError, TypeError)):
        key.dynamic_attr = 123  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        identity.dynamic_attr = 123  # type: ignore[attr-defined]


def test_l1_memory_and_state_objects_have_slots_and_low_gc_containers(
    l1_memory_modules: tuple[types.ModuleType, types.ModuleType, Any],
) -> None:
    common_mm, mm, l1_base = l1_memory_modules
    MemoryFormat = common_mm.MemoryFormat
    MemoryObj = common_mm.MemoryObj
    MemoryObjMetadata = common_mm.MemoryObjMetadata
    TensorMemoryObj = mm.TensorMemoryObj
    BytesBufferMemoryObj = mm.BytesBufferMemoryObj
    GDSMemoryObject = mm.GDSMemoryObject
    BorrowedMemoryObj = mm.BorrowedMemoryObj
    FreeBlock = mm.FreeBlock
    L1ObjectState = l1_base.L1ObjectState
    TTLLock = l1_base.TTLLock

    for cls in (
        MemoryObj,
        MemoryObjMetadata,
        TensorMemoryObj,
        BytesBufferMemoryObj,
        GDSMemoryObject,
        BorrowedMemoryObj,
        FreeBlock,
        L1ObjectState,
    ):
        assert hasattr(cls, "__slots__"), f"{cls.__name__} missing __slots__"

    meta = MemoryObjMetadata(
        shape=torch.Size([2, 4, 8]),
        dtype=torch.float16,
        address=0,
        phy_size=256,
        ref_count=1,
        fmt=MemoryFormat.KV_2LTD,
    )
    raw = torch.empty(256, dtype=torch.uint8)
    tensor_obj = TensorMemoryObj(raw, meta, parent_allocator=None)
    bytes_obj = BytesBufferMemoryObj(b"payload")
    gds_obj = GDSMemoryObject(meta)
    borrowed_obj = BorrowedMemoryObj(meta)
    free_block = FreeBlock(start=0, size=4096)
    state = L1ObjectState(
        memory_obj=tensor_obj,
        write_lock=TTLLock(60),
        read_lock=TTLLock(60),
        is_temporary=False,
    )

    for inst in (
        meta,
        tensor_obj,
        bytes_obj,
        gds_obj,
        borrowed_obj,
        free_block,
        state,
    ):
        assert not hasattr(inst, "__dict__"), (
            f"{type(inst).__name__} unexpectedly has __dict__"
        )

    # Verify GC-tracked dict count across one complete resident L1 entry:
    # none of ObjectKey, ObjectKeyIdentity, L1ObjectState, TensorMemoryObj,
    # MemoryObjMetadata, or FrozenDict has a per-instance __dict__.
    key = ObjectKey(b"k001", "model", 0)
    entry_objects = (key, key.identity, state, tensor_obj, meta)
    direct_dicts = [
        ref
        for obj in entry_objects
        for ref in gc.get_referents(obj)
        if type(ref) is dict
    ]
    # Only ObjectKey.extra_attributes is a plain dict on the entire entry.
    assert direct_dicts == [key.extra_attributes]


def test_affinity_pool_internal_records_have_slots() -> None:
    for cls in (_Task, _HeldKey, _Resume):
        assert hasattr(cls, "__slots__")
    task = _Task(future=None, fn=lambda: None, args=(), kwargs={}, key=0)  # type: ignore[arg-type]
    held = _HeldKey(future=None)  # type: ignore[arg-type]
    resume = _Resume(key=0, deferred=MessagingFuture())
    for inst in (task, held, resume):
        assert not hasattr(inst, "__dict__")


# ---------------------------------------------------------------------------
# 2. Functional, equality, hashing, copy/pickle, and codec compatibility
# ---------------------------------------------------------------------------


def test_object_key_preserves_contracts_with_slots() -> None:
    identity = ObjectKeyIdentity(
        chunk_hash=b"chunk",
        kv_rank=7,
        model_name="model",
        object_group_id=3,
        cache_salt="tenant",
        tags={"b": "2", "a": "1"},
    )
    key = ObjectKey(identity=identity, extra_attributes={"req": "r1"})
    flat = ObjectKey(
        b"chunk",
        "model",
        7,
        3,
        "tenant",
        tags={"a": "1", "b": "2"},
        extra_attributes={"req": "r2"},
    )

    # Dataclass field surface must stay unchanged (hash cache is non-field).
    assert [f.name for f in fields(ObjectKey)] == ["identity", "extra_attributes"]
    assert "_hash_value" not in repr(key)

    # Equality and cached hashing.
    assert key == flat
    key_hash = hash(key)
    assert hash(key) == key_hash
    assert hash(flat) == key_hash
    assert key in {flat}

    # Derived keys re-hash against their own identity (flat & typed replace).
    replace_key: Any = replace
    derived = replace_key(key, object_group_id=0)
    derived_typed = replace(key, identity=replace(key.identity, object_group_id=0))
    expected_derived = ObjectKey(
        b"chunk", "model", 7, 0, "tenant", tags={"a": "1", "b": "2"}
    )
    assert derived == derived_typed == expected_derived
    assert derived != key
    assert hash(derived) == hash(derived_typed) == hash(expected_derived)

    # Extra attributes remain mutable per instance and excluded from equality.
    key.extra_attributes["added"] = True
    assert "added" not in flat.extra_attributes
    assert key == flat

    # msgspec JSON & msgpack round-trip (decoders bypass __init__).
    for codec in (msgspec.json, msgspec.msgpack):
        fresh = ObjectKey(identity=identity, extra_attributes={"req": "r1"})
        assert codec.encode(key) != b""
        hashed_for_codec = ObjectKey(identity=identity, extra_attributes={"req": "r1"})
        hash(hashed_for_codec)
        assert codec.encode(hashed_for_codec) == codec.encode(fresh)

        recovered = codec.decode(codec.encode(hashed_for_codec), type=ObjectKey)
        assert not hasattr(recovered, "__dict__")
        assert recovered == hashed_for_codec
        assert hash(recovered) == hash(hashed_for_codec)
        assert recovered in {hashed_for_codec}

    # Pickle & copy round-trip must not serialize the cached hash value.
    state = key.__getstate__()
    assert state == (key.identity, key.extra_attributes)
    unpickled = pickle.loads(pickle.dumps(key))
    assert not hasattr(unpickled, "__dict__")
    assert unpickled == key
    assert hash(unpickled) == key_hash
    assert unpickled.extra_attributes == key.extra_attributes

    shallow = copy.copy(key)
    deep = copy.deepcopy(key)
    assert shallow == key and hash(shallow) == key_hash
    assert deep == key and hash(deep) == key_hash
    assert deep.extra_attributes is not key.extra_attributes


def test_object_key_grpc_proto_codec_roundtrip() -> None:
    p2p_service_pb2 = pytest.importorskip(
        "lmcache.v1.transport.grpc._proto_gen.cache_server.p2p.p2p_service_pb2"
    )
    # First Party
    from lmcache.v1.transport.grpc.proto_codec import compile_request_codec_for_types

    key = ObjectKey(b"chunk", "model", 7, 3, "tenant", tags={"a": "1"})
    key_hash = hash(key)
    encode, decode = compile_request_codec_for_types(
        p2p_service_pb2.P2pUnlockObjectsRequest, (list[ObjectKey],)
    )
    (grpc_decoded,) = decode(encode(([key],), {}))
    assert grpc_decoded == [key]
    assert not hasattr(grpc_decoded[0], "__dict__")
    assert hash(grpc_decoded[0]) == key_hash


def test_memory_objects_and_state_preserve_behavior(
    l1_memory_modules: tuple[types.ModuleType, types.ModuleType, Any],
) -> None:
    common_mm, mm, l1_base = l1_memory_modules
    MemoryFormat = common_mm.MemoryFormat
    MemoryObjMetadata = common_mm.MemoryObjMetadata
    TensorMemoryObj = mm.TensorMemoryObj
    BytesBufferMemoryObj = mm.BytesBufferMemoryObj
    GDSMemoryObject = mm.GDSMemoryObject
    BorrowedMemoryObj = mm.BorrowedMemoryObj
    FreeBlock = mm.FreeBlock
    L1ObjectState = l1_base.L1ObjectState
    TTLLock = l1_base.TTLLock

    meta = MemoryObjMetadata(
        shape=torch.Size([2, 2, 4]),
        dtype=torch.float16,
        address=64,
        phy_size=128,
        ref_count=1,
        fmt=MemoryFormat.KV_2LTD,
    )
    meta_roundtrip = MemoryObjMetadata.from_dict(meta.to_dict())
    assert meta_roundtrip == meta
    assert copy.deepcopy(meta) == meta
    assert meta.get_size() == 32

    raw = torch.zeros(128, dtype=torch.uint8)
    mem_obj = TensorMemoryObj(raw, meta, parent_allocator=None)
    assert mem_obj.is_valid()
    assert mem_obj.get_size() == 32
    assert mem_obj.get_physical_size() == 128
    assert mem_obj.get_l1_manager() is None
    mem_obj.set_l1_manager(7)
    assert mem_obj.get_l1_manager() == 7
    with pytest.raises(ValueError, match="another L1 manager"):
        mem_obj.set_l1_manager(8)
    mem_obj.reset_l1_manager()
    assert mem_obj.get_l1_manager() is None

    mem_obj.ref_count_up()
    assert mem_obj.get_ref_count() == 2
    assert not mem_obj.can_evict
    mem_obj.ref_count_down()
    assert mem_obj.can_evict

    mem_obj.pin()
    assert mem_obj.is_pinned
    assert not mem_obj.can_evict
    mem_obj.unpin()
    assert not mem_obj.is_pinned

    mem_obj.set_used_size(16)
    assert mem_obj.get_size() == 16
    assert mem_obj.tensor is not None
    assert mem_obj.tensor.numel() == 16
    mem_obj.invalidate()
    assert not mem_obj.is_valid()
    assert mem_obj.tensor is None

    b1 = FreeBlock(start=0, size=64)
    b2 = FreeBlock(start=64, size=64)
    assert b1.can_be_coalesced(b2)
    assert copy.copy(b1) == b1

    state = L1ObjectState(
        memory_obj=mem_obj,
        write_lock=TTLLock(30),
        read_lock=TTLLock(30),
        is_temporary=True,
    )
    assert state.staging_charge == 0
    state.staging_charge = 128
    assert copy.copy(state) == state

    buf_obj = BytesBufferMemoryObj(b"hello")
    assert buf_obj.get_size() == 5
    assert buf_obj.byte_array == b"hello"

    gds_obj = GDSMemoryObject(meta)
    assert gds_obj.slab_offset == 64
    assert gds_obj.is_valid()
    gds_obj.invalidate()
    assert not gds_obj.is_valid()

    borrowed = BorrowedMemoryObj(meta)
    assert not borrowed.is_bound
    released: list[bool] = []
    borrowed.bind(
        (lambda: True, lambda: released.append(True)),
        read_many=lambda region_id, targets: None,  # type: ignore[arg-type, return-value]
        address=1024,
        source="peer://a",
    )
    assert borrowed.is_bound and borrowed.is_valid()
    borrowed.release()
    assert released == [True] and not borrowed.is_valid()


# ---------------------------------------------------------------------------
# 3. Server GC freeze & threshold tuning (Python <=3.13 and 3.14+)
# ---------------------------------------------------------------------------


class _FakeGCModule:
    """In-memory stand-in for stdlib ``gc`` to test version-specific calls."""

    def __init__(
        self,
        initial_thresholds: tuple[int, ...],
        *,
        has_freeze: bool = True,
        max_threshold_args: int = 3,
    ) -> None:
        self._thresholds = initial_thresholds
        self._max_threshold_args = max_threshold_args
        self.events: list[tuple[Any, ...]] = []
        if has_freeze:
            self.freeze = self._freeze  # type: ignore[method-assign]
            self.unfreeze = self._unfreeze  # type: ignore[method-assign]

    def get_threshold(self) -> tuple[int, ...]:
        return self._thresholds

    def set_threshold(self, *args: int) -> None:
        if len(args) > self._max_threshold_args:
            raise TypeError(
                f"expected at most {self._max_threshold_args} args, got {len(args)}"
            )
        self.events.append(("set_threshold", args))
        self._thresholds = args

    def collect(self) -> int:
        self.events.append(("collect",))
        return 0

    def _freeze(self) -> None:
        self.events.append(("freeze",))

    def _unfreeze(self) -> None:
        self.events.append(("unfreeze",))


def test_configure_server_gc_3gen_py312_and_restore() -> None:
    fake_gc = _FakeGCModule((700, 10, 10))
    state = configure_server_gc(version_info=(3, 12, 5), gc_module=fake_gc)

    assert state == SavedGCState(thresholds=(700, 10, 10), froze_objects=True)
    assert fake_gc.events == [
        ("collect",),
        ("freeze",),
        ("set_threshold", DEFAULT_GC_THRESHOLDS_3GEN),
    ]
    assert fake_gc.get_threshold() == DEFAULT_GC_THRESHOLDS_3GEN

    restore_server_gc(state, gc_module=fake_gc)
    assert fake_gc.events[-2:] == [
        ("unfreeze",),
        ("set_threshold", (700, 10, 10)),
    ]
    assert fake_gc.get_threshold() == (700, 10, 10)


def test_configure_server_gc_incremental_py314_and_restore() -> None:
    # Enforce 2-arg threshold calls for the Python 3.14 incremental GC path.
    fake_gc = _FakeGCModule((2000, 10), max_threshold_args=2)
    state = configure_server_gc(version_info=(3, 14, 0), gc_module=fake_gc)

    assert state == SavedGCState(thresholds=(2000, 10), froze_objects=True)
    assert fake_gc.events == [
        ("collect",),
        ("freeze",),
        ("set_threshold", DEFAULT_GC_THRESHOLDS_INCREMENTAL),
    ]
    assert fake_gc.get_threshold() == DEFAULT_GC_THRESHOLDS_INCREMENTAL

    restore_server_gc(state, gc_module=fake_gc)
    assert fake_gc.get_threshold() == (2000, 10)


def test_configure_server_gc_no_freeze_and_missing_freeze_api() -> None:
    fake_gc = _FakeGCModule((700, 10, 10))
    state = configure_server_gc(
        freeze=False, version_info=(3, 12, 0), gc_module=fake_gc
    )
    assert state == SavedGCState(thresholds=(700, 10, 10), froze_objects=False)
    assert fake_gc.events == [("set_threshold", DEFAULT_GC_THRESHOLDS_3GEN)]
    restore_server_gc(state, gc_module=fake_gc)
    assert ("unfreeze",) not in fake_gc.events

    no_freeze_gc = _FakeGCModule((700, 10, 10), has_freeze=False)
    state2 = configure_server_gc(version_info=(3, 12, 0), gc_module=no_freeze_gc)
    assert state2.froze_objects is False
    restore_server_gc(state2, gc_module=no_freeze_gc)
    assert no_freeze_gc.get_threshold() == (700, 10, 10)


def test_configure_and_restore_server_gc_real_runtime() -> None:
    # Run real gc.freeze()/gc.unfreeze() in an isolated child interpreter so
    # this test never perturbs GC generations or frozen objects in the shared
    # pytest session.
    script = """
import gc, sys, weakref
from lmcache.v1.mp_observability.gc_monitor import (
    DEFAULT_GC_THRESHOLDS_3GEN,
    DEFAULT_GC_THRESHOLDS_INCREMENTAL,
    configure_server_gc,
    restore_server_gc,
)

original = gc.get_threshold()
state = configure_server_gc()
try:
    if sys.version_info >= (3, 14):
        assert gc.get_threshold()[:2] == DEFAULT_GC_THRESHOLDS_INCREMENTAL
    else:
        assert gc.get_threshold() == DEFAULT_GC_THRESHOLDS_3GEN

    class _Node:
        pass

    a, b = _Node(), _Node()
    a.peer = b
    b.peer = a
    ref = weakref.ref(a)
    del a, b
    gc.collect()
    assert ref() is None
finally:
    restore_server_gc(state)

assert gc.get_threshold() == original
"""
    repo_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
    )
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)


# ---------------------------------------------------------------------------
# 4. Exception traceback clearing & reference-cycle breaking
# ---------------------------------------------------------------------------


def test_clear_exception_traceback_clears_chained_exceptions() -> None:
    caught: BaseException | None = None
    try:
        try:
            raise KeyError("inner")
        except KeyError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as outer:
        caught = outer

    assert caught is not None
    assert caught.__traceback__ is not None
    assert caught.__cause__ is not None
    assert caught.__cause__.__traceback__ is not None

    clear_exception_traceback(caught)

    assert caught.__traceback__ is None
    assert caught.__cause__.__traceback__ is None
    assert str(caught) == "outer"
    assert isinstance(caught.__cause__, KeyError)


def test_clear_exception_traceback_ignores_non_exception_objects() -> None:
    # A mock or non-BaseException object whose attributes synthesize new
    # objects on access must not loop in clear_exception_traceback.
    class _RecursiveAttr:
        @property
        def __cause__(self) -> "_RecursiveAttr":
            return _RecursiveAttr()

        @property
        def __context__(self) -> "_RecursiveAttr":
            return _RecursiveAttr()

    clear_exception_traceback(_RecursiveAttr())  # type: ignore[arg-type]


def test_affinity_pool_error_breaks_frame_cycles_without_cyclic_gc() -> None:
    class _Sentinel:
        pass

    was_enabled = gc.isenabled()
    pool = AffinityThreadPool(max_workers=1, thread_name_prefix="tb-test")
    gc.disable()
    try:
        sentinel_ref: weakref.ReferenceType[_Sentinel] | None = None

        def failing_task() -> None:
            nonlocal sentinel_ref
            local_payload = _Sentinel()
            sentinel_ref = weakref.ref(local_payload)
            try:
                raise KeyError("root cause")
            except KeyError as cause:
                raise ValueError("worker failed") from cause

        future = pool.submit(failing_task, affinity_key=1)
        exc = future.exception(timeout=5)
        assert isinstance(exc, ValueError)
        assert exc.__traceback__ is None
        assert exc.__cause__ is not None
        assert exc.__cause__.__traceback__ is None

        # Run one no-op task so the worker loop has moved past the error item.
        assert pool.submit(lambda: "ok", affinity_key=1).result(timeout=5) == "ok"

        # Local frame variable was freed via refcounting alone (GC disabled).
        assert sentinel_ref is not None
        assert sentinel_ref() is None

        # Dropping the future also reclaims it immediately without cyclic GC.
        future_ref = weakref.ref(future)
        del exc
        del future
        assert future_ref() is None
    finally:
        pool.shutdown(wait=True)
        if was_enabled:
            gc.enable()


def test_affinity_pool_deferred_error_breaks_cycles_without_cyclic_gc() -> None:
    class _Sentinel:
        pass

    was_enabled = gc.isenabled()
    pool = AffinityThreadPool(max_workers=1, thread_name_prefix="tb-deferred")
    gc.disable()
    try:
        deferred: Deferred[int] = Deferred()
        future = pool.submit(lambda d: d, deferred, affinity_key=7)

        sentinel_ref: weakref.ReferenceType[_Sentinel] | None = None

        def fail_deferred(target: Deferred[int]) -> None:
            nonlocal sentinel_ref
            local_payload = _Sentinel()
            sentinel_ref = weakref.ref(local_payload)
            try:
                raise RuntimeError("deferred boom")
            except RuntimeError as err:
                target.set_exception(err)

        fail_deferred(deferred)
        exc = future.exception(timeout=5)
        assert isinstance(exc, RuntimeError)
        assert exc.__traceback__ is None

        assert pool.submit(lambda: "ok", affinity_key=7).result(timeout=5) == "ok"
        assert sentinel_ref is not None
        assert sentinel_ref() is None

        future_ref = weakref.ref(future)
        del exc
        del future
        del deferred
        assert future_ref() is None
    finally:
        pool.shutdown(wait=True)
        if was_enabled:
            gc.enable()


def test_messaging_future_set_exception_breaks_cycle_without_cyclic_gc() -> None:
    class _Sentinel:
        pass

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        sentinel_ref: weakref.ReferenceType[_Sentinel] | None = None
        future_ref: weakref.ReferenceType[MessagingFuture[int]] | None = None

        def fail_inside_closure() -> None:
            nonlocal sentinel_ref, future_ref
            future: MessagingFuture[int] = MessagingFuture()
            local_payload = _Sentinel()
            sentinel_ref = weakref.ref(local_payload)
            future_ref = weakref.ref(future)
            try:
                raise RuntimeError("rpc boom")
            except RuntimeError as err:
                future.set_exception(err)
            assert future.exception_ is not None
            assert future.exception_.__traceback__ is None

        fail_inside_closure()
        # Both the captured local payload and the future itself must be freed
        # immediately by refcounting (no future -> exc -> tb -> frame cycle).
        assert sentinel_ref is not None and sentinel_ref() is None
        assert future_ref is not None and future_ref() is None
    finally:
        if was_enabled:
            gc.enable()

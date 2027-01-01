# SPDX-License-Identifier: Apache-2.0
"""Tests for the AES-GCM encryption serde.

These use a byte-buffer stand-in exposing ``.byte_array`` so they do not need
an BaseL1Manager or GPU; they verify the pure transform + factory wiring through
the public interface.
"""

# Standard
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ctypes
import os
import select
import tempfile
import threading
import tracemalloc

# Third Party
from cryptography.exceptions import InvalidTag
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde import (
    SerdeConfig,
    SerdeProcessor,
    create_serde_processor,
    get_registered_serde_types,
)
from lmcache.v1.distributed.serde.aesgcm import (
    AesGcmDeserializer,
    AesGcmSerializer,
)
from lmcache.v1.distributed.serde.key_provider import HkdfKeyProvider

_MASTER = b"unit-test-master-key-material-32b!!"
# Public wire contract: [1B version][12B IV][ciphertext || 16B GCM tag].
_FRAME_OVERHEAD = 1 + 12 + 16


class _ByteBuf:
    """Minimal MemoryObj stand-in exposing a mutable ``byte_array``.

    Backed by a ctypes ``c_ubyte`` array so ``byte_array`` has the same ``"<B"``
    memoryview format as the real ``MemoryObj``; a plain ``bytearray`` is format
    ``"B"`` and would hide format-specific bugs (e.g. slice-assign failures).
    """

    def __init__(self, data: bytes) -> None:
        self._arr = (ctypes.c_ubyte * len(data)).from_buffer_copy(bytes(data))

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._arr)

    @property
    def buf(self) -> bytes:
        return bytes(self._arr)


class _WindowBuf(_ByteBuf):
    """Expose a contiguous window while retaining guards around its storage."""

    def __init__(self, data: bytes, prefix: bytes, suffix: bytes) -> None:
        super().__init__(prefix + data + suffix)
        self.start = len(prefix)
        self.stop = self.start + len(data)

    @property
    def byte_array(self) -> memoryview:
        return super().byte_array[self.start : self.stop]


class _ReadOnlyWindowBuf(_WindowBuf):
    """Expose a read-only source view, as allowed for read-locked KV bytes."""

    @property
    def byte_array(self) -> memoryview:
        return super().byte_array.toreadonly()


def _key(cache_salt: str = "alice") -> ObjectKey:
    return ObjectKey(
        chunk_hash=b"\x11" * 32, model_name="m", kv_rank=0, cache_salt=cache_salt
    )


def _serde(
    cache_salt_key_len: int = 16,
) -> tuple[AesGcmSerializer, AesGcmDeserializer]:
    provider = HkdfKeyProvider(
        _MASTER, key_len=cache_salt_key_len, info_prefix=b"test-aesgcm"
    )
    return AesGcmSerializer(provider), AesGcmDeserializer(provider)


def _encrypt(serializer: AesGcmSerializer, plaintext: bytes, key: ObjectKey) -> bytes:
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([len(plaintext)])], dtypes=[torch.uint8]
    )
    dst = _ByteBuf(bytearray(serializer.estimate_serialized_size(layout)))
    n = serializer.serialize(_ByteBuf(bytearray(plaintext)), dst, key)  # type: ignore[arg-type]
    return bytes(dst.buf[:n])


# =============================================================================
# estimate_serialized_size
# =============================================================================


def test_estimate_is_plaintext_plus_frame_overhead():
    serializer, _ = _serde()
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 4, 256, 128])], dtypes=[torch.bfloat16]
    )
    plaintext = 2 * 4 * 256 * 128 * 2  # bfloat16 = 2 bytes/elem
    assert serializer.estimate_serialized_size(layout) == plaintext + _FRAME_OVERHEAD


def test_estimate_multi_group():
    serializer, _ = _serde()
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([4, 8]), torch.Size([16])],
        dtypes=[torch.float16, torch.uint8],
    )
    plaintext = 32 * 2 + 16 * 1
    assert serializer.estimate_serialized_size(layout) == plaintext + _FRAME_OVERHEAD


# =============================================================================
# round-trip
# =============================================================================


def test_roundtrip_recovers_plaintext():
    serializer, deserializer = _serde()
    key = _key()
    plaintext = bytes(range(256)) * 8
    frame = _encrypt(serializer, plaintext, key)
    dst = _ByteBuf(bytearray(len(plaintext)))
    deserializer.deserialize(_ByteBuf(bytearray(frame)), dst, key)
    assert bytes(dst.buf) == plaintext


def test_roundtrip_with_over_allocated_load_temp():
    """The load temp may be larger than the stored frame; deserialize must
    derive the ciphertext length from dst, not the padded src buffer."""
    serializer, deserializer = _serde()
    key = _key()
    plaintext = b"\xab" * 512
    frame = _encrypt(serializer, plaintext, key)
    padded = _ByteBuf(bytearray(frame) + bytearray(64))  # trailing garbage
    dst = _ByteBuf(bytearray(len(plaintext)))
    deserializer.deserialize(padded, dst, key)
    assert bytes(dst.buf) == plaintext


def test_distinct_iv_per_chunk():
    """Same plaintext + key encrypts to different ciphertext (random IV)."""
    serializer, _ = _serde()
    key = _key()
    plaintext = b"\x00" * 128
    assert _encrypt(serializer, plaintext, key) != _encrypt(serializer, plaintext, key)


# =============================================================================
# authentication / isolation
# =============================================================================


def test_wrong_tenant_key_fails():
    """A frame encrypted for one salt cannot be decrypted under another —
    per-tenant isolation at the crypto layer."""
    serializer, deserializer = _serde()
    frame = _encrypt(serializer, b"secret" * 20, _key("alice"))
    with pytest.raises(InvalidTag):
        deserializer.deserialize(
            _ByteBuf(bytearray(frame)), _ByteBuf(bytearray(120)), _key("bob")
        )


@pytest.mark.parametrize(
    "field_change",
    [
        {"chunk_hash": b"\x22" * 32},
        {"model_name": "other-model"},
        {"kv_rank": 1},
        {"object_group_id": 1},
        {"tags": {"lora": "a"}},
    ],
)
def test_frame_bound_to_object_key(field_change):
    """A frame loaded under a key other than its own, with the same salt,
    fails authentication instead of loading as that key's KV."""
    serializer, deserializer = _serde()
    plaintext = b"kv-for-chunk-a" * 8
    frame = _encrypt(serializer, plaintext, _key())
    other = ObjectKey(identity=_key().identity, **field_change)
    with pytest.raises(InvalidTag):
        deserializer.deserialize(
            _ByteBuf(bytearray(frame)), _ByteBuf(bytearray(len(plaintext))), other
        )


def test_extra_attributes_not_bound():
    """Request-scoped ``extra_attributes`` are not part of the object identity,
    so they do not affect loading."""
    serializer, deserializer = _serde()
    plaintext = b"kv" * 64
    frame = _encrypt(serializer, plaintext, _key())
    loaded = ObjectKey(identity=_key().identity, extra_attributes={"request": 1})
    dst = _ByteBuf(bytearray(len(plaintext)))
    deserializer.deserialize(_ByteBuf(bytearray(frame)), dst, loaded)
    assert bytes(dst.buf) == plaintext


def test_version_1_frame_rejected():
    """Frames in the previous format (version 1) are rejected."""
    serializer, deserializer = _serde()
    plaintext = b"old" * 40
    frame = bytearray(_encrypt(serializer, plaintext, _key()))
    frame[0] = 1
    with pytest.raises(ValueError):
        deserializer.deserialize(
            _ByteBuf(frame), _ByteBuf(bytearray(len(plaintext))), _key()
        )


def test_tampered_ciphertext_fails():
    serializer, deserializer = _serde()
    key = _key()
    frame = bytearray(_encrypt(serializer, b"payload" * 16, key))
    frame[-1] ^= 0x01  # flip a tag byte
    with pytest.raises(InvalidTag):
        deserializer.deserialize(_ByteBuf(frame), _ByteBuf(bytearray(112)), key)


def test_malformed_frame_rejected():
    _, deserializer = _serde()
    with pytest.raises(ValueError):
        deserializer.deserialize(
            _ByteBuf(bytearray(4)), _ByteBuf(bytearray(64)), _key()
        )


def test_empty_salt_roundtrips():
    """Empty cache_salt (anonymous traffic) is a valid tenant bucket."""
    serializer, deserializer = _serde()
    key = _key(cache_salt="")
    plaintext = b"anon" * 40
    frame = _encrypt(serializer, plaintext, key)
    dst = _ByteBuf(bytearray(len(plaintext)))
    deserializer.deserialize(_ByteBuf(bytearray(frame)), dst, key)
    assert bytes(dst.buf) == plaintext


def test_aes256_roundtrips():
    serializer, deserializer = _serde(cache_salt_key_len=32)
    key = _key()
    plaintext = b"\x42" * 256
    frame = _encrypt(serializer, plaintext, key)
    dst = _ByteBuf(bytearray(len(plaintext)))
    deserializer.deserialize(_ByteBuf(bytearray(frame)), dst, key)
    assert bytes(dst.buf) == plaintext


# =============================================================================
# factory / config
# =============================================================================


def test_registered():
    assert "aesgcm" in get_registered_serde_types()


def test_factory_builds_from_config():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(os.urandom(32))
        path = f.name
    try:
        proc = create_serde_processor(
            SerdeConfig(
                type="aesgcm",
                kwargs={"key_provider": "hkdf", "master_key_path": path},
            )
        )
        assert proc is not None
    finally:
        os.unlink(path)


def test_factory_missing_master_key_path():
    with pytest.raises(ValueError):
        create_serde_processor(SerdeConfig(type="aesgcm", kwargs={}))


def test_factory_bad_aes_bits():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(os.urandom(32))
        path = f.name
    try:
        with pytest.raises(ValueError):
            create_serde_processor(
                SerdeConfig(
                    type="aesgcm",
                    kwargs={"master_key_path": path, "aes_bits": 192},
                )
            )
    finally:
        os.unlink(path)


def test_factory_unsupported_provider():
    with pytest.raises(ValueError):
        create_serde_processor(
            SerdeConfig(type="aesgcm", kwargs={"key_provider": "keyring"})
        )


def test_factory_rejects_old_cryptography(monkeypatch: pytest.MonkeyPatch) -> None:
    """An install without the needed version fails at startup, not on each store."""
    monkeypatch.setattr("lmcache.v1.distributed.serde.aesgcm.AESGCM", object)
    with pytest.raises(RuntimeError, match="cryptography>=50"):
        create_serde_processor(
            SerdeConfig(type="aesgcm", kwargs={"master_key_path": "unused"})
        )


@pytest.mark.parametrize("size", [0, 1, 65537])
@pytest.mark.parametrize("key_len", [16, 32])
def test_roundtrip_with_readonly_buffer_windows(size: int, key_len: int) -> None:
    """Only the exposed window is transformed, including empty and padded frames."""
    serializer, deserializer = _serde(cache_salt_key_len=key_len)
    key = _key()
    plaintext = bytes(i % 251 for i in range(size))
    src = _ReadOnlyWindowBuf(plaintext, b"source-prefix", b"source-suffix")
    frame = _WindowBuf(bytes(size + _FRAME_OVERHEAD), b"frame-prefix", b"frame-suffix")
    source_before = src.buf
    written = serializer.serialize(src, frame, key)  # type: ignore[arg-type]
    assert written == size + _FRAME_OVERHEAD
    assert src.buf == source_before
    assert frame.buf.startswith(b"frame-prefix")
    assert frame.buf.endswith(b"frame-suffix")
    padded = _ReadOnlyWindowBuf(
        bytes(frame.byte_array) + b"padding" * 9, b"load-prefix", b"load-suffix"
    )
    ciphertext_before = padded.buf
    dst = _WindowBuf(b"\xee" * size, b"target-prefix", b"target-suffix")
    deserializer.deserialize(padded, dst, key)  # type: ignore[arg-type]
    assert bytes(dst.byte_array) == plaintext
    assert dst.buf.startswith(b"target-prefix")
    assert dst.buf.endswith(b"target-suffix")
    assert padded.buf == ciphertext_before


@pytest.mark.parametrize("tamper", ["nonce", "ciphertext", "tag", "identity"])
def test_authentication_failure_zeroes_destination(tamper: str) -> None:
    """Unauthenticated plaintext must not stay in the destination buffer."""
    serializer, deserializer = _serde()
    key = _key()
    plaintext = b"cached-kv" * 128
    frame = bytearray(_encrypt(serializer, plaintext, key))
    if tamper == "identity":
        key = ObjectKey(identity=key.identity, model_name="different-model")
    else:
        offset = {"nonce": 1, "ciphertext": 13, "tag": len(frame) - 1}[tamper]
        frame[offset] ^= 1
    dst = _WindowBuf(b"\xee" * len(plaintext), b"prefix", b"suffix")
    with pytest.raises(InvalidTag):
        deserializer.deserialize(_ByteBuf(frame), dst, key)  # type: ignore[arg-type]
    assert dst.buf == b"prefix" + bytes(len(plaintext)) + b"suffix"


def test_authentication_failure_zeroes_what_the_cipher_wrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The serde clears the output itself: cryptography 50 leaves it there."""

    class _LeakyAESGCM:
        def __init__(self, _key: bytes) -> None: ...

        def decrypt_into(
            self, _nonce: object, _data: object, _aad: object, out: memoryview
        ) -> int:
            out[:] = b"\xee" * len(out)
            raise InvalidTag

    serializer, deserializer = _serde()
    frame = _ByteBuf(_encrypt(serializer, bytes(64), _key()))
    monkeypatch.setattr("lmcache.v1.distributed.serde.aesgcm.AESGCM", _LeakyAESGCM)
    dst = _ByteBuf(b"\xff" * 64)
    with pytest.raises(InvalidTag):
        deserializer.deserialize(frame, dst, _key())  # type: ignore[arg-type]
    assert dst.buf == bytes(64)


def test_transforms_do_not_allocate_payload_sized_buffers() -> None:
    """Both directions write straight into the destination, without a copy."""
    serializer, deserializer = _serde()
    key = _key()
    size = 4 << 20
    src = _ByteBuf(os.urandom(size))
    frame = _ByteBuf(bytes(size + _FRAME_OVERHEAD))
    dst = _ByteBuf(bytes(size))
    tracemalloc.start()
    try:
        serializer.serialize(src, frame, key)  # type: ignore[arg-type]
        deserializer.deserialize(frame, dst, key)  # type: ignore[arg-type]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < size // 4
    assert dst.buf == src.buf


# =============================================================================
# Several workers share one load
# =============================================================================


def _processor(tmp_path: Path, max_workers: int) -> SerdeProcessor:
    path = tmp_path / "master"
    path.write_bytes(_MASTER)
    return create_serde_processor(
        SerdeConfig(
            type="aesgcm",
            kwargs={"master_key_path": str(path), "max_workers": max_workers},
        )
    )


def _replace_decrypt(
    monkeypatch: pytest.MonkeyPatch, decrypt: Callable[[object], None]
) -> None:
    monkeypatch.setattr(
        AesGcmDeserializer, "deserialize", lambda _self, src, _dst, _key: decrypt(src)
    )


def _completed(fd: int, timeout: float = 5.0) -> bool:
    return bool(select.select([fd], [], [], timeout)[0])


@pytest.mark.parametrize("max_workers", [1, 3])
@pytest.mark.parametrize("batch", [0, 1, 7])
def test_batch_roundtrip(tmp_path: Path, max_workers: int, batch: int) -> None:
    """Each object is stored and loaded with its own key and size."""
    keys = [_key(cache_salt=f"tenant-{i}") for i in range(batch)]
    plaintexts = [os.urandom(65536 + i) for i in range(batch)]
    srcs = [_ByteBuf(plaintext) for plaintext in plaintexts]
    frames = [_ByteBuf(bytes(len(p) + _FRAME_OVERHEAD)) for p in plaintexts]
    dsts = [_ByteBuf(bytes(len(plaintext))) for plaintext in plaintexts]
    processor = _processor(tmp_path, max_workers)
    try:
        store_id = processor.submit_serialize(srcs, frames, keys)  # type: ignore[arg-type]
        assert _completed(processor.get_serialize_event_fd())
        assert processor.query_serialize_result(store_id) is True
        load_id = processor.submit_deserialize(frames, dsts, keys)  # type: ignore[arg-type]
        assert _completed(processor.get_deserialize_event_fd())
        assert processor.query_deserialize_result(load_id) is True
        assert [dst.buf for dst in dsts] == plaintexts
    finally:
        processor.close()


def test_one_load_runs_on_several_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The objects of one load are decrypted at the same time."""
    both_running = threading.Barrier(2, timeout=5.0)

    def _decrypt(_src: object) -> None:
        both_running.wait()

    _replace_decrypt(monkeypatch, _decrypt)
    processor = _processor(tmp_path, max_workers=2)
    try:
        task_id = processor.submit_deserialize([0, 1], [0, 1], [_key()] * 2)  # type: ignore[list-item]
        assert _completed(processor.get_deserialize_event_fd(), 10.0)
        assert processor.query_deserialize_result(task_id) is True
    finally:
        processor.close()


def test_failed_load_stays_pending_while_a_worker_uses_its_buffers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller frees the buffers once a load completes, so a failure on one
    worker must not complete the load while another still runs."""
    other_running = threading.Event()
    failed = threading.Event()
    release = threading.Event()

    def _decrypt(src: object) -> None:
        if src == 0:
            other_running.wait(5.0)
            failed.set()
            raise InvalidTag
        other_running.set()
        release.wait(5.0)

    _replace_decrypt(monkeypatch, _decrypt)
    processor = _processor(tmp_path, max_workers=2)
    try:
        fd = processor.get_deserialize_event_fd()
        task_id = processor.submit_deserialize([0, 1], [0, 1], [_key()] * 2)  # type: ignore[list-item]
        assert failed.wait(5.0)
        assert not _completed(fd, 0.2)
        assert processor.query_deserialize_result(task_id) is None
        release.set()
        assert _completed(fd)
        assert processor.query_deserialize_result(task_id) is False
    finally:
        release.set()
        processor.close()


def test_late_worker_does_not_complete_a_load_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result is returned once, also when a worker starts after completion."""
    jobs: list[Callable[[], None]] = []
    # Queue the jobs here, to run the second one after the result was read.
    monkeypatch.setattr(
        ThreadPoolExecutor,
        "submit",
        lambda _pool, fn, *args: jobs.append(lambda: fn(*args)),
    )
    _replace_decrypt(monkeypatch, lambda _src: None)
    processor = _processor(tmp_path, max_workers=2)
    try:
        task_id = processor.submit_deserialize([0, 1], [0, 1], [_key()] * 2)  # type: ignore[list-item]
        first, late = jobs
        first()
        assert processor.query_deserialize_result(task_id) is True
        late()
        assert processor.query_deserialize_result(task_id) is None
    finally:
        processor.close()


def test_load_completes_when_an_extra_worker_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller frees the buffers if submit raises, so once a worker has the
    load, a thread that fails to start must not make submit raise."""
    start = threading.Thread.start
    started: list[threading.Thread] = []

    def _start_only_one(thread: threading.Thread) -> None:
        if started:
            raise RuntimeError("can't start new thread")
        started.append(thread)
        start(thread)

    release = threading.Event()
    seen: list[object] = []

    def _decrypt(src: object) -> None:
        release.wait(5.0)
        seen.append(src)

    _replace_decrypt(monkeypatch, _decrypt)
    processor = _processor(tmp_path, max_workers=3)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", _start_only_one)
            task_id = processor.submit_deserialize(
                [0, 1, 2],  # type: ignore[list-item]
                [0, 1, 2],  # type: ignore[list-item]
                [_key()] * 3,
            )
        release.set()
        assert _completed(processor.get_deserialize_event_fd())
        assert processor.query_deserialize_result(task_id) is True
        assert sorted(seen) == [0, 1, 2]  # type: ignore[type-var]
    finally:
        release.set()
        processor.close()

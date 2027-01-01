# SPDX-License-Identifier: Apache-2.0
"""AES-GCM encryption serde for L2-at-rest confidentiality.

Encrypts KV cache bytes on store (L1->L2) and decrypts on load (L2->L1),
keyed per ``cache_salt`` so each tenant's ciphertext is distinct. Content is
treated as an opaque byte blob (not tensor-typed), an exact round-trip.

Scope is the L2 tier only: L1 and L0 hold plaintext. See
``docs/design/v1/distributed/serde/aesgcm.md`` for the threat model, key
model, and residual-metadata notes.
"""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass
import os
import struct

# Third Party
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, ObjectKeyIdentity
from lmcache.v1.distributed.serde.async_processor import AsyncSerdeProcessor
from lmcache.v1.distributed.serde.base import (
    Deserializer,
    SerdeProcessor,
    SerdeTaskId,
    Serializer,
)
from lmcache.v1.distributed.serde.factory import register_serde_factory
from lmcache.v1.distributed.serde.key_provider import HkdfKeyProvider, KeyProvider
from lmcache.v1.memory_management import MemoryObj

logger = init_logger(__name__)

# Wire frame per chunk: [1B version][IV_LEN IV][ciphertext || TAG_LEN tag].
# Version 2 authenticates the object identity as associated data; version 1
# frames have none and are rejected.
_VERSION = 2
_IV_LEN = 12  # 96-bit nonce (GCM native size)
_TAG_LEN = 16  # GCM authentication tag
_HDR_LEN = 1 + _IV_LEN
_FRAME_OVERHEAD = _HDR_LEN + _TAG_LEN

_SUPPORTED_AES_BITS = (128, 256)

# HKDF ``info`` domain-separation prefix for keys derived for this serde.
_HKDF_INFO_PREFIX = b"lmcache-l2-aesgcm-v1"

# Domain prefix of the associated data that binds a frame to its object.
_AAD_PREFIX = b"lmcache-l2-aesgcm-aad-v2"


def _plaintext_bytes(layout_desc: MemoryLayoutDesc) -> int:
    """Return the total byte size of the KV data described by ``layout_desc``."""
    total = 0
    for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True):
        n = 1
        for dim in shape:
            n *= int(dim)
        total += n * torch.empty((), dtype=dtype).element_size()
    return total


def _length_prefixed(data: bytes) -> bytes:
    """Return ``data`` preceded by its length as a big-endian ``uint32``."""
    return struct.pack(">I", len(data)) + data


def _associated_data(identity: ObjectKeyIdentity) -> bytes:
    """Encode ``identity`` as the AES-GCM associated data of its frame.

    Binding every identity field means a frame copied or moved to another
    object key fails authentication instead of loading as that key's KV.
    The encoding is unambiguous: variable-length fields are length-prefixed,
    integers are fixed-width big-endian, and tags are a count followed by
    name/value pairs in sorted name order.

    Args:
        identity: The identity of the object the frame is stored under.

    Returns:
        The associated-data bytes.
    """
    parts = [
        _AAD_PREFIX,
        _length_prefixed(identity.chunk_hash),
        _length_prefixed(identity.model_name.encode()),
        struct.pack(">qQ", identity.kv_rank, identity.object_group_id),
        _length_prefixed(identity.cache_salt.encode()),
        struct.pack(">I", len(identity.tags)),
    ]
    for name in sorted(identity.tags):
        parts.append(_length_prefixed(name.encode()))
        parts.append(_length_prefixed(identity.tags[name].encode()))
    return b"".join(parts)


class AesGcmSerializer(Serializer):
    """Encrypt KV bytes with AES-GCM, keyed per ``cache_salt``.

    Args:
        key_provider: Supplies the AES key for each key's ``cache_salt``.
    """

    def __init__(self, key_provider: KeyProvider) -> None:
        self._keys = key_provider

    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        """Encrypt ``src`` into ``dst`` as ``[version][iv][ciphertext||tag]``.

        Args:
            src: Source KV bytes (read-locked).
            dst: Destination byte buffer, sized by ``estimate_serialized_size``.
            key: Object key; ``key.cache_salt`` selects the encryption key and
                the frame is bound to ``key.identity``.

        Returns:
            Number of bytes written to ``dst``.
        """
        dek = self._keys.get_key(key.cache_salt)
        iv = os.urandom(_IV_LEN)
        # Cast to native "B": MemoryObj.byte_array is a ctypes-backed memoryview
        # with format "<B", which does not support slice assignment.
        plaintext = memoryview(src.byte_array).cast("B")
        out = memoryview(dst.byte_array).cast("B")
        frame_end = _HDR_LEN + len(plaintext) + _TAG_LEN
        out[0:1] = bytes((_VERSION,))
        out[1:_HDR_LEN] = iv
        AESGCM(dek).encrypt_into(
            iv, plaintext, _associated_data(key.identity), out[_HDR_LEN:frame_end]
        )
        return frame_end

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return exact framed size: plaintext + version + IV + tag.

        AES-GCM ciphertext is the plaintext length plus a 16-byte tag (no
        padding), so this is exact rather than an upper bound.
        """
        return _plaintext_bytes(layout_desc) + _FRAME_OVERHEAD


class AesGcmDeserializer(Deserializer):
    """Decrypt AES-GCM ciphertext produced by :class:`AesGcmSerializer`.

    Args:
        key_provider: Supplies the AES key for each key's ``cache_salt``.
    """

    def __init__(self, key_provider: KeyProvider) -> None:
        self._keys = key_provider

    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        """Decrypt ``src``'s frame into ``dst``'s KV buffer.

        The ciphertext length is taken from ``dst``'s size (the plaintext
        length), not ``src``, which may be padded larger than the stored frame.

        Args:
            src: Source byte buffer holding the stored frame (may be padded).
            dst: Destination KV buffer (write-locked); its size is the plaintext
                length. Zeroed if authentication fails.
            key: Object key; ``key.cache_salt`` selects the decryption key and
                ``key.identity`` must match the key the frame was stored under.

        Raises:
            ValueError: If the frame header/version is malformed.
            cryptography.exceptions.InvalidTag: If the ciphertext was tampered
                with, the wrong key is used, or the frame was stored under a
                different object key (surfaces as a load miss).
        """
        out = memoryview(dst.byte_array).cast("B")
        plaintext_len = len(out)
        blob = memoryview(src.byte_array).cast("B")
        frame_end = _HDR_LEN + plaintext_len + _TAG_LEN
        if len(blob) < frame_end or blob[0] != _VERSION:
            raise ValueError("aesgcm serde: malformed frame or unknown version")
        dek = self._keys.get_key(key.cache_salt)
        try:
            AESGCM(dek).decrypt_into(
                blob[1:_HDR_LEN],
                blob[_HDR_LEN:frame_end],
                _associated_data(key.identity),
                out,
            )
        except InvalidTag:
            # cryptography < 51 leaves the unauthenticated plaintext in ``out``.
            out[:] = bytes(plaintext_len)
            raise


@dataclass
class _Load:
    """A load that several workers share. The processor's lock guards it."""

    task_id: SerdeTaskId
    # (src, dst, key) of the objects no worker has taken yet
    remaining: Iterator[tuple[MemoryObj, MemoryObj, ObjectKey]]
    # Workers inside the load, each of which may be using its buffers
    active_workers: int = 0
    # False once any object failed
    success: bool = True
    # True once the result is stored; a worker that starts later must return
    done: bool = False


class _AesGcmSerdeProcessor(AsyncSerdeProcessor):
    """Lets the workers share the objects of one load.

    Stores, and every task when ``max_workers`` is 1, run as in the base class.
    """

    def __init__(
        self, serializer: Serializer, deserializer: Deserializer, max_workers: int
    ) -> None:
        super().__init__(serializer, deserializer, max_workers=max_workers)
        self._max_workers = max_workers

    def submit_deserialize(
        self,
        src_objs: list[MemoryObj],
        dst_objs: list[MemoryObj],
        keys: list[ObjectKey],
    ) -> SerdeTaskId:
        """Share the objects of one load among up to ``max_workers`` workers."""
        num_workers = min(len(src_objs), self._max_workers)
        if num_workers <= 1:
            return super().submit_deserialize(src_objs, dst_objs, keys)
        load = _Load(self._alloc_task_id(), zip(src_objs, dst_objs, keys, strict=True))
        self._pool.submit(self._run_load, load)
        try:
            for _ in range(num_workers - 1):
                self._pool.submit(self._run_load, load)
        except RuntimeError:
            # The workers already submitted finish the load. Raising here would
            # make the caller free buffers they are using.
            logger.exception("Serde load %d runs on fewer workers", load.task_id)
        return load.task_id

    def _run_load(self, load: _Load) -> None:
        """Decrypt objects of ``load`` until none is left.

        The last worker to leave stores the result and signals the notifier. Not
        earlier, even after a failure: the caller frees all buffers on completion.
        """
        with self._lock:
            if load.done:
                return
            load.active_workers += 1
        success = True
        try:
            while True:
                with self._lock:
                    item = next(load.remaining, None)
                if item is None:
                    break
                self._deserializer.deserialize(*item)
        except Exception:
            logger.exception("Serde load %d failed", load.task_id)
            success = False

        with self._lock:
            if not success:
                load.success = False
                load.remaining = iter(())
            load.active_workers -= 1
            if load.active_workers > 0:
                return
            load.done = True
            self._completed_deserialize[load.task_id] = load.success
        try:
            self._deserialize_efd.notify()
        except OSError:
            logger.exception("Failed to signal notifier for load %d", load.task_id)


def _create_aesgcm_serde(kwargs: dict[str, object]) -> SerdeProcessor:
    """Build the aesgcm serde from ``SerdeConfig.kwargs``.

    Kwargs:
        key_provider: ``"hkdf"`` (default). ``"keyring"`` is reserved for
            per-tenant provisioned keys and is not yet implemented.
        aes_bits: ``128`` (default) or ``256``.
        master_key_path: Path to the master-key file (required for ``hkdf``).
        max_workers: Serde thread-pool size (default ``1``); more than one
            also speeds up a single load.

    Raises:
        ValueError: On an unsupported ``key_provider`` / ``aes_bits``, or an
            empty ``master_key_path``.
        OSError: If ``master_key_path`` is set but cannot be read.
        RuntimeError: If the installed ``cryptography`` is too old.
    """
    # The documented accelerator installs use --no-deps, so pip may not have
    # applied the version in requirements/common.txt.
    if not hasattr(AESGCM, "encrypt_into"):
        raise RuntimeError(
            "aesgcm serde: the installed cryptography is too old; "
            "run: pip install 'cryptography>=50'"
        )
    provider_name = str(kwargs.get("key_provider", "hkdf"))
    aes_bits = int(kwargs.get("aes_bits", 128))  # type: ignore[call-overload]
    if aes_bits not in _SUPPORTED_AES_BITS:
        raise ValueError(
            f"aes_bits must be one of {_SUPPORTED_AES_BITS}, got {aes_bits}"
        )

    if provider_name == "hkdf":
        master_key_path = str(kwargs.get("master_key_path", ""))
        if not master_key_path:
            raise ValueError("aesgcm serde 'hkdf' requires 'master_key_path'")
        with open(master_key_path, "rb") as f:
            master_key = f.read()
        provider: KeyProvider = HkdfKeyProvider(
            master_key, key_len=aes_bits // 8, info_prefix=_HKDF_INFO_PREFIX
        )
    else:
        raise ValueError(
            f"unsupported key_provider {provider_name!r} (only 'hkdf' is implemented)"
        )

    max_workers = int(kwargs.get("max_workers", 1))  # type: ignore[call-overload]
    return _AesGcmSerdeProcessor(
        AesGcmSerializer(provider),
        AesGcmDeserializer(provider),
        max_workers=max_workers,
    )


register_serde_factory("aesgcm", _create_aesgcm_serde)

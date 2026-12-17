# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral dynamic NIXL storage agent interfaces and lifecycle."""

# Future
from __future__ import annotations

# Standard
from abc import ABC, abstractmethod
from typing import Any
import asyncio
import hashlib
import os
import uuid

# Third Party
from nixl._api import nixl_agent as NixlAgent
from nixl._api import nixl_agent_config as NixlAgentConfig
from nixl._api import nixl_xfer_handle as NixlXferHandle
from nixl._api import nixlBind

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.key_codec import (
    FS_LONG_NAME_PREFIX,
    FS_NAME_MAX_BYTES,
    encode_tags,
)

#: Salt characters kept verbatim in a file name. Every other character is
#: percent-encoded, because some NAS exports (for example VAST, which applies
#: SMB naming rules to NFS) reject ``: | " * < > ? \`` with EINVAL, and
#: Dynamo's salt is ``dynamo-cache-salt:<id>``.
_PORTABLE_SALT_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)

#: Length of the ``.tmp.<uuid4 hex>`` suffix a store writes before its rename.
#: The temporary name must fit in NAME_MAX too.
TMP_SUFFIX_LEN = len(".tmp.") + 32


def _encode_salt(salt: str) -> str:
    """Return ``salt`` with every non-portable character percent-encoded.

    ``%`` itself is encoded, so the mapping is injective, and a salt made only
    of portable characters is returned unchanged (its file name is unchanged).
    """
    if all(c in _PORTABLE_SALT_CHARS for c in salt):
        return salt
    return "".join(
        c
        if c in _PORTABLE_SALT_CHARS
        else "".join(f"%{b:02X}" for b in c.encode("utf-8"))
        for c in salt
    )


def _object_key_to_filename(key: ObjectKey) -> str:
    """Derive a deterministic storage object name from an object key.

    A non-empty ``cache_salt`` is appended as a trailing ``@``-delimited
    field, matching the S3 and filesystem L2 adapters. An empty salt, or one
    made only of ``[A-Za-z0-9._-]``, retains the exact legacy filename; other
    salt characters are percent-encoded (see ``_encode_salt``). A name whose
    temporary form would exceed NAME_MAX becomes ``l-<sha256>.bin``, like the
    filesystem adapter's fallback; such a name is not reversible.

    Args:
        key: Key identifying the stored cache object.

    Returns:
        A deterministic object name that is safe to use as a file name.
    """
    # The encoded salt goes into the name string, not back into the key:
    # ObjectKeyIdentity caps cache_salt at 128 chars, and encoding lengthens it.
    encoded_salt = _encode_salt(key.cache_salt)
    token = encode_tags(key.identity.tags)
    suffix = f"@{encoded_salt}" if encoded_salt else ""
    if token:
        suffix = f"@{encoded_salt}@{token}"
    name = (
        f"{key.model_name.replace('/', '--')}_{key.kv_rank:08x}_"
        f"{key.object_group_id:x}_{key.chunk_hash.hex()}{suffix}.bin"
    )
    if len(name.encode("utf-8")) + TMP_SUFFIX_LEN <= FS_NAME_MAX_BYTES:
        return name
    return (
        f"{FS_LONG_NAME_PREFIX}{hashlib.sha256(name.encode('utf-8')).hexdigest()}.bin"
    )


def _object_key_to_relpath(key: ObjectKey) -> str:
    """Return a two-level chunk-hash-sharded path for ``key``.

    The shard remains independent of ``cache_salt``; salted keys with the same
    chunk hash have distinct filenames inside the same shard.
    """
    chunk_hex = key.chunk_hash.hex()
    return os.path.join(chunk_hex[:2], chunk_hex[2:4], _object_key_to_filename(key))


class DynamicNixlStorageAgent(ABC):
    """Base class for dynamic NIXL storage agents.

    This class owns the NIXL agent, the L1 memory registration, and the common
    transfer lifecycle. Concrete agents map :class:`ObjectKey` values to their
    storage backend without exposing backend-specific paths to callers.
    """

    def __init__(
        self,
        device: str,
        backend: str,
        backend_params: dict[str, str],
        l1_memory_desc: L1MemoryDesc,
    ) -> None:
        self.backend = backend
        self.device = device
        self.backend_params = backend_params
        self.l1_align_bytes = l1_memory_desc.align_bytes

        self.agent_name = "DynNixlAgent_" + str(uuid.uuid4())
        nixl_conf = NixlAgentConfig(backends=[])
        self.nixl_agent = NixlAgent(self.agent_name, nixl_conf)
        self.nixl_agent.create_backend(backend, backend_params)

        self._init_mem_handlers(
            device,
            l1_memory_desc.ptr,
            l1_memory_desc.size,
            l1_memory_desc.align_bytes,
            device_id=0,
        )

    def get_memory_indices(self, raw_addr: int, mem_size: int) -> list[int]:
        """Return the registered L1 page indices for a memory range.

        Args:
            raw_addr: Starting address of the memory range.
            mem_size: Size of the memory range in bytes.

        Returns:
            Registered NIXL page indices covering the memory range.

        Raises:
            ValueError: If the address or size is not L1-page aligned.
        """
        if raw_addr % self.l1_align_bytes != 0:
            raise ValueError(
                f"Raw address {raw_addr} is not aligned to "
                f"page size {self.l1_align_bytes}"
            )
        if mem_size % self.l1_align_bytes != 0:
            raise ValueError(
                f"Memory size {mem_size} is not a multiple of "
                f"page size {self.l1_align_bytes}"
            )
        num_pages = mem_size // self.l1_align_bytes
        return [(raw_addr // self.l1_align_bytes + i) for i in range(num_pages)]

    def close(self) -> None:
        """Release NIXL resources owned by this storage agent."""
        self.nixl_agent.release_dlist_handle(self.mem_xfer_handler)
        self.nixl_agent.deregister_memory(self.mem_reg_descs)

    @abstractmethod
    async def dynamic_store(self, mem_indices: list[int], key: ObjectKey) -> None:
        """Store L1 memory pages for ``key`` in the backing storage."""

    @abstractmethod
    async def dynamic_load(self, mem_indices: list[int], key: ObjectKey) -> None:
        """Load the stored pages for ``key`` into L1 memory."""

    @abstractmethod
    def dynamic_delete(self, key: ObjectKey) -> None:
        """Delete the backing-storage object associated with ``key``."""

    @abstractmethod
    def get_stored_size(self, key: ObjectKey) -> int | None:
        """Return the stored size for ``key``, or ``None`` if it is absent."""

    @abstractmethod
    def cleanup(self) -> None:
        """Perform best-effort cleanup of backend-specific transient data."""

    def _init_mem_handlers(
        self,
        device: str,
        buffer_ptr: int,
        buffer_size: int,
        page_size: int,
        device_id: int,
    ) -> None:
        """Register the L1 memory used by all dynamic storage transfers."""
        reg_list = [(buffer_ptr, buffer_size, device_id, "")]
        xfer_desc = [
            (base_addr, page_size, device_id)
            for base_addr in range(buffer_ptr, buffer_ptr + buffer_size, page_size)
        ]
        mem_type = "DRAM" if device == "cpu" else "VRAM"
        self.mem_reg_descs = self.nixl_agent.register_memory(
            reg_list, mem_type=mem_type
        )
        xfer_descs = self.nixl_agent.get_xfer_descs(xfer_desc, mem_type=mem_type)
        self.mem_xfer_handler = self.nixl_agent.prep_xfer_dlist(
            "", xfer_descs, mem_type=mem_type
        )

    async def _transfer(
        self,
        direction: str,
        mem_indices: list[int],
        storage_xfer_handler: Any,
    ) -> None:
        """Transfer pages between L1 memory and a prepared storage handler."""
        storage_indices = list(range(len(mem_indices)))
        handle = self.nixl_agent.make_prepped_xfer(
            direction,
            self.mem_xfer_handler,
            mem_indices,
            storage_xfer_handler,
            storage_indices,
        )
        try:
            await self._post_non_blocking(handle)
        finally:
            self.nixl_agent.release_xfer_handle(handle)

    async def _post_non_blocking(self, handle: NixlXferHandle) -> None:
        """Await a NIXL transfer until done.

        Spin-checks up to 20 times without yielding before falling back to a
        1 ms cooperative sleep. ``io_uring``-backed backends (IBM_SCALE, GDS)
        typically complete in <1 ms and will be "DONE" during the spin,
        eliminating the 10 ms floor that the old unconditional sleep imposed.

        The sleep is placed *before* ``check_xfer_state`` in the back-off
        loop so that a transfer completing on the first check exits
        immediately without paying an extra sleep on the way out.
        """
        state = self.nixl_agent.transfer(handle)
        # Fast path: spin-check without yielding for io_uring-backed backends.
        if state != "DONE" and state != "ERR":
            for _ in range(20):
                try:
                    state = self.nixl_agent.check_xfer_state(handle)
                except nixlBind.nixlBackendError:
                    raise
                if state == "DONE" or state == "ERR":
                    break
        # Back-off: sleep *before* each check so a transfer completing on
        # the first poll exits immediately without paying an extra sleep.
        while state != "DONE" and state != "ERR":
            await asyncio.sleep(0.001)
            try:
                state = self.nixl_agent.check_xfer_state(handle)
            except nixlBind.nixlBackendError:
                raise
        if state == "ERR":
            raise RuntimeError("NIXL transfer failed")

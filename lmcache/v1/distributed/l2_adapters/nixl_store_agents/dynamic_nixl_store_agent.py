# SPDX-License-Identifier: Apache-2.0
"""Backend-neutral dynamic NIXL storage agent interfaces and lifecycle."""

# Future
from __future__ import annotations

# Standard
from abc import ABC, abstractmethod
from typing import Any
import asyncio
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
from lmcache.v1.distributed.key_codec import format_storage_key


def _object_key_to_filename(key: ObjectKey) -> str:
    """Derive a deterministic storage object name from an object key.

    A non-empty ``cache_salt`` is appended as a trailing ``@``-delimited
    field, matching the S3 and filesystem L2 adapters. An empty salt retains
    the exact legacy filename.

    Args:
        key: Key identifying the stored cache object.

    Returns:
        A deterministic object name that is safe to use as a file name.
    """
    return format_storage_key(
        key, "{model}_{rank}_{group}_{hash}{suffix}.bin", model_separator="--"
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

        self._active_xfer_handles: dict[int, NixlXferHandle] = {}
        self._unreleased_xfer_error: Exception | None = None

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

    def is_transfer_active(self, handle: NixlXferHandle) -> bool:
        """Return whether ``handle`` has not yet reached a terminal state."""
        return id(handle) in self._active_xfer_handles

    def has_active_transfers(self) -> bool:
        """Return whether any NIXL transfer handle has not reached a terminal state."""
        return bool(self._active_xfer_handles)

    def unreleased_transfer_error(self) -> Exception | None:
        """Return the first transfer-handle release error recorded, if any."""
        return self._unreleased_xfer_error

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
            if not self.is_transfer_active(handle):
                self._release_xfer_handle(handle)

    def _release_xfer_handle(self, handle: NixlXferHandle) -> None:
        """Release a completed transfer handle, recording active/release failures."""
        if id(handle) in self._active_xfer_handles:
            err = RuntimeError(
                "Cannot release NIXL transfer handle while transfer is still active"
            )
            if self._unreleased_xfer_error is None:
                self._unreleased_xfer_error = err
            raise err
        try:
            self.nixl_agent.release_xfer_handle(handle)
        except Exception as exc:
            if self._unreleased_xfer_error is None:
                self._unreleased_xfer_error = exc
            raise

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
        if state != "DONE" and state != "ERR":
            self._active_xfer_handles[id(handle)] = handle
            # Fast path: spin-check without yielding for io_uring-backed backends.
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
            self._active_xfer_handles.pop(id(handle), None)
        if state == "ERR":
            raise RuntimeError("NIXL transfer failed")

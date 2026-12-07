# SPDX-License-Identifier: Apache-2.0
"""MUSA cache context for LMCache-driven multiprocess transfer."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.buffer_registration import BufferRegistration
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.group_view import engine_group_layer_indices
from lmcache.v1.common.kv_format import get_spec_class
from lmcache.v1.common.kv_format.types import DiscoverableKVCache
from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import (
    LayoutHints,
    get_device,
    get_group_data_ptrs,
    normalize_and_discover_per_layer_formats,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.stream import create_stream

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.common.group_view import EngineGroupInfo
    from lmcache.v1.platform.base.object_group_transfer import ObjectGroupTransfer

logger = init_logger(__name__)


def unwrap_kv_cache_tensors(kv_caches: KVCache) -> list[torch.Tensor]:
    """Return tensors reconstructed from MUSA IPC wrappers.

    Args:
        kv_caches: MUSA IPC wrappers received over the multiprocess wire.

    Returns:
        The reconstructed MUSA KV-cache tensors.
    """
    return [wrapper.to_tensor() for wrapper in kv_caches]


class _MUSAHostCallbackStream:
    """Small adapter for stream-ordered callback call sites.

    CUDA contexts expose a CuPy stream as ``cupy_stream``. MUSA does not use
    CuPy here, so this adapter provides ordered callback and synchronization
    operations over a TorchMUSA stream and exposes its pointer through the
    existing platform stream contract.
    """

    def __init__(self, stream: object) -> None:
        self._stream = stream

    def synchronize(self) -> None:
        """Wait for all work submitted to the wrapped MUSA stream."""
        synchronize = getattr(self._stream, "synchronize", None)
        if not callable(synchronize):
            raise RuntimeError("MUSA stream does not support synchronization")
        synchronize()

    @property
    def ptr(self) -> int:
        """Return the wrapped MUSA stream pointer for platform call sites."""
        pointer = getattr(self._stream, "musa_stream", None)
        if pointer is None:
            pointer = getattr(self._stream, "ptr", None)
        if pointer is None:
            raise RuntimeError("MUSA stream does not expose a stream pointer")
        return int(pointer)

    def launch_host_func(self, callback: Any, arg: Any = None) -> None:
        """Schedule or run ``callback(arg)``.

        If the backend stream exposes ``launch_host_func`` directly, delegate
        to it. Otherwise synchronize the stream before running the callback on
        the current thread.
        """
        launch_host_func = getattr(self._stream, "launch_host_func", None)
        if callable(launch_host_func):
            launch_host_func(callback, arg)
            return
        self.synchronize()
        callback(arg)


class _TempMUSABuffer:
    """Owns MUSA staging buffers for MP block-transfer batches."""

    def __init__(
        self,
        kv_layer_groups_manager: KVLayerGroupsManager,
        lmcache_tokens_per_chunk: int,
        device: torch.device,
        max_batch_size: int = 4,
    ) -> None:
        self._kv_groups_manager = kv_layer_groups_manager
        self._lmcache_tokens_per_chunk = lmcache_tokens_per_chunk
        self._max_batch_size = max_batch_size

        self._temp_buffer = torch.empty(
            self._get_size_for_single_batch() * max_batch_size,
            dtype=torch.uint8,
            device=device,
        )
        self._offset_map_kernel_group_only: dict[tuple[int, int], tuple[int, int]] = {}
        self._offset_map_object_group_only: dict[tuple[int, int], tuple[int, int]] = {}

        offset = 0
        for batch_idx in range(max_batch_size):
            for object_group_idx in range(self._kv_groups_manager.num_object_groups):
                object_group_start_offset = offset
                object_group_size = 0
                object_group = self._kv_groups_manager.object_groups[object_group_idx]
                for kernel_group_idx in object_group.kernel_group_indices:
                    size = self._get_size_for_kernel_group(kernel_group_idx)
                    self._offset_map_kernel_group_only[
                        (batch_idx, kernel_group_idx)
                    ] = (
                        offset,
                        size,
                    )
                    offset += size
                    object_group_size += size

                self._offset_map_object_group_only[(batch_idx, object_group_idx)] = (
                    object_group_start_offset,
                    object_group_size,
                )

        self._shape_cache_kernel_group: dict[int, tuple[torch.Size, torch.dtype]] = {}
        for kernel_group_idx in range(self._kv_groups_manager.num_kernel_groups):
            shape = self._get_shape_for_kernel_group(
                self._lmcache_tokens_per_chunk,
                kernel_group_idx,
            )
            group = self._kv_groups_manager.kernel_groups[kernel_group_idx]
            self._shape_cache_kernel_group[kernel_group_idx] = (shape, group.dtype)

    @property
    def max_batch_size(self) -> int:
        """Return the number of chunks that fit in the staging buffer."""
        return self._max_batch_size

    @property
    def buffer(self) -> torch.Tensor:
        """Return the flat staging tensor (for GDS muFile registration)."""
        return self._temp_buffer

    def get_temp_kernel_group_buffer(
        self,
        batch_idx: int,
        kernel_group_idx: int,
    ) -> torch.Tensor:
        """Return a typed staging view for a batch/kernel-group pair."""
        key = (batch_idx, kernel_group_idx)
        if key not in self._offset_map_kernel_group_only:
            raise ValueError(
                f"Invalid batch_idx {batch_idx} or kernel_group_idx {kernel_group_idx}"
            )

        offset, size = self._offset_map_kernel_group_only[key]
        shape, dtype = self._shape_cache_kernel_group[kernel_group_idx]
        return self._temp_buffer[offset : offset + size].view(dtype).view(shape)

    def get_temp_object_group_buffer(
        self,
        batch_idx: int,
        object_group_idx: int,
    ) -> torch.Tensor:
        """Return a flat ``uint8`` staging view for a batch/object-group pair."""
        key = (batch_idx, object_group_idx)
        if key not in self._offset_map_object_group_only:
            raise ValueError(
                f"Invalid batch_idx {batch_idx} or object_group_idx {object_group_idx}"
            )

        offset, size = self._offset_map_object_group_only[key]
        return self._temp_buffer[offset : offset + size]

    def get_kernel_group_shape_dtype(
        self,
        num_tokens: int,
        kernel_group_idx: int,
    ) -> tuple[torch.Size, torch.dtype]:
        """Return ``(shape, dtype)`` for a kernel group and token count."""
        _, dtype = self._shape_cache_kernel_group[kernel_group_idx]
        return self._get_shape_for_kernel_group(num_tokens, kernel_group_idx), dtype

    def get_cache_size_per_token(self) -> int:
        """Return total cache bytes per logical token across all groups."""
        return self._get_size_for_single_batch() // self._lmcache_tokens_per_chunk

    def _get_shape_for_kernel_group(
        self,
        num_tokens: int,
        kernel_group_idx: int,
    ) -> torch.Size:
        if num_tokens % self._lmcache_tokens_per_chunk != 0:
            raise ValueError(
                f"num_tokens ({num_tokens}) must be a multiple of "
                f"lmcache_tokens_per_chunk ({self._lmcache_tokens_per_chunk})"
            )

        group = self._kv_groups_manager.kernel_groups[kernel_group_idx]
        sd = group.shape_desc
        num_chunks = num_tokens // self._lmcache_tokens_per_chunk
        num_slots = (
            self._kv_groups_manager.get_slots_per_chunk_in_sw(kernel_group_idx)
            * num_chunks
        )
        engine_kv_format = group.engine_kv_format
        assert engine_kv_format is not None
        return torch.Size(
            get_spec_class(engine_kv_format).staging_shape(
                group.num_layers,
                num_slots,
                group.hidden_dim_size,
                int(sd.kv_size),
            )
        )

    def _get_size_for_kernel_group(self, kernel_group_idx: int) -> int:
        shape = self._get_shape_for_kernel_group(
            self._lmcache_tokens_per_chunk,
            kernel_group_idx,
        )
        group = self._kv_groups_manager.kernel_groups[kernel_group_idx]
        return shape.numel() * group.dtype.itemsize

    def _get_size_for_object_group(self, object_group_idx: int) -> int:
        object_group = self._kv_groups_manager.object_groups[object_group_idx]
        return sum(
            self._get_size_for_kernel_group(kernel_group_idx)
            for kernel_group_idx in object_group.kernel_group_indices
        )

    def _get_size_for_single_batch(self) -> int:
        return sum(
            self._get_size_for_object_group(object_group_idx)
            for object_group_idx in range(self._kv_groups_manager.num_object_groups)
        )


class MUSACacheContext(BaseCacheContext):
    """Cache context for MUSA-backed KV tensors in MP handle mode."""

    device_type = "musa"

    def __init__(
        self,
        kv_caches: KVCache,
        lmcache_tokens_per_chunk: int = 256,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: "Sequence[EngineGroupInfo]" = (),
        engine_type: EngineType = EngineType.VLLM,
        separate_object_groups: bool = True,
        full_sw_kv: bool = False,
        *,
        object_group_transfer: ObjectGroupTransfer | None = None,
    ) -> None:
        """Build a MUSA cache context from IPC-wrapped KV tensors.

        Args:
            kv_caches: MUSA IPC wrappers received during server registration.
            lmcache_tokens_per_chunk: Tokens per LMCache object.
            layout_hints: Optional KV layout hints from the serving engine.
            engine_group_infos: Engine-neutral group metadata.
            engine_type: Serving engine that produced the KV cache.
            separate_object_groups: Whether to split object groups by window.
            full_sw_kv: Whether sliding-window groups transfer their full KV.
            object_group_transfer: Optional callback for the base full-chunk
                transfer method; device overrides remain active.

        Raises:
            ValueError: If reconstructed tensors are not MUSA tensors.
        """
        self._ipc_wrappers = tuple(kv_caches)
        self._buffer_registration: BufferRegistration | None = None
        try:
            self._initialize(
                kv_caches,
                lmcache_tokens_per_chunk,
                layout_hints,
                engine_group_infos,
                engine_type,
                separate_object_groups,
                full_sw_kv,
                object_group_transfer,
            )
        except BaseException:
            self.close()
            raise

    def _initialize(
        self,
        kv_caches: KVCache,
        lmcache_tokens_per_chunk: int,
        layout_hints: LayoutHints | None,
        engine_group_infos: "Sequence[EngineGroupInfo]",
        engine_type: EngineType,
        separate_object_groups: bool,
        full_sw_kv: bool,
        object_group_transfer: ObjectGroupTransfer | None,
    ) -> None:
        """Initialize reconstructed tensors and MUSA transfer resources."""
        unwrapped = cast(DiscoverableKVCache, unwrap_kv_cache_tensors(kv_caches))
        discovered, engine_kv_formats = normalize_and_discover_per_layer_formats(
            unwrapped,
            engine_group_layer_indices(engine_group_infos),
            engine_type,
            layout_hints,
        )
        # KV-list discovery returns nested ``[key_layers, value_layers]`` rather
        # than a flat per-layer tensor list, so only require a list layout here.
        if not isinstance(discovered, list):
            raise ValueError("MUSACacheContext requires a list-based KV layout")
        normalized_discoverable = cast(DiscoverableKVCache, discovered)
        self.device_ = get_device(normalized_discoverable)
        if self.device_.type != "musa":
            raise ValueError(
                f"MUSACacheContext expected MUSA tensors, got {self.device_.type!r}"
            )
        num_layers_val = len(engine_kv_formats)

        kv_layer_groups_manager = KVLayerGroupsManager(
            normalized_discoverable,
            engine_kv_formats=engine_kv_formats,
            engine_group_infos=engine_group_infos,
            lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
            separate_object_groups=separate_object_groups,
        )
        if full_sw_kv:
            kv_layer_groups_manager.enable_full_sw_kv()

        block_ids_buffer = torch.empty(
            1 << 20,
            dtype=torch.long,
            device=self.device_,
        )

        # BaseCacheContext still types kv_caches as list[Tensor]; nested KV-list
        # layouts are stored as DiscoverableKVCache and cast at the boundary.
        super().__init__(
            kv_caches=cast(list[torch.Tensor], discovered),
            device=self.device_,
            num_layers=num_layers_val,
            kv_layer_groups_manager=kv_layer_groups_manager,
            block_ids_buffer=block_ids_buffer,
            lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
            object_group_transfer=object_group_transfer,
        )

        self.group_kv_pointers_: list[torch.Tensor] = []
        for group_idx, group in enumerate(self.kv_layer_groups_manager_.kernel_groups):
            pointers = get_group_data_ptrs(
                cast(DiscoverableKVCache, self.kv_caches_),
                self.get_engine_kv_format(group_idx),
                group.layer_indices,
            )
            self.group_kv_pointers_.append(
                torch.tensor(pointers, dtype=torch.int64, device=self.device_)
            )

        self._temp_buffer = _TempMUSABuffer(
            kv_layer_groups_manager=self.kv_layer_groups_manager_,
            lmcache_tokens_per_chunk=lmcache_tokens_per_chunk,
            device=self.device_,
            max_batch_size=4,
        )
        self.stream_ = create_stream(self.device_)
        self.host_callback_stream_ = _MUSAHostCallbackStream(self.stream_)

        logger.debug(
            "MUSACacheContext: %d layers, %d blocks, dtype=%s",
            self.num_layers_,
            self.num_blocks,
            self.kv_layer_groups_manager_.kernel_groups[0].dtype,
        )

    def register_staging_buffer(self, registration: BufferRegistration) -> None:
        """Register the full staging buffer on the context's transfer stream.

        Args:
            registration: External registration, retained after success until
                ``close``. Call once after construction and before transfers.

        Raises:
            RuntimeError: If registration fails; the adapter must roll back.
        """
        with torch_dev.stream(self.stream_):
            registration.register(self._temp_buffer.buffer)
        self._buffer_registration = registration

    def close(self) -> None:
        """Synchronize transfers and release receiver-side IPC owners.

        Also releases any staging registration on the context's MUSA stream
        before releasing IPC wrappers.

        Returns:
            None.

        Raises:
            RuntimeError: If the MUSA stream cannot be synchronized.
        """
        stream = getattr(self, "stream_", None)
        temp_buffer = getattr(self, "_temp_buffer", None)
        wrappers = getattr(self, "_ipc_wrappers", ())
        self.close_dma_contexts()
        if not wrappers and self._buffer_registration is None:
            return
        try:
            synchronize = getattr(stream, "synchronize", None)
            if callable(synchronize):
                synchronize()

            # Deregister only after a complete registration succeeded. A
            # failed constructor may have created the staging buffer without
            # owning a registration for it.
            if (
                self._buffer_registration is not None
                and temp_buffer is not None
                and stream is not None
            ):
                with torch_dev.stream(stream):
                    self._buffer_registration.deregister(temp_buffer.buffer)
                self._buffer_registration = None

            kv_tensors = getattr(self, "kv_caches_", None)
            if isinstance(kv_tensors, list):
                kv_tensors.clear()
        finally:
            # IPC owners are independent of GDS registration and must be
            # released even when synchronization or deregistration fails.
            try:
                for wrapper in wrappers:
                    close = getattr(wrapper, "close", None)
                    if callable(close):
                        close()
            finally:
                self._ipc_wrappers = ()

    @property
    def stream(self) -> Any:
        """Return the MUSA stream used for transfer work."""
        return self.stream_

    @property
    def cupy_stream(self) -> _MUSAHostCallbackStream:
        """Return a host-callback stream adapter for shared MP code paths."""
        return self.host_callback_stream_

    def get_kernel_group_kv_pointers(self, kernel_group_idx: int) -> torch.Tensor:
        """Return packed, process-local MUSA pointers for a kernel group.

        Args:
            kernel_group_idx: Index of the requested kernel group.

        Returns:
            A one-dimensional ``int64`` tensor in kernel order. KV-list groups
            contain key-layer pointers followed by value-layer pointers;
            other supported layouts contain one pointer per layer.
        """
        return self.group_kv_pointers_[kernel_group_idx]

    def get_temp_kernel_group_buffer(
        self,
        batch_idx: int,
        kernel_group_idx: int,
    ) -> torch.Tensor:
        """Return the MUSA staging buffer for a batch/kernel-group pair.

        Args:
            batch_idx: Index within the current transfer batch.
            kernel_group_idx: Index of the kernel group to transfer.

        Returns:
            A typed view into the MUSA staging allocation.
        """
        return self._temp_buffer.get_temp_kernel_group_buffer(
            batch_idx,
            kernel_group_idx,
        )

    @property
    def max_batch_size(self) -> int:
        """Return the maximum number of chunks transferred per batch."""
        return self._temp_buffer.max_batch_size

    def get_temp_object_group_buffer(
        self,
        batch_idx: int,
        object_group_idx: int,
    ) -> torch.Tensor:
        """Return the MUSA staging buffer for a batch/object-group pair.

        Args:
            batch_idx: Index within the current transfer batch.
            object_group_idx: Index of the object group to transfer.

        Returns:
            A flat view covering the object's MUSA staging allocation.
        """
        return self._temp_buffer.get_temp_object_group_buffer(
            batch_idx,
            object_group_idx,
        )

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """Return the start of the transfer staging buffer as one flat region.

        Args:
            num_bytes: Bytes the region must hold.

        Returns:
            A flat uint8 view of the buffer's first ``num_bytes`` bytes, or
            None when the staging buffer is smaller than ``num_bytes``.
        """
        staging_buffer = self._temp_buffer.buffer
        if num_bytes > staging_buffer.numel():
            return None
        return staging_buffer[:num_bytes]

    def get_kernel_group_shape_dtype(
        self,
        num_tokens: int,
        kernel_group_idx: int,
    ) -> tuple[torch.Size, torch.dtype]:
        """Return the shape and dtype for a kernel-group allocation.

        Args:
            num_tokens: Number of tokens represented by the allocation.
            kernel_group_idx: Index of the kernel group.

        Returns:
            The allocation shape and element dtype.
        """
        return self._temp_buffer.get_kernel_group_shape_dtype(
            num_tokens,
            kernel_group_idx,
        )

    def cache_size_per_token(self) -> int:
        """Return total cache bytes per logical token across all groups."""
        return self._temp_buffer.get_cache_size_per_token()

    def create_dma_stream(self) -> Any:
        """Return a new stream on the device for a DMA to own."""
        return torch_dev.Stream(device=self.device_)

# SPDX-License-Identifier: Apache-2.0
"""Abstract base class for platform cache contexts.

Defines the common interface every device cache context implements.
Concrete subclasses provide device-specific implementations of stream /
buffer / copy primitives while the base class owns layout-agnostic helpers
(shape calculation, status reporting, block-ID staging).
"""

# Future
from __future__ import annotations

# Standard
from abc import ABC, abstractmethod
from contextlib import ExitStack
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Protocol
import array
import threading

# Third Party
import torch

# First Party
from lmcache.v1.common.utils import (
    get_attention_backend,
    get_concrete_engine_kv_shape_from_shape_desc,
    get_engine_kv_shape_description,
)
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # Standard
    from collections.abc import Hashable, Mapping, Sequence

    # First Party
    from lmcache.v1.common.buffer_registration import BufferRegistration
    from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
    from lmcache.v1.common.memory_management import MemoryObj
    from lmcache.v1.common.ops_types import PageBufferShapeDesc
    from lmcache.v1.platform.base.object_group_transfer import ObjectGroupTransfer


class AttachedDMA(Protocol):
    """A DMA's state, held by a cache context until it closes."""

    def close(self) -> None:
        """Release what the DMA holds."""
        ...


class BaseCacheContext(ABC):
    """Abstract base for device cache contexts.

    Subclasses call :meth:`__init__` after computing the common
    layout parameters and before setting up device-specific state.
    Layout keyword arguments are required. ``object_group_transfer`` is the
    optional default copy callback, supplied at construction by server callers.
    Contexts that only use layout helpers or override ``transfer_object_group``
    do not need it.

    Concrete subclasses MUST set :attr:`device_type` to the
    ``torch.device.type`` string they handle. The platform-agnostic
    :func:`create_cache_context` factory uses this attribute (via the
    platform registry) to pick the right subclass without any
    ``isinstance`` / ``if-elif`` chain.
    """

    #: ``torch.device.type`` string the subclass handles. Concrete
    #: subclasses MUST override this.
    device_type: ClassVar[str] = ""

    # A class default, so close works after a failed constructor.
    _dma_contexts: Mapping[Hashable, AttachedDMA] = MappingProxyType({})

    def __init__(
        self,
        *,
        kv_caches: list[torch.Tensor],
        device: torch.device,
        num_layers: int,
        kv_layer_groups_manager: KVLayerGroupsManager,
        block_ids_buffer: torch.Tensor,
        lmcache_tokens_per_chunk: int,
        object_group_transfer: ObjectGroupTransfer | None = None,
    ) -> None:
        self.kv_caches_ = kv_caches
        self.device_ = device
        self.num_layers_ = num_layers
        self.kv_layer_groups_manager_ = kv_layer_groups_manager
        self.block_ids_buffer_ = block_ids_buffer
        self._retrieve_block_ids_buffer: torch.Tensor | None = None
        self.lmcache_tokens_per_chunk = lmcache_tokens_per_chunk
        self._object_group_transfer = object_group_transfer
        # Imported worker events, held until the stream wait queued on each
        # has been consumed (see hold_imported_event / release_imported_event).
        self._held_imports: dict[int, object] = {}
        self._next_import_token = 0
        self._held_imports_lock = threading.Lock()

    def hold_imported_event(self, event: object) -> int:
        """Keep an imported worker event alive until :meth:`release_imported_event`.

        A stream wait queued on an imported event refers to it until the
        stream has consumed the wait, so the import must outlive the handler
        that queued it.

        Args:
            event: The imported event.

        Returns:
            The token that releases this import.
        """
        with self._held_imports_lock:
            token = self._next_import_token
            self._next_import_token += 1
            self._held_imports[token] = event
            return token

    def release_imported_event(self, token: int) -> None:
        """Drop the imported event behind ``token``; its stream wait has drained.

        Args:
            token: Token returned by :meth:`hold_imported_event`.
        """
        with self._held_imports_lock:
            self._held_imports.pop(token, None)

    # ------------------------------------------------------------------
    # Abstract -- subclasses MUST implement
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def stream(self) -> Any:
        """Returns the device-specific stream for async operations."""
        ...

    @property
    @abstractmethod
    def cupy_stream(self) -> Any:
        """Returns the cupy ExternalStream wrapping *stream*."""
        ...

    @property
    @abstractmethod
    def max_batch_size(self) -> int:
        """Returns the maximum number of concurrent batches."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release device-specific resources (GDS staging buffers, etc.)."""
        ...

    @abstractmethod
    def get_kernel_group_kv_pointers(self, kernel_group_idx: int) -> torch.Tensor:
        """Returns the KV-cache pointer tensor for *kernel_group_idx*."""
        ...

    @abstractmethod
    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """Returns a typed temp-buffer view for a (batch, kernel-group)
        pair."""
        ...

    @abstractmethod
    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Returns a flat uint8 temp-buffer view for a (batch, object-group)
        pair."""
        ...

    @abstractmethod
    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """Return the start of the transfer staging buffer as one flat region.

        Args:
            num_bytes: Bytes the region must hold.

        Returns:
            A flat uint8 view of the buffer's first ``num_bytes`` bytes, or
            None when the staging buffer is smaller than ``num_bytes``.
        """
        ...

    @abstractmethod
    def get_kernel_group_shape_dtype(
        self,
        num_tokens: int,
        kernel_group_idx: int,
    ) -> tuple[torch.Size, torch.dtype]:
        """Returns ``(shape, dtype)`` for *kernel_group_idx*."""
        ...

    @abstractmethod
    def cache_size_per_token(self) -> int:
        """Returns cache size per logical token in bytes (all groups)."""
        ...

    # ------------------------------------------------------------------
    # Concrete -- shared implementations
    # ------------------------------------------------------------------

    @property
    def has_separate_retrieve_stream(self) -> bool:
        """Whether :attr:`retrieve_stream` is a dedicated stream distinct from
        :attr:`stream`."""
        return False

    @property
    def retrieve_stream(self) -> Any:
        """Returns the device stream for H2D retrieve transfers.

        Defaults to :attr:`stream`. Backends that support full-duplex
        D2H/H2D overlap override this to return a dedicated stream
        independent of :attr:`stream`.
        """
        return self.stream

    @property
    def retrieve_cupy_stream(self) -> Any:
        """Returns the cupy ExternalStream wrapping :attr:`retrieve_stream`.

        Defaults to :attr:`cupy_stream`.
        """
        return self.cupy_stream

    def register_staging_buffer(  # noqa: B027 -- optional device capability
        self, registration: BufferRegistration
    ) -> None:
        """Register staging storage before transfers; no-op by default.

        Overrides retain successful registrations until close drains the stream.
        """
        return None

    def allocate_dma_staging(self, slots: int, alignment: int = 1) -> SlotStaging:
        """Allocate staging slots for a DMA that does not share the context's.

        Args:
            slots: Number of slots; each holds one chunk, laid out like the
                context's own slots.
            alignment: Byte boundary each object group starts on, e.g. 4096
                for page-aligned I/O. 1 packs them with no padding.

        Returns:
            The slots, in one allocation the DMA may register with its driver.
        """
        manager = self.kv_layer_groups_manager
        return SlotStaging(
            [
                self.get_kernel_group_shape_dtype(self.lmcache_tokens_per_chunk, idx)
                for idx in range(manager.num_kernel_groups)
            ],
            [group.kernel_group_indices for group in manager.object_groups],
            self.device,
            slots,
            alignment,
        )

    def create_dma_stream(self) -> Any:
        """Return a stream for a DMA to own; by default the context's stream.

        The DMA orders it against the context's stream and drains it before
        the context closes.
        """
        return self.stream

    def attach_dma_contexts(self, contexts: Mapping[Hashable, AttachedDMA]) -> None:
        """Hold the DMA contexts until the context closes.

        Args:
            contexts: One per DMA, keyed by kind.

        Raises:
            RuntimeError: If DMA contexts are attached already.
        """
        if self._dma_contexts:
            raise RuntimeError("DMA contexts are already attached")
        self._dma_contexts = dict(contexts)

    def dma_context(self, kind: Hashable) -> AttachedDMA:
        """Return the attached context of one DMA.

        Raises:
            LookupError: If no DMA of that kind is attached.
        """
        if kind not in self._dma_contexts:
            raise LookupError(f"No DMA context of kind {kind}: none was built")
        return self._dma_contexts[kind]

    def close_dma_contexts(self) -> None:
        """Close every attached DMA; call before releasing KV mappings."""
        contexts, self._dma_contexts = self._dma_contexts, MappingProxyType({})
        with ExitStack() as closing:
            for context in contexts.values():
                closing.callback(context.close)

    @property
    def device(self) -> torch.device:
        """Returns the device where KV-cache tensors live."""
        return self.device_

    @property
    def kv_tensors(self) -> list[torch.Tensor]:
        """Returns the list of per-layer KV cache tensors."""
        return self.kv_caches_

    @property
    def num_layers(self) -> int:
        """Returns the number of layers in the model."""
        return self.num_layers_

    @property
    def num_blocks(self) -> int:
        """Returns the number of blocks in the KV cache.

        Sourced from the kernel groups (one shared block-id space), not a
        representative-format computation.
        """
        return self.kv_layer_groups_manager_.num_blocks

    @property
    def hidden_dim_sizes(self) -> list[int]:
        """Returns hidden dimension sizes per KV layer group."""
        return [
            group.hidden_dim_size
            for group in self.kv_layer_groups_manager.kernel_groups
        ]

    @property
    def kv_layer_groups_manager(self) -> KVLayerGroupsManager:
        """Returns the KV layer groups manager."""
        return self.kv_layer_groups_manager_

    def calculate_num_blocks(self, num_tokens: int, kernel_group_idx: int) -> int:
        """Calculate the number of blocks for *num_tokens* in a kernel
        group."""
        return self.kv_layer_groups_manager.calculate_num_blocks(
            kernel_group_idx, num_tokens
        )

    def get_shape_desc(self, group_idx: int) -> PageBufferShapeDesc:
        """Returns the PageBufferShapeDesc for *group_idx*."""
        return self.kv_layer_groups_manager.get_shape_desc(group_idx)

    def get_engine_kv_format(
        self, kernel_group_idx: int
    ) -> "lmcache_native.EngineKVFormat":
        """Returns the Engine KV format of kernel *kernel_group_idx*.

        Raises:
            ValueError: If the group has no format (a bookkeeping group built by
                ``parse_kvcache_shape_spec`` should never reach the transfer
                path; detection-built groups always carry one).
        """
        groups = self.kv_layer_groups_manager.kernel_groups
        engine_kv_format = groups[kernel_group_idx].engine_kv_format
        if engine_kv_format is None:
            raise ValueError(
                f"kernel group {kernel_group_idx} has no engine_kv_format; a "
                "formatless bookkeeping group reached the transfer path"
            )
        return engine_kv_format

    def engine_kv_formats(self) -> list["lmcache_native.EngineKVFormat"]:
        """Returns the Engine KV format of each kernel group, in group order."""
        num_groups = len(self.kv_layer_groups_manager.kernel_groups)
        return [self.get_engine_kv_format(idx) for idx in range(num_groups)]

    def engine_kv_format_per_layer(
        self,
    ) -> list["lmcache_native.EngineKVFormat | None"]:
        """Returns each layer's Engine KV format, indexed by layer index.

        Formats differ across layers for a mixed-format model. ``None`` marks a
        layer in no kernel group (a cross-layer KV-sharing layer).
        """
        formats: list["lmcache_native.EngineKVFormat | None"] = [
            None
        ] * self.num_layers_
        for kernel_group_idx, group in enumerate(
            self.kv_layer_groups_manager.kernel_groups
        ):
            fmt = self.get_engine_kv_format(kernel_group_idx)
            for layer_idx in group.layer_indices:
                formats[layer_idx] = fmt
        return formats

    def get_slots_per_chunk_in_sw(self, kernel_group_idx: int) -> int:
        """Returns the number of slots per lmcache chunk for D/H
        transfer."""
        return self.kv_layer_groups_manager.get_slots_per_chunk_in_sw(kernel_group_idx)

    def get_kernel_group_kv_pointer_list(self, kernel_group_idx: int) -> list[int]:
        """Returns the host-side list of paged KV pointers of a kernel group.

        Same pointers and order as :meth:`get_kernel_group_kv_pointers`, as
        Python ints for host-side address arithmetic. This default reads the
        device tensor back, which synchronizes the current stream; subclasses
        cache the list.

        Args:
            kernel_group_idx: Index of the kernel group.

        Returns:
            The paged buffer data pointers of the group, in kernel order.
        """
        return self.get_kernel_group_kv_pointers(kernel_group_idx).tolist()

    def get_kernel_group_offset_in_object(
        self, object_group_idx: int, kernel_group_idx: int
    ) -> int:
        """Returns the byte offset of a kernel group's region inside one
        memory object of ``object_group_idx``.

        A memory object concatenates the ``[kv_size, num_layers, slots,
        hidden]`` regions of its kernel groups in the object group's declared
        order (the layout of :func:`get_layout_desc` and of the temp staging
        buffer), each sized for one LMCache chunk.

        Args:
            object_group_idx: Index of the object group.
            kernel_group_idx: Index of a kernel group that belongs to it.

        Returns:
            Byte offset of the kernel group's region from the object start.

        Raises:
            ValueError: If the kernel group is not part of the object group.
        """
        object_group = self.kv_layer_groups_manager.object_groups[object_group_idx]
        offset = 0
        for member_idx in object_group.kernel_group_indices:
            if member_idx == kernel_group_idx:
                return offset
            shape, dtype = self.get_kernel_group_shape_dtype(
                self.lmcache_tokens_per_chunk, member_idx
            )
            offset += shape.numel() * dtype.itemsize
        raise ValueError(
            f"kernel group {kernel_group_idx} is not part of object group "
            f"{object_group_idx} (members: {object_group.kernel_group_indices})"
        )

    def get_kv_buffer_shape(
        self, logical_num_tokens: int, group_idx: int = 0
    ) -> torch.Size:
        """Returns the KV buffer shape for *logical_num_tokens*."""
        group = self.kv_layer_groups_manager.kernel_groups[group_idx]
        compress_ratio = group.tokens_per_block // group.slots_per_block
        if logical_num_tokens % compress_ratio != 0:
            raise ValueError(
                "logical_num_tokens (%d) is not a multiple of "
                "compress_ratio (%d) for group %d"
                % (logical_num_tokens, compress_ratio, group_idx)
            )
        num_slots = logical_num_tokens // compress_ratio
        sd = group.shape_desc
        return torch.Size(
            (sd.kv_size, group.num_layers, num_slots, group.hidden_dim_size)
        )

    def stage_block_ids(
        self,
        block_ids_per_group: list[list[int]],
        *,
        for_retrieve: bool = False,
    ) -> list[torch.Tensor]:
        """Stage per-group block IDs into the staging buffer.

        When ``for_retrieve`` is True on a backend whose
        :attr:`retrieve_stream` is distinct from :attr:`stream`, stages into
        a dedicated retrieve block-ID buffer (allocated lazily on first use)
        so concurrent D2H store and H2D retrieve transfers never overwrite each
        other's block IDs.

        Args:
            block_ids_per_group: Host block IDs per kernel group.
            for_retrieve: Whether the staged IDs are for an H2D retrieve.

        Returns:
            One non-overlapping device tensor view per kernel group.

        Raises:
            ValueError: If the total block-ID count exceeds buffer capacity.
        """
        buffer = self._block_ids_buffer_for(for_retrieve)
        offsets = [0]
        flat: array.array = array.array("q")
        for view_block_ids in block_ids_per_group:
            flat.extend(view_block_ids)
            offsets.append(len(flat))

        total = offsets[-1]
        if total > buffer.shape[0]:
            raise ValueError(
                "block ID total %d exceeds the pre-allocated buffer "
                "size %d" % (total, buffer.shape[0])
            )
        if total:
            cpu_tensor = torch.frombuffer(flat, dtype=torch.long)
            buffer[:total].copy_(cpu_tensor, non_blocking=True)

        return [
            buffer[offsets[i] : offsets[i + 1]] for i in range(len(block_ids_per_group))
        ]

    def transfer_object_group(
        self,
        block_ids_gpu: list[torch.Tensor],
        memory_objs: Sequence[MemoryObj | None],
        *,
        object_group_id: int,
        batch_size: int,
        skip_first_n_tokens: int,
        direction: lmcache_native.TransferDirection,
        transfer_key: str,
        block_ids_host: Sequence[Sequence[int]] = (),
    ) -> None:
        """Enqueue the copy of one object group between the KV cache and
        *memory_objs*, in either direction.

        A subclass that changes the staging layout can override this method.
        The default calls the ``object_group_transfer`` constructor callback;
        see :class:`~lmcache.v1.platform.base.object_group_transfer.ObjectGroupTransfer`
        for argument semantics, completion ownership and copy errors.

        Raises:
            RuntimeError: If no default transfer callback was supplied.
        """
        if self._object_group_transfer is None:
            raise RuntimeError(
                "No object-group transfer callback supplied to cache context"
            )
        self._object_group_transfer(
            self,
            block_ids_gpu,
            memory_objs,
            object_group_id=object_group_id,
            batch_size=batch_size,
            skip_first_n_tokens=skip_first_n_tokens,
            direction=direction,
            transfer_key=transfer_key,
            block_ids_host=block_ids_host,
        )

    # ------------------------------------------------------------------
    # Derived properties (pure helpers)
    # ------------------------------------------------------------------

    @property
    def concrete_engine_kv_shape(self) -> str:
        """Returns the engine KV shape with actual numeric values."""
        group = self.kv_layer_groups_manager.kernel_groups[0]
        engine_kv_format = group.engine_kv_format
        # Detection-built groups always set engine_kv_format; this property
        # is only meaningful for them, so None is unreachable here.
        assert engine_kv_format is not None
        return get_concrete_engine_kv_shape_from_shape_desc(
            group.shape_desc, engine_kv_format
        )

    # ------------------------------------------------------------------
    # Shared report_status
    # ------------------------------------------------------------------

    def _build_group_report_map(self) -> dict[int, int]:
        """Map each kernel-group index to its owning object-group index."""
        return {
            kg_idx: og_idx
            for og_idx, og in enumerate(self.kv_layer_groups_manager.object_groups)
            for kg_idx in og.kernel_group_indices
        }

    def _build_single_group_report(
        self,
        kernel_group_idx: int,
        group: Any,
        group_map: dict[int, int],
    ) -> dict:
        """Build a status dict for a single kernel group.

        Override this in subclasses to inject extra per-group fields
        without duplicating the whole :meth:`report_status` method.
        """
        engine_kv_format = self.get_engine_kv_format(kernel_group_idx)
        return {
            "kernel_group_idx": kernel_group_idx,
            "engine_group_idx": group.engine_group_idx,
            "object_group_idx": group_map.get(kernel_group_idx, 0),
            "num_layers": group.num_layers,
            "layer_indices": list(group.layer_indices),
            "tokens_per_block": group.tokens_per_block,
            "slots_per_block": group.slots_per_block,
            "dtype": str(group.dtype),
            "engine_kv_concrete_shape": (
                get_concrete_engine_kv_shape_from_shape_desc(
                    group.shape_desc, engine_kv_format
                )
            ),
            "is_mla": lmcache_native.is_mla(engine_kv_format),
            "engine_kv_format": engine_kv_format.name,
            "engine_kv_shape": get_engine_kv_shape_description(engine_kv_format),
            "attention_backend": get_attention_backend(engine_kv_format),
        }

    def report_status(self) -> dict:
        """Return this context's KV cache layout metadata."""
        manager = self.kv_layer_groups_manager
        kernel_groups = manager.kernel_groups
        group_map = self._build_group_report_map()

        group_reports = [
            self._build_single_group_report(kernel_group_idx, group, group_map)
            for kernel_group_idx, group in enumerate(kernel_groups)
        ]

        return {
            "num_layers": self.num_layers,
            "num_blocks": self.num_blocks,
            "cache_size_per_token": self.cache_size_per_token(),
            "kernel_groups": group_reports,
        }

    def _block_ids_buffer_for(self, for_retrieve: bool) -> torch.Tensor:
        """Return the device block-ID buffer for store or retrieve."""
        if not for_retrieve or not self.has_separate_retrieve_stream:
            return self.block_ids_buffer_
        if self._retrieve_block_ids_buffer is None:
            self._retrieve_block_ids_buffer = torch.empty_like(self.block_ids_buffer_)
        return self._retrieve_block_ids_buffer


class DeviceStagingCacheContext(BaseCacheContext):
    """Base for IPC-backed device contexts with a stream-registered staging buffer.

    Shared by backends (e.g. NPU, MUSA) that own ``stream_``, ``_temp_buffer``,
    and ``_ipc_wrappers``, leaving ``BaseCacheContext`` and other backends
    (CUDA, GCU, CPU) untouched.
    """

    _buffer_registration: BufferRegistration | None = None
    _ipc_wrappers: tuple[object, ...] = ()
    stream_: Any
    _temp_buffer: Any

    def register_staging_buffer(self, registration: BufferRegistration) -> None:
        """Register the full staging buffer on the context's transfer stream.

        Args:
            registration: External registration, retained after success until
                ``close``. Call once after construction and before transfers.

        Raises:
            RuntimeError: If registration fails; the adapter must roll back.
        """
        # First Party
        from lmcache import torch_dev

        with torch_dev.stream(self.stream_):
            registration.register(self._temp_buffer.buffer)
        self._buffer_registration = registration

    def close(self) -> None:
        """Synchronize transfers, drop any staging registration, and close IPC.

        A failed registration is not deregistered. IPC owners are released
        even when synchronization or deregistration fails. Attached DMA
        contexts are closed first, including when this returns early.
        """
        # First Party
        from lmcache import torch_dev

        # Before the early return: a context can own DMA contexts with no
        # wrappers and no staging registration. Constructor failures call
        # close() before _initialize sets stream_ / _temp_buffer / kv_caches_.
        self.close_dma_contexts()
        stream = getattr(self, "stream_", None)
        temp_buffer = getattr(self, "_temp_buffer", None)
        wrappers = self._ipc_wrappers
        if not wrappers and self._buffer_registration is None:
            return
        try:
            synchronize = getattr(stream, "synchronize", None)
            if callable(synchronize):
                synchronize()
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
            try:
                for wrapper in wrappers:
                    close = getattr(wrapper, "close", None)
                    if callable(close):
                        close()
            finally:
                self._ipc_wrappers = ()

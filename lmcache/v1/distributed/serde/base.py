# SPDX-License-Identifier: Apache-2.0
"""
Serde interfaces for the distributed (multiprocess) storage controllers.

Two layers:
1. **Sync interface** (Serializer / Deserializer): user implements these.
   Pure transform logic, no threading or eventfds.
2. **Async interface** (SerdeProcessor): controllers consume this.
   Provides non-blocking submit/query/eventfd pattern matching L2 adapters.

Use ``AsyncSerdeProcessor`` to wrap sync implementations into the async
interface automatically.
"""

# Standard
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import abc

# First Party
from lmcache.v1.common.attn_window import GroupKind
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.memory_management import MemoryObj

SerdeTaskId = int

ObjectGroupKindResolver = Callable[[ObjectKey], GroupKind | None]
"""Maps an object key to its object group's declared kind
(``AttnWindowDesc.group_kinds``), or ``None`` when its registration is
unknown. The result depends only on the key's ``model_name``, ``kv_rank``
(which packs the world size) and ``object_group_id``."""


@dataclass
class SerdeConfig:
    """Per-adapter serde configuration.

    Mirrors the role of ``EvictionConfig``: parsed from the ``"serde"``
    JSON sub-dict on an L2 adapter spec, then handed to the serde factory
    to build a SerdeProcessor.

    Attributes:
        type: Registered serde type name (e.g. ``"fp8"``).
        kwargs: Type-specific keyword args forwarded to the factory.
    """

    type: str
    kwargs: dict[str, object] = field(default_factory=dict)


# ============================================================================
# Sync interface (user-facing)
# ============================================================================


class Serializer(abc.ABC):
    """Sync serializer — users implement this.

    Defines the pure transform from KV-shaped data to serialized bytes.
    """

    requires_object_group_kind: bool = False
    """Whether the encoding depends on the object group's kind (see
    :meth:`set_object_group_kind_resolver`). Codecs that set it make the L2
    wrapper resolve every key's kind at task submission, and fail tasks of
    models that are no longer registered; content-agnostic codecs leave it
    ``False`` and keep accepting such tasks."""

    @abc.abstractmethod
    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        """Serialize src KV data into dst byte buffer (in-place).

        Args:
            src: Source MemoryObj containing KV-shaped data (read-locked).
            dst: Destination MemoryObj byte buffer (write-locked).
                 Must have capacity >= estimate_serialized_size().
            key: Object key for this src/dst pair. Content-agnostic
                 serdes ignore it.

        Returns:
            The actual number of bytes written to dst.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return the byte size to allocate for the serialized temp buffer.

        Called BEFORE serialization to allocate the temp buffer. The
        returned value must be an upper bound on the actual serialized
        output — include any safety margin here (e.g., 1.5x for
        compressors whose output may occasionally exceed the estimate).

        Args:
            layout_desc: Memory layout of the source KV data.

        Returns:
            Number of bytes to allocate for the temp buffer.
        """
        raise NotImplementedError

    def estimate_serialized_size_for_key(
        self, layout_desc: MemoryLayoutDesc, key: ObjectKey
    ) -> int:
        """Return the temp-buffer size for one object of ``key``'s group.

        Codecs whose output size depends on the object group's kind (see
        :meth:`set_object_group_kind_resolver`) override this; the default
        ignores ``key``.

        Args:
            layout_desc: Memory layout of the source KV data.
            key: Object key the buffer is allocated for.

        Returns:
            Number of bytes to allocate for the temp buffer.
        """
        return self.estimate_serialized_size(layout_desc)

    def set_object_group_kind_resolver(self, resolver: ObjectGroupKindResolver) -> None:
        """Install the resolver that maps an object key to its group's kind.

        Codecs that treat recurrent state differently from attention KV
        override this; content-agnostic serdes ignore it.

        Args:
            resolver: Maps a key to its object group's kind.
        """
        return None


class Deserializer(abc.ABC):
    """Sync deserializer — users implement this.

    Defines the pure transform from serialized bytes to KV-shaped data.
    """

    requires_object_group_kind: bool = False
    """See :attr:`Serializer.requires_object_group_kind`."""

    @abc.abstractmethod
    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        """Deserialize src byte buffer into dst KV-shaped MemoryObj (in-place).

        Args:
            src: Source MemoryObj containing serialized bytes.
            dst: Destination MemoryObj with KV-shaped layout (write-locked).
            key: Object key for this src/dst pair. Content-agnostic
                 serdes ignore it.
        """
        raise NotImplementedError

    def set_object_group_kind_resolver(self, resolver: ObjectGroupKindResolver) -> None:
        """Install the resolver that maps an object key to its group's kind.

        See :meth:`Serializer.set_object_group_kind_resolver`.

        Args:
            resolver: Maps a key to its object group's kind.
        """
        return None


# ============================================================================
# Async interface (consumed by SerdeL2AdapterWrapper)
# ============================================================================


class SerdeProcessor(abc.ABC):
    """Async serde processor with eventfd-based completion notification.

    Provides non-blocking serialize / deserialize with the same
    ``submit → eventfd → query`` pattern as L2 adapters.

    The serialize and deserialize event fds are consumed by
    :class:`lmcache.v1.distributed.l2_adapters.serde_wrapper.SerdeL2AdapterWrapper`'s
    internal thread, which chains serialize → inner.store on the store
    path and inner.load → deserialize on the load path so controllers
    see a plain L2 adapter. The two fds must be distinct file
    descriptors so the wrapper's poll loop can disambiguate completions.

    Users should NOT implement this directly. Instead, implement
    ``Serializer`` / ``Deserializer`` and wrap with ``AsyncSerdeProcessor``.
    """

    # ----- Event fds -----

    @abc.abstractmethod
    def get_serialize_event_fd(self) -> int:
        """Event fd signaled when serialize tasks complete.

        Must be distinct from the deserialize event fd.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_deserialize_event_fd(self) -> int:
        """Event fd signaled when deserialize tasks complete.

        Must be distinct from the serialize event fd.
        """
        raise NotImplementedError

    # ----- Serialize (store controller: L1 KV -> temp bytes) -----

    @abc.abstractmethod
    def submit_serialize(
        self,
        src_objs: list[MemoryObj],
        dst_objs: list[MemoryObj],
        keys: list[ObjectKey],
    ) -> SerdeTaskId:
        """Submit a batch serialization task.

        Args:
            src_objs: Source KV-shaped MemoryObjs (read-locked).
            dst_objs: Destination byte-buffer MemoryObjs (write-locked).
            keys: Object keys positionally aligned with src_objs/dst_objs.
                Content-agnostic serdes ignore them.

        Returns:
            Task ID for querying completion.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def query_serialize_result(self, task_id: SerdeTaskId) -> bool | None:
        """Query serialization task completion.

        Returns True on success, False on failure, None if still pending.
        Non-idempotent: only returns a non-None value once per task.
        """
        raise NotImplementedError

    # ----- Deserialize (prefetch controller: temp bytes -> L1 KV) -----

    @abc.abstractmethod
    def submit_deserialize(
        self,
        src_objs: list[MemoryObj],
        dst_objs: list[MemoryObj],
        keys: list[ObjectKey],
    ) -> SerdeTaskId:
        """Submit a batch deserialization task.

        Args:
            src_objs: Source byte-buffer MemoryObjs (filled by L2 load).
            dst_objs: Destination KV-shaped MemoryObjs (write-locked).
            keys: Object keys positionally aligned with src_objs/dst_objs.
                Content-agnostic serdes ignore them.

        Returns:
            Task ID for querying completion.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def query_deserialize_result(self, task_id: SerdeTaskId) -> bool | None:
        """Query deserialization task completion.

        Returns True on success, False on failure, None if still pending.
        Non-idempotent: only returns a non-None value once per task.
        """
        raise NotImplementedError

    # ----- Size estimation -----

    @abc.abstractmethod
    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return the byte size to allocate for the serialized temp buffer.

        The returned value is used directly as the buffer size — include
        any safety margin. See :meth:`Serializer.estimate_serialized_size`.
        """
        raise NotImplementedError

    def estimate_serialized_size_for_keys(
        self, layout_desc: MemoryLayoutDesc, keys: Sequence[ObjectKey]
    ) -> int:
        """Return one temp-buffer size that fits every object in ``keys``.

        The default ignores ``keys``; processors whose codecs size by object
        group kind override it.

        Args:
            layout_desc: Memory layout shared by the objects of ``keys``.
            keys: Object keys the buffers are allocated for.

        Returns:
            Number of bytes to allocate per temp buffer.
        """
        return self.estimate_serialized_size(layout_desc)

    @property
    def requires_object_group_kind(self) -> bool:
        """Whether this processor's codecs need each key's object group kind.

        When ``True``, :class:`SerdeL2AdapterWrapper` resolves the kinds at
        task submission, installs them through
        :meth:`set_object_group_kind_resolver`, and fails tasks whose kind is
        unknown. When ``False`` (the default) kinds are never resolved, so
        tasks of an unregistered model still run. See
        :attr:`Serializer.requires_object_group_kind`.
        """
        return False

    def set_object_group_kind_resolver(self, resolver: ObjectGroupKindResolver) -> None:
        """Install the resolver that maps an object key to its group's kind.

        See :meth:`Serializer.set_object_group_kind_resolver`. The default
        ignores it.

        Args:
            resolver: Maps a key to its object group's kind.
        """
        return None

    # ----- Lifecycle -----

    @abc.abstractmethod
    def close(self) -> None:
        """Release resources (event fds, threads, etc.)."""
        raise NotImplementedError

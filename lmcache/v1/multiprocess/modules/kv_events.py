# SPDX-License-Identifier: Apache-2.0
"""CPU KV-event subscriptions and replay for the MP server."""

# Standard
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
import threading
import time

# First Party
from lmcache.v1.common.custom_types import (
    KV_EVENT_KIND_REMOVED,
    KV_EVENT_KIND_STORED,
    KV_EVENT_MEDIUM_CPU,
    EventBinding,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventRecord,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE
from lmcache.v1.distributed.api import ObjectKey, get_kv_worker_ids
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.kv_event_store import (
    PreparedStoreBindings,
    StoreBindingRegistration,
    release_store_bindings,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.transport.errors import InvalidRequestError
from lmcache.v1.transport.futures import MessagingStream

_KIND_LOST = "lost"
_TOKEN_BINDING_CACHE_SIZE = 65536
_ChunkKey = tuple[str, int, str, tuple[tuple[str, str], ...], bytes]


def _chunk_key(key: ObjectKey) -> _ChunkKey:
    """Scope content by model, world, salt and identity tags, across rank/group."""
    return (
        key.model_name,
        ObjectKey.WorldSizeFromKVRank(key.kv_rank),
        key.cache_salt,
        tuple(key.identity.tags.items()),
        key.chunk_hash,
    )


@dataclass
class _BoundChunk:
    registration: StoreBindingRegistration
    binding: EventBinding
    token_bytes: bytes
    pending: set[str] = field(default_factory=set)


class CommittedKVResidency:
    """Project committed L1 copies onto complete chunks.

    The owning KVEventModule serializes every call under its event lock.
    Owners are retained only while their ObjectKey has a readable copy.

    Args:
        layouts: Registered geometry supplying object groups and their TP/DCP
            shard replication; ObjectKey supplies the KV world size.
    """

    def __init__(self, layouts: LayoutDescRegistry) -> None:
        self._layouts = layouts
        self._owners: dict[_ChunkKey, dict[ObjectKey, set[str]]] = {}

    def commit(self, key: ObjectKey, l1_tag: str) -> None:
        """Record a completed readable copy; duplicate notifications are idempotent.

        Args:
            key: The committed object, including rank, group, salt and identity tags.
            l1_tag: The L1 manager that completed the write.
        """
        objects = self._owners.setdefault(_chunk_key(key), {})
        objects.setdefault(key, set()).add(l1_tag)

    def evict(self, key: ObjectKey, l1_tag: str) -> None:
        """Forget one L1 copy, removing owner state when its final copy is gone.

        Args:
            key: The object removed from L1.
            l1_tag: The L1 manager that removed it. Unknown copies are ignored.
        """
        chunk = _chunk_key(key)
        objects = self._owners.get(chunk)
        if objects is None:
            return
        owners = objects.get(key)
        if owners is not None:
            owners.discard(l1_tag)
            if not owners:
                del objects[key]
                if not objects:
                    del self._owners[chunk]

    def has_objects(self, chunk: _ChunkKey) -> bool:
        """Return whether any rank/group of this chunk still has an L1 owner."""
        return chunk in self._owners

    def is_committed(self, key: ObjectKey) -> bool:
        """Return whether every distinct registered group shard has an L1 copy.

        Args:
            key: Any object identifying the chunk's model, world, salt, tags and hash.

        Returns:
            False for missing or empty registered geometry, or an
            incomplete chunk. TP replicas require one object per DCP shard.
            Different L1 tags may supply different required objects.
        """
        world_size = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
        geometry = self._layouts.find_group_shard_geometry(key.model_name, world_size)
        if not world_size or geometry is None:
            return False
        objects = self._owners.get(_chunk_key(key))
        if not objects:
            return False
        groups, replication = geometry
        return all(
            ObjectKey(
                identity=key.identity,
                kv_rank=ObjectKey.ComputeKVRank(world_size, rank, world_size, rank),
                object_group_id=group,
            )
            in objects
            for group in groups
            for rank in get_kv_worker_ids(
                world_size,
                replication.tp_replicas(group),
                replication.dcp_shards(group),
            )
        )

    def clear(self) -> None:
        """Discard all ownership after event loss makes the projection unreliable."""
        self._owners.clear()


class KVEventModule(DiscoverableModule, InstanceLivenessTarget):
    """Own CPU event records, token bindings, and event subscriptions.

    Args:
        ctx: Shared engine context providing the event bus.
        kv_event_log_size: Records retained for replay; zero disables the channel.

    Raises:
        ValueError: If kv_event_log_size is negative.

    The existing management reaper refreshes and expires subscriptions through
    InstanceLivenessTarget. Subscription expiry does not reap transfer state.
    """

    module_name = "kv_events"
    # Build after both transfer classes so reverse close order stops event
    # subscriptions before any enabled transfer module releases its state.
    module_dependencies = (
        LMCacheDrivenTransferModule,
        EngineDrivenTransferModule,
    )

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the event channel; a disabled channel still serves subscribers."""
        module = cls(
            build_ctx.engine_context,
            kv_event_log_size=build_ctx.mp_config.kv_event_log_size,
        )
        if module.enabled:
            for dependency in build_ctx.built:
                if isinstance(dependency, LMCacheDrivenTransferModule):
                    dependency.prepare_store_events = module.prepare_store
                    dependency.retire_store_bindings = module.retire_store_bindings
        return module

    def __init__(
        self,
        ctx: MPCacheServerContext,
        kv_event_log_size: int = MPServerConfig.kv_event_log_size,
    ) -> None:
        if kv_event_log_size < 0:
            raise ValueError(
                f"kv_event_log_size must be >= 0 (got {kv_event_log_size})"
            )
        self._ctx = ctx
        self._kv_events_enabled = kv_event_log_size > 0 and bool(
            self._ctx.event_bus.enabled
        )
        self._kv_event_log: deque[KVEventRecord] = deque(maxlen=kv_event_log_size)
        self._kv_event_lock = threading.Condition()
        self._kv_event_streams: dict[
            int, tuple[MessagingStream[KVEventBatch], float]
        ] = {}
        self._kv_event_incarnation = time.time_ns()
        self._kv_event_next_seq = 1
        self._kv_event_dropped = self._kv_event_lost_markers = 0
        self._discard_until_drain = 0
        self._kv_event_unbound_stores = 0
        self._kv_event_bindings: OrderedDict[
            bytes, tuple[tuple[int, ...], bytes | None]
        ] = OrderedDict()
        self._residency = CommittedKVResidency(ctx.layout_desc_registry)
        self._announced: dict[_ChunkKey, int] = {}
        self._bound: dict[_ChunkKey, _BoundChunk] = {}
        self._pending_stores: dict[
            str, tuple[StoreBindingRegistration, tuple[_ChunkKey, ...]]
        ] = {}
        if not self._kv_events_enabled:
            return
        self._ctx.event_bus.subscribe_drops(self._record_kv_event_loss)
        for event_type in (
            EventType.MP_TOKENS,
            EventType.MP_STORE_BINDINGS_RELEASED,
            EventType.L1_WRITE_FINISHED,
            EventType.L1_WRITE_FINISHED_AND_READ_RESERVED,
            EventType.L1_KEYS_EVICTED,
        ):
            self._ctx.event_bus.subscribe(event_type, self._record_kv_event)
        register_gauge(
            "lmcache.kv_events",
            "lmcache_mp.kv_events.log_depth",
            "Cache-event records retained for subscribers and reconnects.",
            lambda: len(self._kv_event_log),
        )

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context."""
        return self._ctx

    @property
    def enabled(self) -> bool:
        """Whether the server records events and can advertise the channel."""
        return self._kv_events_enabled

    def report_status(self) -> dict:
        """Return a consistent snapshot under the existing kv_events status key."""
        with self._kv_event_lock:
            return {
                "kv_events": {
                    "enabled": self._kv_events_enabled,
                    "incarnation": self._kv_event_incarnation,
                    "log_depth": len(self._kv_event_log),
                    "log_capacity": self._kv_event_log.maxlen,
                    "next_seq": self._kv_event_next_seq,
                    "lost_markers": self._kv_event_lost_markers,
                    "unbound_stores": self._kv_event_unbound_stores,
                    "subscribers": len(self._kv_event_streams),
                }
            }

    def close(self) -> None:
        """Close all subscriptions and wake their readers."""
        with self._kv_event_lock:
            self._pending_stores.clear()
            self._bound.clear()
            for stream, _ in list(self._kv_event_streams.values()):
                stream.close()

    def touch_instance(self, instance_id: int) -> None:
        """Refresh an existing subscription's last-seen time on its owner's PING."""
        with self._kv_event_lock:
            if instance_id in self._kv_event_streams:
                stream, _ = self._kv_event_streams[instance_id]
                self._kv_event_streams[instance_id] = (stream, time.monotonic())

    def reap_stale_instances(
        self, reap_timeout_s: float, registration_grace_s: float
    ) -> list[int]:
        """Close subscriptions silent for reap_timeout_s seconds; zero disables it.

        Return no worker IDs: subscription expiry must not reap cache registrations.
        Transfer modules own registration_grace_s and worker-registration expiry.
        """
        if reap_timeout_s > 0:
            with self._kv_event_lock:
                now = time.monotonic()
                for stream, seen in list(self._kv_event_streams.values()):
                    if now - seen > reap_timeout_s:
                        stream.close()
        return []

    def drop_instance_state(self, instance_id: int) -> None:
        """Close the subscription when a transfer module reaps instance_id."""
        with self._kv_event_lock:
            current = self._kv_event_streams.get(instance_id)
            if current is not None:
                current[0].close()

    @request_handler()
    def subscribe_kv_events(
        self, instance_id: int, model_name: str, cursor: int, max_events: int
    ) -> MessagingStream[KVEventBatch]:
        """Subscribe to CPU changes, replaying records after cursor.

        Sends an initial status batch, then waits for matching events or loss.
        Each instance identity owns at most one subscription. Closing it or
        expiring its liveness wakes its reader. Raises ValueError for invalid
        cursor/page size. Slow subscribers share the bounded replay log.
        """
        if cursor < 0 or not 0 < max_events <= 1024:
            raise ValueError("cursor must be >= 0 and max_events must be in [1, 1024]")
        first = True

        def read(closed: threading.Event) -> KVEventBatch:
            nonlocal cursor, first
            with self._kv_event_lock:
                while not closed.is_set():
                    batch = self.read_kv_events(model_name, cursor, max_events)
                    cursor = batch.next_cursor
                    if not first and not batch.enabled:
                        raise StopIteration
                    if first or batch.events or batch.lost or not batch.enabled:
                        first = False
                        return batch
                    self._kv_event_lock.wait()
            raise StopIteration

        def cancel() -> None:
            with self._kv_event_lock:
                current = self._kv_event_streams.get(instance_id)
                if current is not None and current[0] is stream:
                    del self._kv_event_streams[instance_id]
                self._kv_event_lock.notify_all()

        stream = MessagingStream(read, cancel)
        with self._kv_event_lock:
            previous = self._kv_event_streams.get(instance_id)
            if previous is not None:
                previous[0].close()
            self._kv_event_streams[instance_id] = (stream, time.monotonic())
        return stream

    def read_kv_events(
        self, model_name: str, cursor: int, max_events: int
    ) -> KVEventBatch:
        """Read up to max_events records for model_name after cursor.

        Returns a restart/loss marker and the next cursor in KVEventBatch.
        Raises ValueError for a negative cursor or nonpositive page size.
        Disabled channels return enabled=False and no events.
        """
        if cursor < 0 or max_events <= 0:
            raise ValueError("cursor must be >= 0 and max_events must be positive")
        with self._kv_event_lock:
            records: list[KVEventRecord] = []
            next_cursor, lost = 0, False
            if self._kv_events_enabled:
                last = self._kv_event_next_seq - 1
                first = self._kv_event_log[0].seq if self._kv_event_log else last + 1
                lost = cursor + 1 < first or cursor > last
                next_cursor = min(cursor, last)
                for record in islice(
                    self._kv_event_log, max(0, cursor + 1 - first), None
                ):
                    next_cursor = record.seq
                    if record.kind == _KIND_LOST:
                        lost = True
                        records.clear()
                    elif record.model_name == model_name:
                        records.append(record)
                        if len(records) == max_events:
                            break
            return KVEventBatch(
                enabled=self._kv_events_enabled,
                incarnation=self._kv_event_incarnation,
                next_cursor=next_cursor,
                lost=lost,
                events=records,
            )

    @contextmanager
    def prepare_store(
        self,
        key: IPCCacheServerKey,
        registration: StoreBindingRegistration | None,
        num_object_groups: int,
        transfer: str,
    ) -> Iterator[PreparedStoreBindings]:
        """Validate native metadata before a STORE mutates its session or L1.

        Args:
            key: Worker STORE carrying native descriptors.
            registration: The worker cohort captured at STORE entry.
            num_object_groups: Number of registered storage object groups.
            transfer: Unique identifier used to retire this STORE's references.

        Yields:
            Resolved storage keys and a pending release, if descriptors were retained.
            The caller revalidates the worker before accepting the session update.

        Raises:
            InvalidRequestError: The request or descriptor conflicts with registration.
        """
        if (
            registration is None
            or key.worker_id is None
            or (key.model_name, key.world_size)
            != (registration.model_name, registration.world_size)
        ):
            raise InvalidRequestError(
                "native STORE context does not match registration"
            )
        admission = PreparedStoreBindings.from_key(
            self._ctx, key, list(range(num_object_groups))
        )
        if self.bind_store(
            key,
            admission.object_keys[0],
            registration,
            admission.hasher.chunk_size,
            transfer,
        ):
            admission.pending_transfer = transfer
        try:
            yield admission
        finally:
            release_store_bindings(self._ctx.event_bus, admission.pending_transfer)

    def bind_store(
        self,
        key: IPCCacheServerKey,
        objects: Sequence[ObjectKey],
        registration: StoreBindingRegistration | None,
        chunk_size: int,
        transfer: str,
    ) -> bool:
        """Reserve a descriptor per complete chunk until host completion.

        Args:
            key: STORE range, packed tokens and engine-native block identities.
            objects: Keys for the first object group, in STORE order.
            registration: Live worker cohort and its accepted profile.
            chunk_size: Number of tokens per complete storage chunk.
            transfer: Process-unique STORE key from next_transfer_key().

        Returns:
            True if this transfer owns a pending binding. During event loss
            recovery valid STOREs can proceed without native metadata.

        Raises:
            InvalidRequestError: The profile, range, chain or descriptors disagree.
                No binding is changed if any chunk is rejected.
        """
        if key.cache_salt:
            raise InvalidRequestError("native STORE bindings require an unsalted key")
        if (
            not key.event_bindings
            or registration is None
            or key.start % chunk_size
            or key.end * TOKEN_STRIDE > len(key.token_bytes)
            or not 0 <= key.start < key.end
            or len(objects) != len(key.event_bindings)
            or len(objects) != (key.end - key.start) // chunk_size
        ):
            raise InvalidRequestError(
                "native STORE binding profile or chunk range mismatch"
            )
        profile = registration.profile
        prepared: dict[_ChunkKey, tuple[EventBinding, bytes]] = {}
        parent = key.event_bindings[0].parent_block_hash
        if (key.start == 0) != (parent is None):
            raise InvalidRequestError(
                "native STORE binding has an invalid first parent"
            )
        for i, (obj, binding) in enumerate(
            zip(objects, key.event_bindings, strict=True)
        ):
            if (
                binding.profile != profile
                or binding.parent_block_hash != parent
                or len(binding.block_hashes) * profile.block_size != chunk_size
            ):
                raise InvalidRequestError(
                    "native STORE binding profile, block geometry or parent mismatch"
                )
            start = (key.start + i * chunk_size) * TOKEN_STRIDE
            packed = key.token_bytes[start : start + chunk_size * TOKEN_STRIDE]
            chunk = _chunk_key(obj)
            if chunk in prepared and prepared[chunk] != (binding, packed):
                raise InvalidRequestError(
                    "conflicting native STORE binding within request"
                )
            prepared[chunk] = binding, packed
            parent = binding.block_hashes[-1]
        with self._kv_event_lock:
            if not registration.active or self._recovering_from_loss():
                return False
            for chunk, (binding, packed) in prepared.items():
                old = self._bound.get(chunk)
                if (
                    old is not None
                    and old.registration is registration
                    and (old.binding != binding or old.token_bytes != packed)
                ):
                    raise InvalidRequestError("conflicting native STORE binding")
            for chunk, (binding, packed) in prepared.items():
                state = self._bound.get(chunk)
                if state is None or state.registration is not registration:
                    state = self._bound[chunk] = _BoundChunk(
                        registration, binding, packed
                    )
                state.pending.add(transfer)
            self._pending_stores[transfer] = registration, tuple(prepared)
            return True

    def retire_store_bindings(self, registration: StoreBindingRegistration) -> None:
        """Forget only the leaving cohort, including any outstanding releases."""
        with self._kv_event_lock:
            chunks = [
                k for k, s in self._bound.items() if s.registration is registration
            ]
            for chunk in chunks:
                del self._bound[chunk]
            transfers = [
                t
                for t, (owner, _) in self._pending_stores.items()
                if owner is registration
            ]
            for transfer in transfers:
                del self._pending_stores[transfer]

    def get_store_binding(self, key: ObjectKey) -> tuple[EventBinding, bytes] | None:
        """Return the retained descriptor and packed chunk tokens, or None."""
        with self._kv_event_lock:
            state = self._bound.get(_chunk_key(key))
            if state is not None and state.registration.active:
                return state.binding, state.token_bytes
            return None

    def _collect_binding(self, chunk: _ChunkKey) -> None:
        state = self._bound.get(chunk)
        if (
            state is not None
            and not state.pending
            and not self._residency.has_objects(chunk)
        ):
            del self._bound[chunk]

    def _append_kv_event(
        self,
        kind: str,
        model_name: str,
        hashes: list[bytes],
        parent: bytes | None = None,
        tokens: Sequence[int] = (),
    ) -> None:
        """Append a sequenced record while holding the event lock."""
        self._kv_event_log.append(
            KVEventRecord(
                seq=self._kv_event_next_seq,
                kind=kind,
                medium=KV_EVENT_MEDIUM_CPU,
                model_name=model_name,
                block_hashes=hashes,
                parent_block_hash=parent,
                token_ids=list(tokens),
            )
        )
        self._kv_event_next_seq += 1
        self._kv_event_lock.notify_all()

    def _record_kv_event_loss(self) -> None:
        """Wake subscribers even when the final eviction was dropped."""
        with self._kv_event_lock:
            bus = self._ctx.event_bus
            dropped = bus.dropped_events_count()
            if dropped <= self._kv_event_dropped:
                # New bindings can arrive before a repeated drop notification.
                return
            self._kv_event_dropped = dropped
            self._kv_event_lost_markers += 1
            self._residency.clear()
            self._bound.clear()
            self._pending_stores.clear()
            self._announced.clear()
            self._append_kv_event(_KIND_LOST, "", [])
            self._discard_until_drain = (
                bus.completed_drains() + 1 if bus.queue_depth() else 0
            )

    def _recovering_from_loss(self) -> bool:
        """Check the drain thread's empty boundary while holding the event lock."""
        bus = self._ctx.event_bus
        if self._discard_until_drain:
            if bus.completed_drains() < self._discard_until_drain:
                return True
            self._discard_until_drain = 0
        return bus.dropped_events_count() > self._kv_event_dropped

    def _record_kv_event(self, event: Event) -> None:
        """Translate bus events to ordered records; token bindings precede writes."""
        with self._kv_event_lock:
            if self._recovering_from_loss():
                self._record_kv_event_loss()
                return
            if event.event_type == EventType.MP_STORE_BINDINGS_RELEASED:
                transfer = event.metadata["transfer_key"]
                pending = self._pending_stores.pop(transfer, None)
                if pending is not None:
                    registration, retained_chunks = pending
                    for chunk in retained_chunks:
                        state = self._bound.get(chunk)
                        if state is not None and state.registration is registration:
                            state.pending.remove(transfer)
                            self._collect_binding(chunk)
                return
            if event.event_type == EventType.MP_TOKENS:
                for chunk_hash, tokens, parent in zip(
                    event.metadata["chunk_hashes"],
                    event.metadata["token_chunks"],
                    event.metadata["parent_hashes"],
                    strict=True,
                ):
                    self._kv_event_bindings[chunk_hash] = (tuple(tokens), parent)
                    self._kv_event_bindings.move_to_end(chunk_hash)
                if len(self._kv_event_bindings) > _TOKEN_BINDING_CACHE_SIZE:
                    while len(self._kv_event_bindings) > _TOKEN_BINDING_CACHE_SIZE // 2:
                        self._kv_event_bindings.popitem(last=False)
                return
            keys: list[ObjectKey] = event.metadata["keys"]
            l1_tag: str = event.metadata["l1_tag"]
            evicted = event.event_type == EventType.L1_KEYS_EVICTED
            chunks: dict[_ChunkKey, ObjectKey] = {}
            for key in keys:
                if evicted:
                    self._residency.evict(key, l1_tag)
                else:
                    self._residency.commit(key, l1_tag)
                chunks[_chunk_key(key)] = key
            for chunk, key in chunks.items():
                if evicted and self._bound:
                    self._collect_binding(chunk)
                announced = self._announced.get(chunk)
                if not self._residency.is_committed(key):
                    if announced is not None:
                        del self._announced[chunk]
                        self._append_kv_event(
                            KV_EVENT_KIND_REMOVED, key.model_name, [key.chunk_hash]
                        )
                    continue
                if evicted:
                    continue
                # Refresh aged-out records on a new commit so replay can recover.
                if announced is not None and announced >= self._kv_event_log[0].seq:
                    continue
                binding = self._kv_event_bindings.get(key.chunk_hash)
                if binding is None:
                    self._kv_event_unbound_stores += 1
                    continue
                tokens, parent = binding
                self._announced[chunk] = self._kv_event_next_seq
                self._append_kv_event(
                    KV_EVENT_KIND_STORED,
                    key.model_name,
                    [key.chunk_hash],
                    parent,
                    tokens,
                )

# SPDX-License-Identifier: Apache-2.0
"""In-memory state machine of one shared region.

``RegionState`` holds the whole of the orchestrator's logic; the gRPC servicer
only converts messages and maps errors.
"""

# Standard
from collections import OrderedDict
from dataclasses import dataclass, field
from time import monotonic
import enum
import math
import secrets
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.memory_orchestrator.api import (
    MAX_UINT64,
    VISIBILITY_MODES,
    CloseResult,
    DeleteStatus,
    Envelope,
    ExtentHandle,
    ReadGrantResult,
    ReadRequest,
    ReadStatus,
    RegionContract,
    RegionUsage,
    RegisterResult,
    TokenStatus,
    WireLayout,
    WireObjectKey,
    WriteGrantResult,
    WriteRequest,
    WriteStatus,
)

logger = init_logger(__name__)

_INVALID_ARGUMENT = "INVALID_ARGUMENT"
_FAILED_PRECONDITION = "FAILED_PRECONDITION"
_RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"

_TOKEN_BYTES = 16
_GENERATION = 1
_MAX_READER_COUNT = 1024
_COMPLETED_TOKENS_PER_CLIENT = 65536


def _round_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of the power-of-two ``alignment``."""
    return (value + alignment - 1) & ~(alignment - 1)


class StateError(Exception):
    """A batch-level failure; the call that raised it changed no state.

    Attributes:
        code: Name of the gRPC status code the servicer replies with:
            ``INVALID_ARGUMENT``, ``FAILED_PRECONDITION`` or
            ``RESOURCE_EXHAUSTED``.
        message: Description sent to the client.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class _ObjectState(enum.Enum):
    WRITING = enum.auto()
    VALID = enum.auto()


class _TokenOp(enum.Enum):
    """The call that completes a token; a token completes under one call."""

    FINISH_WRITE = enum.auto()
    ABORT_WRITE = enum.auto()
    FINISH_READ = enum.auto()


@dataclass
class _ObjectRecord:
    """A WRITING or VALID object; CONSUMED objects have no record."""

    state: _ObjectState
    handle: ExtentHandle
    payload_bytes: int
    layout: WireLayout
    writer_id: str
    write_token: bytes
    write_deadline: float  # Monotonic deadline; ignored once VALID.


@dataclass
class _LeaseRecord:
    """A live read lease: the object it was issued for and its expiry."""

    key: WireObjectKey
    deadline: float | None  # None when read lease TTL is disabled.


@dataclass
class _ClientRecord:
    """The registered incarnation of one client_id and what it holds."""

    incarnation: int
    register_result: RegisterResult
    # Live write token -> key of the WRITING object it may finish or abort.
    writes: dict[bytes, WireObjectKey] = field(default_factory=dict)
    # Live read lease -> its record; expired leases are removed lazily.
    leases: dict[bytes, _LeaseRecord] = field(default_factory=dict)
    # Completed tokens and the call that completed each, oldest first, so a
    # repeated call is answered OK again. Bounded to the newest 65536.
    completed: OrderedDict[bytes, _TokenOp] = field(default_factory=OrderedDict)


class RegionState:
    """Allocation and readiness authority for one shared region.

    Tracks the region's objects, extents, write tokens and read leases, and the
    registered incarnation of every client. Every method is atomic under one
    lock. A method that raises ``StateError`` changed no state; per-entry and
    per-token outcomes are returned in request order and never fail a batch.

    A region constructed with ``reset_required=True`` refuses every client
    call; only ``contract()``, ``usage()`` and ``registered_clients()`` work.

    Args:
        region_id: Name of the region; requests naming another are refused.
        capacity_bytes: Bytes that may be allocated; a positive multiple of
            ``alignment_bytes``.
        alignment_bytes: Extent alignment; a power of two.
        layout_fingerprint: Layout every registering client must present.
        visibility_mode: One of ``VISIBILITY_MODES``; every client must use it.
        max_batch_entries: Most entries or tokens one call may carry.
        region_epoch: Nonzero 64-bit epoch clients present after registering.
        reset_required: Whether the orchestrator restarted uncleanly and must
            refuse every client call.
        write_ttl_seconds: Positive, finite lifetime of a write reservation.
            Expiry is checked on key and write-token access; expired tokens
            become stale and their extents remain consumed.
        read_lease_ttl_seconds: Nonnegative, finite lifetime of a read lease.
            Zero (the default) disables expiry. Expiry is checked on state
            access; an expired lease becomes stale and stops counting toward
            ``usage().read_leases``, without reclaiming its extent.

    Raises:
        ValueError: An argument violates the constraints above.
    """

    def __init__(
        self,
        region_id: str,
        capacity_bytes: int,
        alignment_bytes: int,
        layout_fingerprint: bytes,
        visibility_mode: str,
        max_batch_entries: int,
        *,
        region_epoch: int,
        reset_required: bool,
        write_ttl_seconds: float = 600.0,
        read_lease_ttl_seconds: float = 0.0,
    ) -> None:
        if alignment_bytes <= 0 or alignment_bytes & (alignment_bytes - 1):
            raise ValueError(
                f"alignment_bytes must be a power of two: {alignment_bytes}"
            )
        if capacity_bytes <= 0 or capacity_bytes % alignment_bytes:
            raise ValueError(
                f"capacity_bytes must be a positive multiple of {alignment_bytes}: "
                f"{capacity_bytes}"
            )
        if visibility_mode not in VISIBILITY_MODES:
            raise ValueError(f"visibility_mode must be one of {VISIBILITY_MODES}")
        if max_batch_entries < 1:
            raise ValueError(f"max_batch_entries must be >= 1: {max_batch_entries}")
        if not 0 < region_epoch <= MAX_UINT64:
            raise ValueError(f"region_epoch must be a nonzero uint64: {region_epoch}")
        if not (write_ttl_seconds > 0 and math.isfinite(write_ttl_seconds)):
            raise ValueError("write_ttl_seconds must be positive and finite")
        if not (read_lease_ttl_seconds >= 0 and math.isfinite(read_lease_ttl_seconds)):
            raise ValueError("read_lease_ttl_seconds must be nonnegative and finite")
        self._contract = RegionContract(
            region_id=region_id,
            region_epoch=region_epoch,
            capacity_bytes=capacity_bytes,
            alignment_bytes=alignment_bytes,
            layout_fingerprint=layout_fingerprint,
            visibility_mode=visibility_mode,
            max_batch_entries=max_batch_entries,
            reset_required=reset_required,
        )
        self._lock = threading.Lock()
        self._write_ttl_seconds = write_ttl_seconds
        self._read_lease_ttl_seconds = read_lease_ttl_seconds
        # Guarded by self._lock: WRITING and VALID objects (a CONSUMED object
        # leaves the index), client_id -> registered incarnation, the bump
        # pointer that never decreases, the VALID bytes and CONSUMED count.
        self._objects: dict[WireObjectKey, _ObjectRecord] = {}
        self._clients: dict[str, _ClientRecord] = {}
        self._allocated_bytes = 0
        self._valid_bytes = 0
        self._consumed_count = 0

    def contract(self) -> RegionContract:
        """Return the immutable region contract, including ``reset_required``."""
        return self._contract

    def _expire_leases_locked(self) -> None:
        """Drop expired read leases; caller holds ``self._lock``."""
        if self._read_lease_ttl_seconds <= 0:
            return
        now = monotonic()
        for client in self._clients.values():
            expired = [
                token
                for token, lease in client.leases.items()
                if lease.deadline is not None and lease.deadline <= now
            ]
            for token in expired:
                del client.leases[token]

    def usage(self) -> RegionUsage:
        """Return counters; expired writes and read leases are processed lazily."""
        with self._lock:
            self._expire_leases_locked()
            clients = self._clients.values()
            writing = sum(len(client.writes) for client in clients)
            return RegionUsage(
                capacity_bytes=self._contract.capacity_bytes,
                allocated_bytes=self._allocated_bytes,
                valid_bytes=self._valid_bytes,
                writing=writing,
                valid=len(self._objects) - writing,
                consumed=self._consumed_count,
                read_leases=sum(len(client.leases) for client in clients),
                clients=len(self._clients),
            )

    def registered_clients(self) -> int:
        """Return the number of registered client incarnations."""
        with self._lock:
            return len(self._clients)

    def check_client(self, env: Envelope) -> None:
        """Validate ``env`` the way every client call does.

        Raises:
            StateError: ``FAILED_PRECONDITION`` for a wrong region, a region
                that needs a reset, a stale epoch or an unregistered client
                incarnation.
        """
        with self._lock:
            self._registered_client(env)

    def register_client(
        self,
        env: Envelope,
        layout_fingerprint: bytes,
        mapped_bytes: int,
        visibility_mode: str,
    ) -> RegisterResult:
        """Register a client incarnation, retiring an older one.

        Registering the registered incarnation again returns its original
        result and changes nothing. A new incarnation of a known client_id
        first retires the old one: its WRITING objects become CONSUMED, its
        leases are released and all its tokens become stale.

        Args:
            env: Envelope naming the region, its epoch and the incarnation.
            layout_fingerprint: The client's layout; must equal the region's.
            mapped_bytes: Bytes of the region the client maps; at least the
                region capacity.
            visibility_mode: The client's mode; must equal the region's.

        Returns:
            The region epoch for later envelopes and what was retired.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``, or for
                a client that does not match the region.
        """
        with self._lock:
            self._check_region(env)
            contract = self._contract
            for what, client_value, region_value in (
                ("layout fingerprint", layout_fingerprint, contract.layout_fingerprint),
                ("visibility mode", visibility_mode, contract.visibility_mode),
            ):
                if client_value != region_value:
                    raise StateError(
                        _FAILED_PRECONDITION,
                        f"{what} mismatch: region uses {region_value!r}, client "
                        f"uses {client_value!r}",
                    )
            if mapped_bytes < contract.capacity_bytes:
                raise StateError(
                    _FAILED_PRECONDITION,
                    f"client maps {mapped_bytes} bytes, less than the region "
                    f"capacity of {contract.capacity_bytes} bytes",
                )
            previous = self._clients.get(env.client_id)
            if previous is not None and previous.incarnation == env.client_incarnation:
                return previous.register_result
            self._expire_leases_locked()
            retired_writes = released_leases = 0
            if previous is not None:
                retired_writes, released_leases = self._retire(previous)
                logger.warning(
                    "Client %s registered incarnation %d; retired incarnation "
                    "%d: %d writes consumed, %d leases released",
                    env.client_id,
                    env.client_incarnation,
                    previous.incarnation,
                    retired_writes,
                    released_leases,
                )
            result = RegisterResult(
                region_epoch=contract.region_epoch,
                retired_writes=retired_writes,
                released_leases=released_leases,
            )
            self._clients[env.client_id] = _ClientRecord(env.client_incarnation, result)
            logger.info(
                "Registered client %s incarnation %d",
                env.client_id,
                env.client_incarnation,
            )
            return result

    def reserve_write(
        self, env: Envelope, entries: list[WriteRequest]
    ) -> list[WriteGrantResult]:
        """Reserve extents for new objects.

        A VALID key yields ``EXISTS_VALID`` and a WRITING key ``BUSY_WRITING``;
        neither allocates, and a competing writer never learns the handle or
        token. The absent keys are allocated as one set: if their aligned
        sizes do not all fit, every absent entry gets ``OUT_OF_SPACE`` and
        nothing is allocated. Otherwise each is ``WRITE_GRANTED`` with a fresh
        token and becomes a WRITING object owned by this client incarnation.
        An expired WRITING record is consumed before checking the key; a new
        reservation always uses a fresh extent and does not renew the old token.
        Live keys must match the recorded shapes, dtypes and payload size;
        a mismatch rejects the whole batch without changing state.

        Args:
            env: Envelope of a registered client incarnation.
            entries: Objects to reserve; distinct keys, ``payload_bytes > 0``,
                and a layout with at least one shape and one dtype per shape.

        Returns:
            One result per entry, in request order.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``,
                ``RESOURCE_EXHAUSTED`` above ``max_batch_entries``,
                ``INVALID_ARGUMENT`` for an invalid entry.
        """
        with self._lock:
            client = self._registered_client(env)
            self._check_batch_size(len(entries))
            seen: set[WireObjectKey] = set()
            for index, entry in enumerate(entries):
                shapes, dtypes = entry.layout.shapes, entry.layout.dtypes
                # Rejected batches must not expire writes or change the index.
                record = self._objects.get(entry.key)
                if entry.payload_bytes <= 0:
                    problem = f"payload_bytes must be > 0, got {entry.payload_bytes}"
                elif not shapes or len(shapes) != len(dtypes):
                    problem = "layout needs at least one shape and one dtype per shape"
                elif entry.key in seen:
                    problem = "duplicate key in batch"
                elif (
                    record is not None
                    and (
                        record.layout != entry.layout
                        or record.payload_bytes != entry.payload_bytes
                    )
                    and (
                        record.state is _ObjectState.VALID
                        or monotonic() < record.write_deadline
                    )
                ):
                    problem = "layout or payload size differs from existing object"
                else:
                    seen.add(entry.key)
                    continue
                raise StateError(_INVALID_ARGUMENT, f"entry {index}: {problem}")

            self._expire_leases_locked()
            alignment = self._contract.alignment_bytes
            grants = [WriteGrantResult(WriteStatus.OUT_OF_SPACE)] * len(entries)
            absent: list[int] = []
            needed_bytes = 0
            for index, entry in enumerate(entries):
                record = self._get_object(entry.key)
                if record is None:
                    absent.append(index)
                    needed_bytes += _round_up(entry.payload_bytes, alignment)
                elif record.state is _ObjectState.VALID:
                    grants[index] = WriteGrantResult(WriteStatus.EXISTS_VALID)
                else:
                    grants[index] = WriteGrantResult(WriteStatus.BUSY_WRITING)
            if self._allocated_bytes + needed_bytes > self._contract.capacity_bytes:
                return grants  # every absent entry keeps OUT_OF_SPACE
            write_deadline = monotonic() + self._write_ttl_seconds
            for index in absent:
                entry = entries[index]
                handle = ExtentHandle(
                    offset=self._allocated_bytes,
                    length=_round_up(entry.payload_bytes, alignment),
                    generation=_GENERATION,
                )
                token = secrets.token_bytes(_TOKEN_BYTES)
                self._allocated_bytes += handle.length
                self._objects[entry.key] = _ObjectRecord(
                    _ObjectState.WRITING,
                    handle,
                    entry.payload_bytes,
                    entry.layout,
                    env.client_id,
                    token,
                    write_deadline,
                )
                client.writes[token] = entry.key
                grants[index] = WriteGrantResult(
                    WriteStatus.WRITE_GRANTED, handle=handle, token=token
                )
            return grants

    def finish_write(self, env: Envelope, tokens: list[bytes]) -> list[TokenStatus]:
        """Commit written objects: WRITING -> VALID.

        A live write token of this client incarnation commits its object and
        yields ``OK``; a token this incarnation already finished yields ``OK``
        again. Anything else (unknown, another client's, expired, aborted or retired
        tokens, or a token used with another call) yields ``STALE_TOKEN``.

        Args:
            env: Envelope of a registered client incarnation.
            tokens: Write tokens from ``reserve_write``.

        Returns:
            One status per token, in request order.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``,
                ``RESOURCE_EXHAUSTED`` above ``max_batch_entries``.
        """
        return self._complete_tokens(env, tokens, _TokenOp.FINISH_WRITE)

    def abort_write(self, env: Envelope, tokens: list[bytes]) -> list[TokenStatus]:
        """Give up written objects: WRITING -> CONSUMED.

        The extent of an aborted object is never reused; its key leaves the
        index and may be reserved again on a new extent. Idempotency and
        staleness follow ``finish_write``; aborting a finished token yields
        ``STALE_TOKEN``.

        Args:
            env: Envelope of a registered client incarnation.
            tokens: Write tokens from ``reserve_write``.

        Returns:
            One status per token, in request order.

        Raises:
            StateError: As ``finish_write``.
        """
        return self._complete_tokens(env, tokens, _TokenOp.ABORT_WRITE)

    def reserve_read(
        self, env: Envelope, entries: list[ReadRequest]
    ) -> list[ReadGrantResult]:
        """Lease committed objects for reading.

        A VALID object yields ``READ_GRANTED`` with its handle, layout, payload
        size and ``reader_count`` fresh leases; a WRITING object yields
        ``BUSY_WRITING`` and an unknown key ``MISS``. The batch is partial by
        design: a miss never rolls back the leases granted beside it.
        Expired WRITING records are consumed and yield ``MISS``.

        Args:
            env: Envelope of a registered client incarnation.
            entries: Objects to lease, each with ``reader_count`` in [1, 1024].

        Returns:
            One result per entry, in request order.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``,
                ``RESOURCE_EXHAUSTED`` above ``max_batch_entries``,
                ``INVALID_ARGUMENT`` for a reader_count out of range.
        """
        with self._lock:
            client = self._registered_client(env)
            self._check_batch_size(len(entries))
            for index, entry in enumerate(entries):
                if not 1 <= entry.reader_count <= _MAX_READER_COUNT:
                    raise StateError(
                        _INVALID_ARGUMENT,
                        f"entry {index}: reader_count must be in "
                        f"[1, {_MAX_READER_COUNT}], got {entry.reader_count}",
                    )
            self._expire_leases_locked()
            lease_deadline = (
                monotonic() + self._read_lease_ttl_seconds
                if self._read_lease_ttl_seconds > 0
                else None
            )
            grants: list[ReadGrantResult] = []
            for entry in entries:
                record = self._get_object(entry.key)
                if record is None:
                    grants.append(ReadGrantResult(ReadStatus.MISS))
                elif record.state is _ObjectState.WRITING:
                    grants.append(ReadGrantResult(ReadStatus.BUSY_WRITING))
                else:
                    leases = tuple(
                        secrets.token_bytes(_TOKEN_BYTES)
                        for _ in range(entry.reader_count)
                    )
                    for lease in leases:
                        client.leases[lease] = _LeaseRecord(entry.key, lease_deadline)
                    grants.append(
                        ReadGrantResult(
                            ReadStatus.READ_GRANTED,
                            handle=record.handle,
                            leases=leases,
                            layout=record.layout,
                            payload_bytes=record.payload_bytes,
                        )
                    )
            return grants

    def finish_read(self, env: Envelope, tokens: list[bytes]) -> list[TokenStatus]:
        """Release read leases.

        A live lease of this client incarnation is released and yields ``OK``;
        expired or unknown leases yield ``STALE_TOKEN``; idempotency for
        already-finished leases follows ``finish_write``.

        Args:
            env: Envelope of a registered client incarnation.
            tokens: Leases from ``reserve_read``.

        Returns:
            One status per lease, in request order.

        Raises:
            StateError: As ``finish_write``.
        """
        return self._complete_tokens(env, tokens, _TokenOp.FINISH_READ)

    def close_client(self, env: Envelope) -> CloseResult:
        """Retire and unregister a client incarnation.

        Its WRITING objects become CONSUMED, its leases are released and all
        its tokens become stale, exactly as when a new incarnation registers.

        Args:
            env: Envelope of a registered client incarnation.

        Returns:
            The number of writes consumed and leases released.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``.
        """
        with self._lock:
            client = self._registered_client(env)
            self._expire_leases_locked()
            aborted_writes, released_leases = self._retire(client)
            del self._clients[env.client_id]
            logger.info(
                "Closed client %s incarnation %d: %d writes consumed, %d leases "
                "released",
                env.client_id,
                env.client_incarnation,
                aborted_writes,
                released_leases,
            )
            return CloseResult(aborted_writes, released_leases)

    def delete_objects(
        self, env: Envelope, keys: list[WireObjectKey]
    ) -> list[DeleteStatus]:
        """Make committed objects unreadable for every client: VALID -> CONSUMED.

        A deleted key may be reserved again on a new extent; the old extent is
        never reused, and leases already issued on it stay releasable.

        Args:
            env: Envelope of a registered client incarnation.
            keys: Keys of the objects to delete.

        Returns:
            Per key, in order: ``DELETED``, ``MISS`` when unknown, or
            ``BUSY_WRITING`` for a WRITING object, which is left to its writer.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``,
                ``RESOURCE_EXHAUSTED`` above ``max_batch_entries``.
        """
        with self._lock:
            self._registered_client(env)
            self._check_batch_size(len(keys))
            self._expire_leases_locked()
            statuses: list[DeleteStatus] = []
            for key in keys:
                record = self._get_object(key)
                if record is None:
                    statuses.append(DeleteStatus.MISS)
                elif record.state is _ObjectState.WRITING:
                    statuses.append(DeleteStatus.BUSY_WRITING)
                else:
                    self._delete_valid(key, record)
                    statuses.append(DeleteStatus.DELETED)
            return statuses

    def delete_published(self, env: Envelope) -> int:
        """Delete, as ``delete_objects`` does, every VALID object of ``env.client_id``.

        Objects of earlier incarnations count too; WRITING objects are left to
        their writers.

        Args:
            env: Envelope of a registered client incarnation.

        Returns:
            The number of objects deleted.

        Raises:
            StateError: ``FAILED_PRECONDITION`` as in ``check_client``.
        """
        with self._lock:
            self._registered_client(env)
            self._expire_leases_locked()
            published = [
                (key, record)
                for key, record in self._objects.items()
                if record.state is _ObjectState.VALID
                and record.writer_id == env.client_id
            ]
            for key, record in published:
                self._delete_valid(key, record)
            return len(published)

    def _delete_valid(self, key: WireObjectKey, record: _ObjectRecord) -> None:
        """Drop a VALID object from the index; caller holds ``self._lock``."""
        del self._objects[key]
        self._valid_bytes -= record.handle.length
        self._consumed_count += 1

    def _get_object(self, key: WireObjectKey) -> _ObjectRecord | None:
        """Get an object, consuming an expired write; caller holds ``self._lock``."""
        record = self._objects.get(key)
        if (
            record is not None
            and record.state is _ObjectState.WRITING
            and monotonic() >= record.write_deadline
        ):
            del self._clients[record.writer_id].writes[record.write_token]
            del self._objects[key]
            self._consumed_count += 1
            return None
        return record

    def _complete_tokens(
        self, env: Envelope, tokens: list[bytes], op: _TokenOp
    ) -> list[TokenStatus]:
        """Complete live tokens under ``op``; see ``finish_write``."""
        with self._lock:
            client = self._registered_client(env)
            self._check_batch_size(len(tokens))
            self._expire_leases_locked()
            live = client.leases if op is _TokenOp.FINISH_READ else client.writes
            statuses: list[TokenStatus] = []
            for token in tokens:
                if op is not _TokenOp.FINISH_READ and token in client.writes:
                    self._get_object(client.writes[token])
                key = live.pop(token, None)
                if key is None:
                    # Completed by this same call before: OK again, else stale.
                    repeated = client.completed.get(token) is op
                    statuses.append(
                        TokenStatus.OK if repeated else TokenStatus.STALE_TOKEN
                    )
                    continue
                if op is _TokenOp.FINISH_WRITE:
                    record = self._objects[key]
                    record.state = _ObjectState.VALID
                    self._valid_bytes += record.handle.length
                elif op is _TokenOp.ABORT_WRITE:
                    del self._objects[key]
                    self._consumed_count += 1
                client.completed[token] = op
                if len(client.completed) > _COMPLETED_TOKENS_PER_CLIENT:
                    client.completed.popitem(last=False)
                statuses.append(TokenStatus.OK)
            return statuses

    def _check_region(self, env: Envelope) -> None:
        """Refuse a call for another region, a reset region or a stale epoch."""
        contract = self._contract
        if env.region_id != contract.region_id:
            raise StateError(
                _FAILED_PRECONDITION,
                f"region id mismatch: this orchestrator serves "
                f"{contract.region_id!r}, the request names {env.region_id!r}",
            )
        if contract.reset_required:
            raise StateError(
                _FAILED_PRECONDITION,
                f"RESET_REQUIRED: the previous orchestrator of region "
                f"{contract.region_id!r} stopped uncleanly; stop every MP server "
                "using the region, stop this orchestrator, delete its startup "
                "marker and start it again",
            )
        if env.expected_region_epoch != contract.region_epoch:
            raise StateError(
                _FAILED_PRECONDITION,
                f"stale region epoch {env.expected_region_epoch}; the region "
                f"epoch is {contract.region_epoch}",
            )

    def _registered_client(self, env: Envelope) -> _ClientRecord:
        """Validate ``env`` and return its registered client incarnation."""
        self._check_region(env)
        client = self._clients.get(env.client_id)
        if client is None or client.incarnation != env.client_incarnation:
            raise StateError(
                _FAILED_PRECONDITION,
                f"client not registered: client_id={env.client_id!r} "
                f"incarnation={env.client_incarnation}",
            )
        return client

    def _check_batch_size(self, count: int) -> None:
        """Refuse a batch larger than ``max_batch_entries``."""
        if count > self._contract.max_batch_entries:
            raise StateError(
                _RESOURCE_EXHAUSTED,
                f"batch of {count} entries exceeds max_batch_entries="
                f"{self._contract.max_batch_entries}",
            )

    def _retire(self, client: _ClientRecord) -> tuple[int, int]:
        """Consume a client's WRITING objects and count its leases as released.

        The caller drops the client record afterwards, which makes all its
        tokens stale.
        """
        for key in client.writes.values():
            del self._objects[key]
        self._consumed_count += len(client.writes)
        return len(client.writes), len(client.leases)

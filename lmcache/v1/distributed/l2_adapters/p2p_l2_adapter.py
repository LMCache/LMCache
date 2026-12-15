# SPDX-License-Identifier: Apache-2.0
"""P2P L2 adapter: reads KV objects from, and optionally writes them to, a
single peer cache server.

Control RPCs are sent to the peer's P2P controller over its independent gRPC
service; located objects are pulled from the peer's L1 over the transfer
channel. With ``write_enabled`` a store reserves buffers in the peer's L1,
pushes the objects over the transfer channel and commits them. Without it a
store is a no-op. The adapter never evicts or deletes on the peer.

A lookup is two RPCs: ``p2p_lookup_and_lock`` returns the peer's task id and
``p2p_query_lookup_results`` returns the addresses. Both are chained from the
RPC completions: the lookup acknowledgement issues the query, and the query
result signals the lookup event fd, so a lookup completes without waiting for
a periodic pulse and the prefetch loop never blocks on a peer RPC. The
transfer-channel read exposes no completion fd, so the load event fd (and a
lookup whose result was not ready yet) is pulsed by the
``PeriodicEventNotifier`` singleton and re-polled through ``query_*``; so is
the store fd when writes are enabled. These pulses also advance tasks waiting
for a first connection. A connected store submits directly in the callback.

Thread model: the lookup / load / unlock calls all come from the single
prefetch-controller loop thread, and the store calls come from the
store-controller loop thread. They share a connection attempt per peer. Lookup RPC
completions run on the gRPC channel's thread (or on the sending thread when
the call is already done), so lookup task state is guarded by a lock. With
writes enabled, the answer to a store's reservation is handled on the request
client's receive thread, so the store bookkeeping is guarded by a lock too.
The controller initializes the transfer context after L2 adapters are built.
Only the handshake worker waits for a peer, never either loop or a callback.
"""

# Standard
from abc import abstractmethod
from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Iterable, cast
import functools
import itertools
import math
import threading
import time

# First Party
from lmcache.lmcache_native import Bitmap, PeriodicEventNotifier
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.p2p import LOOKUP_RPC_TIMEOUT_S, P2PClient
from lmcache.v1.distributed.transfer_channel import get_transfer_channel_context
from lmcache.v1.distributed.transfer_channel.abstract import (
    TransferChannelClient,
    TransferChannelContext,
)
from lmcache.v1.memory_management import BorrowedMemoryObj, Lease, MemoryObj
from lmcache.v1.platform import HAS_EVENTFD, create_event_notifier
from lmcache.v1.transport.errors import (
    REQUEST_FAILURES,
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc.endpoint import parse_grpc_target

logger = init_logger(__name__)

_PERIODIC_NOTIFIER_INTERVAL_MS = 5
# Failed attempts are shared until the retry deadline, including by new stores.
_HANDSHAKE_BACKOFF_INITIAL_S = 1.0
_HANDSHAKE_BACKOFF_MAX_S = 30.0
_HANDSHAKE_BACKOFF_MAX_EXPONENT = math.ceil(
    math.log2(_HANDSHAKE_BACKOFF_MAX_S / _HANDSHAKE_BACKOFF_INITIAL_S)
)


def _handshake_backoff_s(failures: int) -> float:
    """Return the delay before the handshake that follows ``failures`` misses.

    The exponent is capped first: ``2 ** n`` overflows a float after 1,024
    consecutive failures, which would skip the retry deadline entirely.

    Args:
        failures: Consecutive failed handshakes so far, at least 1.

    Returns:
        The delay in seconds, at most ``_HANDSHAKE_BACKOFF_MAX_S``.
    """
    exponent = min(failures - 1, _HANDSHAKE_BACKOFF_MAX_EXPONENT)
    return min(_HANDSHAKE_BACKOFF_INITIAL_S * 2**exponent, _HANDSHAKE_BACKOFF_MAX_S)


_Connection = tuple[TransferChannelContext, TransferChannelClient]
_Handshake = Future[_Connection | None]


class _PeerChannel:
    """One lazy connection per advertised URL in the process-wide context.

    Configured and discovered adapters can overlap. Only the last owner may
    remove the canonical client, which can also be created by an inbound dial.
    The registry lock protects ownership; the per-peer lock protects attempts
    and backoff. Neither lock is held during the handshake.
    """

    _registry: ClassVar[dict[str, "_PeerChannel"]] = {}
    _registry_lock = threading.Lock()

    def __init__(self, url: str) -> None:
        self._url = url
        self._owners = 0
        self._lock = threading.Lock()
        self._attempt: _Handshake | None = None
        self._users = 0
        self._retired = False
        self._failures = 0
        self._retry_at = 0.0

    @classmethod
    def acquire(cls, url: str) -> "_PeerChannel":
        """Retain the channel for ``url`` without touching the local context."""
        with cls._registry_lock:
            if url not in cls._registry:
                cls._registry[url] = cls(url)
            channel = cls._registry[url]
            channel._owners += 1
            return channel

    @property
    def failures(self) -> int:
        """Return consecutive failed handshakes, not the number of waiters."""
        with self._lock:
            return self._failures

    def connect(self) -> _Handshake:
        """Return the current attempt, starting a worker only on a cold dial.

        A completed future resolves to the context/client pair or to None
        on failure. A retry never changes a previous waiter's outcome. Pair
        each task's call with finish() when it no longer needs the client.
        """
        with self._lock:
            attempt = self._attempt
            if (
                attempt is not None
                and attempt.done()
                and time.monotonic() < self._retry_at
            ):
                self._users += 1
                return attempt
            if self._retired:
                if self._users or (attempt is not None and not attempt.done()):
                    unavailable: _Handshake = Future()
                    unavailable.set_result(None)
                    return unavailable
            elif attempt is not None and (
                not attempt.done() or attempt.result() is not None
            ):
                self._users += 1
                return attempt
            refresh = self._retired
            self._retired = False
            attempt = Future()
            self._attempt = attempt
            self._users = 1
            worker = threading.Thread(
                target=self._connect,
                args=(attempt, refresh),
                name="p2p-handshake",
                daemon=True,
            )
            try:
                worker.start()
            except RuntimeError:
                logger.exception("Cannot start handshake worker for %s", self._url)
                self._retired = refresh
                attempt.set_result(None)
            return attempt

    def finish(self, attempt: _Handshake | None) -> None:
        """Release a task's interest in the current client, if any."""
        if attempt is None:
            return
        with self._lock:
            if self._attempt is attempt:
                self._users -= 1

    def retire(self) -> None:
        """Stop admitting work to a stale registration without cancelling users."""
        with self._lock:
            self._retired = True

    def release(self) -> None:
        """Release one owner after it stops submissions.

        Only teardown waits for a dial. Recheck ownership after waiting:
        another adapter can join the same URL while the worker finishes.
        A failed removal retains the last reference so close can retry.
        """
        while True:
            with self._registry_lock:
                if self._owners > 1:
                    self._owners -= 1
                    # A discovered peer can restart under the configured URL.
                    self.retire()
                    return
                with self._lock:
                    attempt = self._attempt
                if attempt is None or attempt.done():
                    connection = attempt.result() if attempt is not None else None
                    if connection is not None:
                        context = connection[0]
                    else:
                        try:
                            context = get_transfer_channel_context()
                        except RuntimeError:
                            # Closed before startup or after context shutdown.
                            context = None
                    if context is not None:
                        # Removal may fail midway through DMA cleanup. Never
                        # lend that client to a new owner before the retry.
                        self.retire()
                        context.remove_transfer_channel_client(self._url)
                    del self._registry[self._url]
                    return
            attempt.result()

    def _connect(self, attempt: _Handshake, refresh: bool) -> None:
        """Publish one outcome at the worker boundary; never touch task buffers."""
        try:
            context = get_transfer_channel_context()
        except RuntimeError:
            # Local initialization is independent of peer health and backoff.
            logger.exception("Transfer context unavailable for %s", self._url)
            if refresh:
                self.retire()
            attempt.set_result(None)
            return
        try:
            if refresh:
                context.remove_transfer_channel_client(self._url)
                refresh = False
            client = context.get_transfer_channel_client(self._url)
        except Exception:
            # Transport, protocol decoding and native binding exceptions vary.
            # Never let a failed dial escape into a mixed prefetch or an RPC.
            logger.exception("P2P transfer channel handshake to %s failed", self._url)
            with self._lock:
                self._retired |= refresh
                self._failures += 1
                self._retry_at = time.monotonic() + _handshake_backoff_s(self._failures)
                attempt.set_result(None)
        else:
            with self._lock:
                self._failures = 0
                self._retry_at = 0.0
                attempt.set_result((context, client))


@dataclass
class _LookupTask:
    keys: list[ObjectKey]
    deadline: float
    ack_deadline: float
    remote_task_id: int | None = None
    addresses: list[TransferChannelAddress] | None = None
    query_in_flight: bool = False
    query_failures: int = 0
    failed: bool = False
    # ``time.monotonic()`` just before the lookup was sent.
    started_at: float = 0.0


@dataclass
class _LoadTask:
    keys: list[ObjectKey]
    deadline: float
    objects: list[MemoryObj]
    remote_addresses: list[TransferChannelAddress]
    # No attempt for an invalid lookup. No read id until DMA is submitted.
    handshake: _Handshake | None = None
    read_task_id: int | None = None


@dataclass
class _StoreTask:
    """One store in flight; the fields set so far tell how far it got."""

    keys: list[ObjectKey]
    objects: list[MemoryObj]
    deadline: float
    reserved_keys: list[ObjectKey] = field(default_factory=list)
    """ Keys the peer reserved a buffer for, in request order. """
    sources: list[MemoryObj] = field(default_factory=list)
    remote_addresses: list[TransferChannelAddress] = field(default_factory=list)
    handshake: _Handshake | None = None
    write_task_id: int | None = None
    """ Transfer-channel task writing ``reserved_keys``; set once submitted. """
    commit_future: MessagingFuture[list[bool]] | None = None
    """ Set once the peer was asked to commit a fully written task. """


class PeerL2AdapterConfigBase(L2AdapterConfigBase):
    """Fields shared by every adapter that looks up and locks keys on one peer.

    Fields:
    - peer_mq_server_url: Peer request server URL (lookup/unlock RPCs).
    - lookup_timeout_s: deadline for a lookup result before it counts as a miss.
    """

    def __init__(self, peer_mq_server_url: str, lookup_timeout_s: float) -> None:
        self.peer_mq_server_url = peer_mq_server_url
        self.lookup_timeout_s = lookup_timeout_s


class P2PL2AdapterConfig(PeerL2AdapterConfigBase):
    """Config for the P2P L2 adapter.

    Fields:
    - peer_mq_server_url: Peer request server URL (lookup/unlock RPCs).
    - peer_transfer_channel_server_url: the peer's transfer-channel server url.
    - lookup_timeout_s: deadline for a lookup result before it counts as a miss.
    - load_timeout_s: deadline for a load before it counts as a failure.
    - write_enabled: store objects into the peer's L1; off makes stores no-ops.
    - store_timeout_s: deadline for a store before it counts as a failure.
    - write_l1_usage_threshold: used fraction of the local DRAM L1 at which
      the ``p2p`` store policy starts storing objects into this peer.
    - read_ttl_s: the L1 read-lock TTL, the same on every node; how long the
      peer keeps a looked-up object locked. The P2P controller sets it from
      the local L1.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        peer_transfer_channel_server_url: str,
        lookup_timeout_s: float = 10.0,
        load_timeout_s: float = 10.0,
        write_enabled: bool = False,
        store_timeout_s: float = 10.0,
        write_l1_usage_threshold: float = 0.7,
        read_ttl_s: float = 300.0,
    ) -> None:
        super().__init__(peer_mq_server_url, lookup_timeout_s)
        self.read_ttl_s = read_ttl_s
        self.peer_transfer_channel_server_url = peer_transfer_channel_server_url
        self.load_timeout_s = load_timeout_s
        self.write_enabled = write_enabled
        self.store_timeout_s = store_timeout_s
        self.write_l1_usage_threshold = write_l1_usage_threshold

    @classmethod
    def check_timeouts(cls, read_ttl_s: float, load_timeout_s: float) -> None:
        """Check that this adapter type can work with the server's timeouts.

        Args:
            read_ttl_s: The L1 read-lock TTL.
            load_timeout_s: The peer load timeout.

        Raises:
            ValueError: If it cannot; the copying adapter works with any.
        """

    @classmethod
    def from_dict(cls, d: dict) -> "P2PL2AdapterConfig":
        peer_mq_server_url = d.get("peer_mq_server_url")
        if not isinstance(peer_mq_server_url, str) or not peer_mq_server_url:
            raise ValueError("peer_mq_server_url must be a non-empty string")
        parse_grpc_target(peer_mq_server_url)

        peer_tc_url = d.get("peer_transfer_channel_server_url")
        if not isinstance(peer_tc_url, str) or not peer_tc_url:
            raise ValueError(
                "peer_transfer_channel_server_url must be a non-empty string"
            )

        lookup_timeout_s = d.get("lookup_timeout_s", 10.0)
        load_timeout_s = d.get("load_timeout_s", 10.0)
        if not isinstance(lookup_timeout_s, (int, float)) or lookup_timeout_s <= 0:
            raise ValueError("lookup_timeout_s must be a positive number")
        if not isinstance(load_timeout_s, (int, float)) or load_timeout_s <= 0:
            raise ValueError("load_timeout_s must be a positive number")

        write_enabled = d.get("write_enabled", False)
        if not isinstance(write_enabled, bool):
            raise ValueError("write_enabled must be a boolean")
        store_timeout_s = d.get("store_timeout_s", 10.0)
        if not isinstance(store_timeout_s, (int, float)) or store_timeout_s <= 0:
            raise ValueError("store_timeout_s must be a positive number")
        write_l1_usage_threshold = d.get("write_l1_usage_threshold", 0.7)
        if (
            not isinstance(write_l1_usage_threshold, (int, float))
            or isinstance(write_l1_usage_threshold, bool)
            or not 0 < write_l1_usage_threshold <= 1
        ):
            raise ValueError("write_l1_usage_threshold must be a number in (0, 1]")

        return cls(
            peer_mq_server_url=peer_mq_server_url,
            peer_transfer_channel_server_url=peer_tc_url,
            lookup_timeout_s=float(lookup_timeout_s),
            load_timeout_s=float(load_timeout_s),
            write_enabled=write_enabled,
            store_timeout_s=float(store_timeout_s),
            write_l1_usage_threshold=float(write_l1_usage_threshold),
        )

    @classmethod
    def help(cls) -> str:
        return (
            "P2P L2 adapter config fields:\n"
            "- peer_mq_server_url (str): peer request server URL (required)\n"
            "- peer_transfer_channel_server_url (str): the peer's transfer channel "
            "server url (required)\n"
            "- lookup_timeout_s (float): lookup result deadline in seconds "
            "(optional, default 10)\n"
            "- load_timeout_s (float): load deadline in seconds "
            "(optional, default 10)\n"
            "- write_enabled (bool): store objects into the peer's L1 "
            "(optional, default false)\n"
            "- store_timeout_s (float): store deadline in seconds "
            "(optional, default 10)\n"
            "- write_l1_usage_threshold (float): used fraction of the local "
            "DRAM L1 at which the p2p store policy stores into this peer "
            "(optional, default 0.7)"
        )


def _unregister_from_notifier(fd: int) -> None:
    """Unregister ``fd`` from the notifier, if it is still running.

    Looks the singleton up again: a saved handle dangles once ``shutdown``
    frees the native instance.

    Args:
        fd: The registered event fd.
    """
    notifier = PeriodicEventNotifier.get()
    if notifier is not None:
        notifier.unregister_fd(fd)


class _PeerHealth:
    """Skips a peer that stopped answering lookups until it answers a probe.

    Args:
        peer_url: The peer's RPC endpoint, for the log.
        send_probe: Sends one probe; its future completes when the peer
            answers it, or fails with the call's error.
    """

    def __init__(
        self, peer_url: str, send_probe: Callable[[], MessagingFuture[None]]
    ) -> None:
        self._peer_url = peer_url
        self._send_probe = send_probe
        # Probe and ack callbacks run on the gRPC channel's thread.
        self._lock = threading.Lock()
        self._healthy = True
        self._probing = False
        self._closed = False

    @property
    def is_healthy(self) -> bool:
        """Whether lookups are sent to the peer."""
        return self._healthy

    def check_health(self) -> bool:
        """Return whether to send a lookup; if not, probe the peer.

        Returns:
            True if the peer is healthy. False if it is marked, in which case
            a probe is sent unless one is already in flight.
        """
        with self._lock:
            if self._healthy:
                return True
            if self._probing:
                return False
            self._probing = True
        # Outside the lock: a probe that is already done runs its callback here.
        self._send_probe().add_done_callback(self._on_probe_done)
        return False

    def close(self) -> None:
        """Stop marking the peer: closing the client cancels calls in flight."""
        with self._lock:
            self._closed = True

    def observe(self, future: MessagingFuture[int]) -> None:
        """Mark the peer if a lookup ack failed because it is unreachable.

        Args:
            future: The completed ``p2p_lookup_and_lock`` future.
        """
        try:
            future.result()
        # Broad like _on_lookup_ack: other errors are that lookup's miss, and
        # one escaping a callback would only be logged again.
        except Exception as exc:
            if not (
                isinstance(exc, MPServerUnavailableError)
                or (isinstance(exc, MPRequestError) and exc.code == "DEADLINE_EXCEEDED")
            ):
                return
            with self._lock:
                if self._closed or not self._healthy:
                    return
                self._healthy = False
            logger.exception(
                "P2P lookup to %s failed; skipping the peer until a probe is answered",
                self._peer_url,
            )

    def _on_probe_done(self, future: MessagingFuture[None]) -> None:
        """End the probe; an answered one clears the mark.

        Args:
            future: The completed probe future.
        """
        try:
            future.result()
        # A failure only ends this probe: the next lookup sends another.
        except REQUEST_FAILURES:
            with self._lock:
                self._probing = False
            return
        with self._lock:
            self._probing = False
            self._healthy = True
        logger.info("P2P peer %s answered a probe; looking it up again", self._peer_url)


class PeerL2AdapterBase(L2AdapterInterface):
    """Shared control plane for adapters that read one peer's region.

    Owns the lookup/unlock RPC client, the event fds, and the no-op store
    path. Construction calls :meth:`_register_peer_region`; ``close`` calls
    :meth:`_unregister_peer_region` after the controllers drain reads.
    Subclasses decide how a locked lookup hit becomes readable data
    (:meth:`_process_lookup_result`) and implement the load interface: a
    copying adapter records each hit's address for a later load, while a
    lending adapter keeps the reservation and hands L1 a borrowed view of
    the peer's bytes instead of copying them.

    Constructor contract: the region hook runs inside this constructor,
    after the base state is set but before the subclass's own ``__init__``
    body, so a subclass sets every attribute its hook needs before calling
    ``super().__init__()`` and acquires nothing that needs releasing after
    it returns; a failure in the subclass after that point is not unwound
    here.

    Args:
        config: Peer RPC endpoint and lookup deadline.
    """

    def __init__(self, config: PeerL2AdapterConfigBase) -> None:
        super().__init__(max_capacity_bytes=0)
        self._config = config
        # Prefetch-loop-thread state (lookup / load).
        self._next_task_id: L2TaskId = 0
        self._lookup_tasks: dict[L2TaskId, _LookupTask] = {}
        # Guards _lookup_tasks and _closed against lookup RPC completions,
        # which run on the gRPC channel's thread. Reentrant because RPCs are
        # sent under it, and a completion that is already there runs on the
        # sending thread.
        self._lookup_lock = threading.RLock()

        # Store-loop-thread state (store no-op completions).
        self._next_store_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}

        self._closed = False

        with ExitStack() as resources:
            self._req_client: P2PClient = P2PClient(
                config.peer_mq_server_url,
            )
            resources.callback(self._req_client.close)
            self._health = _PeerHealth(
                config.peer_mq_server_url, self._req_client.probe
            )
            # Runs before the client closes (LIFO).
            resources.callback(self._health.close)
            self._store_efd = create_event_notifier()
            resources.callback(self._store_efd.close)
            self._lookup_efd = create_event_notifier()
            resources.callback(self._lookup_efd.close)
            self._load_efd = create_event_notifier()
            resources.callback(self._load_efd.close)

            PeriodicEventNotifier.create(
                interval_ms=_PERIODIC_NOTIFIER_INTERVAL_MS, use_eventfd=HAS_EVENTFD
            )
            notifier = PeriodicEventNotifier.get()
            if notifier is None:
                raise RuntimeError(
                    "PeriodicEventNotifier is unavailable after create()"
                )
            polled_events = [self._lookup_efd, self._load_efd]
            if self._stores_need_polling():
                polled_events.append(self._store_efd)
            for event in polled_events:
                # Only eventfd shares a descriptor for polling and signaling.
                signal_fd = event.notify_fileno()
                notifier.register_fd(signal_fd)
                resources.callback(_unregister_from_notifier, signal_fd)
            self._register_peer_region()
            self._resources = resources.pop_all()

    # --------------------
    # Event Fd Interface
    # --------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # --------------------
    # Store Interface (no-op here; a subclass may write to the peer)
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Record a 0-byte success and signal the store fd immediately.

        This base never writes to a peer, but the store controller still
        tracks every submitted task (and the L1 read locks it reserved) until
        the result is popped. Completing the task right away lets the
        controller finalize that bookkeeping instead of leaking it.
        """
        task_id = self._next_store_task_id
        self._next_store_task_id += 1
        self._completed_store_tasks[task_id] = L2StoreResult(True, 0)
        self._store_efd.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        completed = self._completed_store_tasks
        self._completed_store_tasks = {}
        return completed

    # --------------------
    # Lookup and Lock Interface
    # --------------------

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1
        now = time.monotonic()
        task = _LookupTask(
            keys=keys,
            deadline=now + self._config.lookup_timeout_s,
            ack_deadline=now + LOOKUP_RPC_TIMEOUT_S,
            # The owner's read-lock TTL starts when it handles the lookup;
            # this earlier timestamp bounds it from the borrower's side.
            started_at=now,
        )
        with self._lookup_lock:
            self._lookup_tasks[task_id] = task
            if self._closed:
                task.failed = True
                return task_id
            if not self._health.check_health():
                task.failed = True
                self._lookup_efd.notify()
                return task_id
            future = self._req_client.p2p_lookup_and_lock(keys, group_layout_descs)
            # Before _on_lookup_ack, which logs a failure only while healthy.
            future.add_done_callback(self._health.observe)
            future.add_done_callback(lambda fut: self._on_lookup_ack(task_id, fut))
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lookup_lock:
            task = self._lookup_tasks.get(task_id)
            if task is None:
                return None
            now = time.monotonic()
            # A landed result wins over an expired deadline: the peer already
            # holds read locks for it, which the prefetch controller releases.
            done = task.failed or task.addresses is not None
            expired = now > task.deadline or (
                task.remote_task_id is None and now > task.ack_deadline
            )
            if not (done or expired):
                # The peer had no result yet: ask again. The answer signals
                # the fd, or is already here if it completed synchronously.
                # An unanswered query is not re-sent: a gRPC call fails on
                # its own when cut off, and the lookup deadline bounds one
                # stuck behind an unready channel.
                if (
                    task.remote_task_id is not None
                    and not task.query_in_flight
                    and not self._closed
                ):
                    task.query_in_flight = True
                    self._submit_query(task_id, task.remote_task_id)
                if not (task.failed or task.addresses is not None):
                    return None
            del self._lookup_tasks[task_id]

        # The task left the table under the lock, so no completion can change
        # it any more.
        if task.addresses is not None:
            return self._process_lookup_result(
                task.keys, task.addresses, task.started_at
            )
        if not task.failed:
            logger.warning("P2P lookup task %d timed out; treating as a miss", task_id)
        return Bitmap(len(task.keys))

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        self._req_client.p2p_unlock_objects(keys)

    # --------------------
    # Lifecycle / status
    # --------------------

    def close(self) -> None:
        """Unregister the drained peer region, then close shared RPC resources.

        Idempotent after success. If region teardown raises, the adapter
        stays open, so the caller keeps the unlock connection and can retry.
        Once the region is released the adapter counts as closed: closing the
        RPC and fd resources is attempted for every one of them, the first
        error propagates, and a retry is a no-op.
        """
        if self._closed:
            return
        self._unregister_peer_region()
        with self._lookup_lock:
            self._closed = True
        self._resources.close()

    def report_status(self) -> dict[str, Any]:
        """Return health, the peer endpoint and the in-flight lookup count.

        ``is_healthy`` is False while lookups to the peer are skipped.
        """
        return {
            "is_healthy": self._health.is_healthy,
            "peer_mq_server_url": self._config.peer_mq_server_url,
            "in_flight_lookups": len(self._lookup_tasks),
        }

    def _stores_need_polling(self) -> bool:
        """Whether store completions are found by polling.

        Called once during construction. When it returns True the store event
        fd is pulsed periodically, like the lookup and load fds, so the store
        controller keeps calling ``pop_completed_store_tasks`` while stores
        are in flight. The no-op store of this class signals the fd itself
        and needs no pulse.
        """
        return False

    @abstractmethod
    def _register_peer_region(self) -> None:
        """Make the configured peer's region readable by this adapter.

        Lifecycle hook called once during construction, after the RPC client
        and event fds exist and before serving requests. The adapter owns the
        resulting region access until ``close`` calls
        :meth:`_unregister_peer_region`. If it raises, everything acquired
        before it is released and construction fails.

        Region access that is shared per peer (for example a transfer-channel
        client keyed by the peer's URL) must not be re-acquired for the same
        peer while an adapter whose close failed still holds it: that
        adapter's later successful close would release the shared access
        under the new adapter.
        """

    @abstractmethod
    def _unregister_peer_region(self) -> None:
        """Release the region access acquired by :meth:`_register_peer_region`.

        Lifecycle hook called by ``close`` after controllers stop submissions
        and drain reads. If it raises, ``close`` leaves the adapter open,
        with its RPC resources, so teardown can be retried.
        """

    def _on_lookup_ack(self, task_id: L2TaskId, future: MessagingFuture[int]) -> None:
        """Record the peer task id and chain the result query.

        Runs when ``p2p_lookup_and_lock`` completes: on the gRPC channel's
        thread, or on the sending thread when the call is already done.

        Args:
            task_id: The local lookup task id.
            future: The completed ``p2p_lookup_and_lock`` future.
        """
        try:
            remote_task_id = future.result()
        # Any transport or server error must become a miss now: an error that
        # escapes the callback is only logged, leaving the task pending until
        # its ack deadline.
        except Exception:
            if not self._closed and self._health.is_healthy:
                logger.exception(
                    "P2P lookup submit to %s failed; treating as a miss",
                    self._config.peer_mq_server_url,
                )
            self._finish_lookup(task_id, failed=True)
            return
        with self._lookup_lock:
            task = self._lookup_tasks.get(task_id)
            if task is None or self._closed:
                return
            task.remote_task_id = remote_task_id
            task.query_in_flight = True
            self._submit_query(task_id, remote_task_id)

    def _submit_query(self, task_id: L2TaskId, remote_task_id: int) -> None:
        """Send ``p2p_query_lookup_results`` and handle its answer when it lands.

        Call holding ``_lookup_lock``, after checking ``_closed``.

        Args:
            task_id: The local lookup task id.
            remote_task_id: The peer's task id for the lookup.
        """
        future = self._req_client.p2p_query_lookup_results(remote_task_id)
        future.add_done_callback(lambda fut: self._on_query_result(task_id, fut))

    def _on_query_result(
        self,
        task_id: L2TaskId,
        future: MessagingFuture[list[TransferChannelAddress] | None],
    ) -> None:
        """Store the lookup addresses and signal the lookup event fd.

        Runs on the gRPC channel's thread, or on the sending thread when the
        call is already done. A query that finds no result
        yet leaves the task to be re-queried on the next poll; a first failed
        query is retried the same way, a second one makes the lookup a miss.

        Args:
            task_id: The local lookup task id.
            future: The completed ``p2p_query_lookup_results`` future.
        """
        error: Exception | None = None
        try:
            addresses = future.result()
        # Same as the ack: an error here must not escape the client thread.
        except Exception as exc:
            addresses, error = None, exc
        with self._lookup_lock:
            task = self._lookup_tasks.get(task_id)
            if task is None or self._closed:
                return
            task.query_in_flight = False
            if error is not None:
                task.query_failures += 1
                if task.query_failures < 2:
                    logger.warning(
                        "P2P lookup query to %s failed (%s); retrying once",
                        self._config.peer_mq_server_url,
                        error,
                    )
                    return
                logger.error(
                    "P2P lookup query to %s failed again (%s); treating as a miss",
                    self._config.peer_mq_server_url,
                    error,
                )
                task.failed = True
                self._lookup_efd.notify()
                return
            if addresses is None:
                return
            task.addresses = addresses
            self._lookup_efd.notify()

    def _finish_lookup(self, task_id: L2TaskId, failed: bool) -> None:
        """Mark a lookup finished and signal the lookup event fd.

        Args:
            task_id: The local lookup task id.
            failed: Whether the lookup failed (reported as a miss).
        """
        with self._lookup_lock:
            task = self._lookup_tasks.get(task_id)
            if task is None or self._closed:
                return
            task.failed = failed
            self._lookup_efd.notify()

    @abstractmethod
    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
        started_at: float,
    ) -> Bitmap:
        """Turn a completed lookup's addresses into a hit bitmap.

        Called once per completed lookup, before the task is forgotten. This
        is where the read strategy diverges: record the addresses for a copy
        load, or keep the reservations to lend borrowed views.

        Args:
            keys: Keys of the lookup, in request order.
            addresses: The peer's address per key; invalid for a miss.
            started_at: ``time.monotonic()`` just before the lookup was sent,
                a lower bound on when the owner's read locks started.

        Returns:
            A bitmap with bit ``i`` set when ``keys[i]`` is readable.
        """


# A lease ends this long before the owner's read lock can expire, capped at a
# tenth of the TTL.
_OWNER_TTL_MARGIN_S = 1.0


def _unexpired(reservations: Iterable[tuple[ObjectKey, float]]) -> list[ObjectKey]:
    """Return the keys of the reservations whose owner lock still holds.

    An expired one is left to the owner's TTL: a late unlock could release a
    newer reservation of the same key.
    """
    now = time.monotonic()
    return [key for key, expires in reservations if now < expires]


@dataclass(eq=False)
class _Lease:
    """The owner reservation a borrowed object holds until its release."""

    key: ObjectKey
    expires: float
    ended: bool = False


class BorrowingPeerL2AdapterBase(PeerL2AdapterBase):
    """A peer adapter that borrows the peer's bytes instead of copying them.

    The owner's read lock is kept while readers here use an object. Each
    lookup hit adds a reservation for its key; :meth:`submit_load_task` binds
    the shadow L1's placeholder to one, which becomes the object's lease;
    :meth:`submit_unlock` returns the rest. A subclass binds a placeholder to
    the bytes in :meth:`_bind_borrowed_object`.

    Thread model: lookups, loads and ``submit_unlock`` run on the prefetch
    thread, which ``delete_l2_adapter`` drains before ``close``. A lease ends
    on whichever thread frees its object, under the L1 manager's lock, so
    ending it only queues the unlock and never waits for the owner. Queued
    unlocks are sent one RPC at a time: the first goes out at once, and the
    leases that end while it is in flight share the next RPC, sent from the
    answer's callback on the RPC client's thread.
    """

    def __init__(
        self,
        config: PeerL2AdapterConfigBase,
        *,
        read_window_s: float,
        owner_read_ttl_s: float,
    ) -> None:
        """Set up the lease bookkeeping, then the peer control plane.

        Args:
            config: Peer RPC endpoint and lookup deadline.
            read_window_s: Seconds a lease must have left for a read to start.
            owner_read_ttl_s: The L1 read-lock TTL, the same on every node.
        """
        self._read_window_s = read_window_s
        self._owner_read_ttl_s = owner_read_ttl_s
        self._reservations: dict[
            ObjectKey, deque[tuple[TransferChannelAddress, float]]
        ] = {}
        # Leases not yet ended; guarded by the lock.
        self._leases: set[_Lease] = set()
        self._borrow_lock = threading.Lock()
        # Ended leases whose unlock is not sent yet, with their expiry. One
        # unlock RPC is in flight at a time and the leases that end meanwhile
        # go out together in the next one. Guarded by the lock.
        self._pending_unlocks: list[tuple[ObjectKey, float]] = []
        self._unlock_in_flight = False
        self._unlock_sent_at = 0.0
        self._load_results: dict[L2TaskId, Bitmap] = {}
        self._next_load_task = 0
        # Per key, how many bound reservations still await the prefetch
        # controller's unlock call.
        self._bound_pending_unlock: dict[ObjectKey, int] = {}
        super().__init__(config)

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Submit an owner lookup whose hits this adapter will borrow.

        Args:
            keys: Object keys to look up, without duplicates.
            group_layout_descs: Expected layouts indexed by object-group ID.

        Returns:
            The local lookup task ID.

        Raises:
            ValueError: If keys contain duplicates.
        """
        if len(set(keys)) != len(keys):
            raise ValueError("Lookup keys of a borrowing adapter must be unique")
        return super().submit_lookup_and_lock_task(keys, group_layout_descs)

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each placeholder to one reservation of its key.

        Args:
            keys: Planned keys, at most once each.
            objects: The shadow L1's placeholder per key.

        Returns:
            The load task id; its result is ready at once. A key with no
            reservation, an expired one or a size mismatch is a miss and its
            placeholder stays unbound.
        """
        bitmap = Bitmap(len(keys))
        for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            held = self._reservations.get(key)
            if not held:
                continue
            address, expires = held[0]
            if not self._lease_open(expires) or obj.get_size() != address.size:
                continue
            record = _Lease(key, expires)
            lease: Lease = (
                functools.partial(self._lease_is_valid, record),
                functools.partial(self._end_lease, record),
            )
            self._bind_borrowed_object(cast(BorrowedMemoryObj, obj), address, lease)
            self._pop_reservation(key)
            self._bound_pending_unlock[key] = self._bound_pending_unlock.get(key, 0) + 1
            with self._borrow_lock:
                self._leases.add(record)
            bitmap.set(i)
        task_id = self._next_load_task
        self._next_load_task += 1
        self._load_results[task_id] = bitmap
        self._load_efd.notify()
        return task_id

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Return one reservation per key to the owner.

        The unlock that follows a load returns nothing for a key the load
        bound: the reservations still queued belong to other requests.

        Args:
            keys: Keys whose reservation to return; a key with none is skipped.
        """
        unbound = []
        for key in keys:
            pending = self._bound_pending_unlock.pop(key, 0)
            if pending > 1:
                self._bound_pending_unlock[key] = pending - 1
            if not pending and self._reservations.get(key):
                unbound.append((key, self._pop_reservation(key)))
        PeerL2AdapterBase.submit_unlock(self, _unexpired(unbound))

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return which keys of a load task were bound, once.

        Args:
            task_id: The id :meth:`submit_load_task` returned.

        Returns:
            The bound bitmap over the task's keys; None for an unknown or
            already consumed task.
        """
        return self._load_results.pop(task_id, None)

    def get_local_borrow_count(self) -> int:
        """Return the number of borrowed objects not yet released."""
        with self._borrow_lock:
            return len(self._leases)

    def report_status(self) -> dict[str, Any]:
        """Return the peer endpoint and the outstanding borrow count."""
        return {
            **super().report_status(),
            "local_borrows": self.get_local_borrow_count(),
        }

    @abstractmethod
    def _bind_borrowed_object(
        self, obj: BorrowedMemoryObj, address: TransferChannelAddress, lease: Lease
    ) -> None:
        """Bind a placeholder to the bytes of one lookup hit.

        Args:
            obj: The shadow L1's unbound placeholder for the key.
            address: The owner's address of the object.
            lease: The reservation, to pass to ``obj.bind``.
        """

    def _drain_borrows_for_close(self) -> None:
        """Return every unborrowed reservation and queued unlock to the owner.

        A subclass calls it before releasing the peer's region. It waits for
        the owner's answer, since the RPC client closes next. Expired leases
        are left to the owner's TTL.

        Raises:
            RuntimeError: If a lease is still live; the caller retries later.
        """
        with self._borrow_lock:
            if any(self._lease_open(lease.expires) for lease in self._leases):
                raise RuntimeError(
                    f"Cannot close {type(self).__name__} with live borrowed objects"
                )
            ended, self._pending_unlocks = self._pending_unlocks, []
        keys = _unexpired(
            itertools.chain(
                ended,
                (
                    (key, expires)
                    for key, held in self._reservations.items()
                    for _, expires in held
                ),
            )
        )
        self._reservations.clear()
        if keys:
            try:
                self._req_client.p2p_unlock_objects(keys).result(
                    timeout=LOOKUP_RPC_TIMEOUT_S
                )
            except Exception:
                logger.exception("Peer unlock failed; the owner's TTL reclaims it")

    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
        started_at: float,
    ) -> Bitmap:
        """Keep one reservation per hit with a locally bounded expiry."""
        result = Bitmap(len(keys))
        for i, (key, address) in enumerate(zip(keys, addresses, strict=True)):
            if not address.is_valid():
                continue
            ttl = self._owner_read_ttl_s
            expires = started_at + ttl - min(_OWNER_TTL_MARGIN_S, ttl / 10)
            # An expired hit is left to the owner's TTL.
            if self._lease_open(expires):
                result.set(i)
                self._reservations.setdefault(key, deque()).append((address, expires))
        return result

    def _pop_reservation(self, key: ObjectKey) -> float:
        """Drop the oldest reservation of ``key`` and return its expiry."""
        held = self._reservations[key]
        _, expires = held.popleft()
        if not held:
            del self._reservations[key]
        return expires

    def _lease_open(self, expires: float) -> bool:
        """Whether a read starting now finishes before the owner's lock may."""
        return time.monotonic() + self._read_window_s < expires

    def _lease_is_valid(self, lease: _Lease) -> bool:
        """Whether the lease is unreleased and still open."""
        return not lease.ended and self._lease_open(lease.expires)

    def _end_lease(self, lease: _Lease) -> None:
        # Runs under the L1 manager's lock: flag and queue the unlock, and
        # send the queue unless an unlock RPC is already in flight, never
        # waiting for the answer. Idempotent.
        with self._borrow_lock:
            if lease.ended:
                return
            lease.ended = True
            self._leases.discard(lease)
            self._pending_unlocks.append((lease.key, lease.expires))
            now = time.monotonic()
            # An RPC stuck behind an unready channel must not hold the queue
            # for good: after the RPC timeout this lease sends past it.
            if (
                self._unlock_in_flight
                and now - self._unlock_sent_at < LOOKUP_RPC_TIMEOUT_S
            ):
                return
            self._unlock_in_flight = True
            self._unlock_sent_at = now
        self._send_pending_unlocks()

    def _send_pending_unlocks(self) -> None:
        """Send the queued unlocks in one RPC and chain the next send to it.

        Call with ``_unlock_in_flight`` set and without ``_borrow_lock``. The
        answer's callback calls it again, so leases that ended during the RPC
        go out next; with nothing queued the in-flight flag is cleared. An
        expired lease is dropped, and a failed send is left to the owner's
        TTL.
        """
        with self._borrow_lock:
            queued, self._pending_unlocks = self._pending_unlocks, []
            keys = [] if self._closed else _unexpired(queued)
            if not keys:
                self._unlock_in_flight = False
                return
            self._unlock_sent_at = time.monotonic()
        try:
            future = self._req_client.p2p_unlock_objects(keys)
        except Exception:
            logger.exception("Peer unlock failed; the owner's TTL reclaims it")
            with self._borrow_lock:
                self._unlock_in_flight = False
            return
        future.add_done_callback(lambda _future: self._send_pending_unlocks())


class P2PL2Adapter(PeerL2AdapterBase):
    """Copy objects from, and optionally to, one peer's registered region.

    Args:
        config: Peer RPC/transfer endpoints, deadlines and the write switch.
    """

    _config: P2PL2AdapterConfig

    def __init__(self, config: P2PL2AdapterConfig) -> None:
        # Prefetch-loop-thread state (load), set before the base constructor
        # runs the region hook so nothing is acquired after it returns.
        self._load_tasks: dict[L2TaskId, _LoadTask] = {}
        self._load_lock = threading.Lock()
        self._remote_addresses: dict[ObjectKey, TransferChannelAddress] = {}
        # Per key, how many lookup hits have not been unlocked yet.
        self._locked_lookups: dict[ObjectKey, int] = {}
        # Destination objects whose transfer returned -2 (handle freed while DMA
        # may still be running); held pinned so L1 does not free/reuse them.
        self._quarantined_objects: list[MemoryObj] = []
        self._quarantined_bytes: int = 0
        # Objects and payload bytes read successfully from this peer so far.
        # With one adapter per peer, comparing them across a requester's
        # adapters shows which holders serve its loads. _loaded_lock keeps
        # the pair consistent for /status, which reads it from another thread.
        self._loaded_lock = threading.Lock()
        self._loaded_objects: int = 0
        self._loaded_bytes: int = 0
        # Stores in flight to the peer. With writes enabled this, the store
        # task-id counter and the completed stores are shared between the
        # store loop thread and the request client's receive thread.
        self._store_tasks: dict[L2TaskId, _StoreTask] = {}
        # A ready commit may run its callback inline under this lock.
        self._store_lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._closing = False
        super().__init__(config)

    def _register_peer_region(self) -> None:
        """Claim the peer URL without requiring a local context at startup."""
        self._channel = _PeerChannel.acquire(
            self._config.peer_transfer_channel_server_url
        )

    def _unregister_peer_region(self) -> None:
        """Stop submissions before releasing the channel, even on a late dial."""
        with self._load_lock, self._store_lock:
            self._closing = True
            for task in self._store_tasks.values():
                if task.reserved_keys and task.write_task_id is None:
                    self._discard_reserved_buffers(task)
                elif task.write_task_id is not None and task.commit_future is None:
                    self._protect_write_sources(task.sources)
                self._channel.finish(task.handshake)
            for task_id, load in self._load_tasks.items():
                if load.read_task_id is not None:
                    self._quarantine_objects(task_id, load.objects, "closed during DMA")
                self._channel.finish(load.handshake)
            self._store_tasks.clear()
            self._load_tasks.clear()
        self._channel.release()

    def close(self) -> None:
        """Serialize teardown and allow a failed channel removal to be retried."""
        with self._close_lock:
            super().close()

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Release peer reservations and discard their cached transfer addresses.

        Args:
            keys: Object keys to unlock. Empty input is a no-op.
        """
        super().submit_unlock(keys)
        for key in keys:
            others = self._locked_lookups.pop(key, 1) - 1
            if others > 0:
                self._locked_lookups[key] = others
            else:
                self._remote_addresses.pop(key, None)

    # --------------------
    # Store Interface
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Start storing the objects into the peer's L1.

        Only asks the peer to reserve buffers. The transfer starts when
        both the reservation and channel are ready. With
        writes disabled the task completes at once as a 0-byte success.

        Args:
            keys: Keys to store.
            objects: The objects to store, parallel to ``keys``, all with
                the same memory layout.

        Returns:
            The id of the store task.

        Note:
            Never waits for the peer.
        """
        if not self._config.write_enabled:
            return super().submit_store_task(keys, objects)

        deadline = time.monotonic() + self._config.store_timeout_s
        with self._store_lock:
            task_id = self._next_store_task_id
            self._next_store_task_id += 1
            if self._closing:
                self._completed_store_tasks[task_id] = L2StoreResult(False, 0)
                return task_id

            layout_desc = MemoryLayoutDesc(
                shapes=objects[0].get_shapes(), dtypes=objects[0].get_dtypes()
            )
            reserve_future = self._req_client.p2p_reserve_write(keys, layout_desc)
            self._store_tasks[task_id] = _StoreTask(
                keys=keys,
                objects=objects,
                deadline=deadline,
            )
        # Registered outside the lock: an already answered request runs the
        # callback right here, and the callback takes the lock.
        reserve_future.add_done_callback(
            functools.partial(self._on_reservation_answered, task_id, keys)
        )
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        """Advance the stores in flight and return the ones that finished.

        Returns:
            The result per finished task. A task succeeds only when every
            one of its keys is resident on the peer; any other outcome is a
            failure with 0 bytes.

        Note:
            Never waits: a store whose next step is not ready stays in
            flight until a later call.
        """
        with self._store_lock:
            completed = super().pop_completed_store_tasks()
            now = time.monotonic()
            for task_id, task in list(self._store_tasks.items()):
                result = self._advance_store_task(task, now)
                if result is not None:
                    self._channel.finish(task.handshake)
                    del self._store_tasks[task_id]
                    completed[task_id] = result
        return completed

    # --------------------
    # Load Interface
    # --------------------

    def _quarantine_objects(
        self,
        task_id: L2TaskId,
        objects: list[MemoryObj],
        reason: str,
    ) -> None:
        """Pin and retain destination buffers so L1 does not free them mid-DMA."""
        if not objects:
            return
        added_bytes = 0
        for obj in objects:
            obj.pin()
            self._quarantined_objects.append(obj)
            added_bytes += obj.shm_byte_length
        self._quarantined_bytes += added_bytes
        logger.error(
            "P2P load task %d %s; quarantining %d destination buffer(s) "
            "(%d bytes) out of the L1 allocator "
            "(total quarantined: %d buffer(s), %d bytes)",
            task_id,
            reason,
            len(objects),
            added_bytes,
            len(self._quarantined_objects),
            self._quarantined_bytes,
        )

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Read each key from the peer into its object.

        A cold connection is started asynchronously. The deadline includes
        connection setup. A key without a usable address, or a peer whose channel
        cannot be reached, yields a task whose result is a miss for every key.
        The lookup may still hit while the handshake to the peer is backed off,
        and only this adapter's keys miss.

        Args:
            keys: Keys to read, each with an address from a prior lookup.
            objects: The local objects to read into, one per key.

        Returns:
            The load task id.
        """
        deadline = time.monotonic() + self._config.load_timeout_s
        with self._load_lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            task = _LoadTask(keys, deadline, list(objects), [])
            self._load_tasks[task_id] = task
            if self._closing:
                return task_id
            for key in keys:
                addr = self._remote_addresses.get(key)
                if addr is None or not addr.is_valid():
                    return task_id
                task.remote_addresses.append(addr)
            task.handshake = self._channel.connect()
            if task.handshake.done():
                connection = task.handshake.result()
                if connection is not None:
                    self._submit_read(task, connection)
            return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Advance a pending handshake or read without waiting.

        Args:
            task_id: Load returned by ``submit_load_task``.

        Returns:
            The one-shot hit bitmap, or None if pending or already consumed.
        """
        with self._load_lock:
            task = self._load_tasks.get(task_id)
            if task is None:
                return None
            result = self._poll_load(task_id, task)
            if result is not None:
                self._channel.finish(task.handshake)
                del self._load_tasks[task_id]
            return result

    def _submit_read(self, task: _LoadTask, connection: _Connection) -> None:
        """Submit only while the original load budget still covers this read."""
        context, client = connection
        if not self._matches_registration(client, task.remote_addresses):
            self._channel.finish(task.handshake)
            task.handshake = None
            return
        try:
            local = context.get_transfer_channel_address(
                [(obj.shm_offset, obj.shm_byte_length) for obj in task.objects]
            )
            if time.monotonic() < task.deadline:
                task.read_task_id = client.submit_read(local, task.remote_addresses)
        except (RuntimeError, OSError, ValueError):
            # A refused submit has no DMA id. Do not retry on the next pulse.
            logger.exception(
                "P2P read submission failed for %s", self._config.peer_mq_server_url
            )
            self._channel.retire()
            self._channel.finish(task.handshake)
            task.handshake = None

    def _matches_registration(
        self, client: TransferChannelClient, addresses: list[TransferChannelAddress]
    ) -> bool:
        """Offsets are relative to the registration that granted them."""
        for address in addresses:
            if (
                address.registration_id
                and address.registration_id != client.remote_registration_id
            ):
                self._channel.retire()
                logger.warning(
                    "Stale registration for %s", self._config.peer_mq_server_url
                )
                return False
        return True

    def _poll_load(self, task_id: L2TaskId, task: _LoadTask) -> Bitmap | None:
        """Consume at most one result under the load lock."""
        if task.handshake is None or time.monotonic() >= task.deadline:
            if task.read_task_id is not None:
                self._quarantine_objects(task_id, task.objects, "timed out")
                self._channel.retire()
            return Bitmap(len(task.keys))
        if not task.handshake.done():
            return None
        connection = task.handshake.result()
        if connection is not None and task.read_task_id is None:
            self._submit_read(task, connection)
        if connection is None or task.read_task_id is None:
            return Bitmap(len(task.keys))

        _, client = connection
        try:
            result = client.query_status(task.read_task_id)
        except (RuntimeError, OSError, KeyError):
            logger.exception("P2P read status failed for load task %d", task_id)
            self._quarantine_objects(task_id, task.objects, "has unknown DMA status")
            self._channel.retire()
            return Bitmap(len(task.keys))
        if not result.is_finished():
            return None

        undrained_mask = getattr(result, "undrained_mask", None)
        if isinstance(undrained_mask, (list, tuple)) and undrained_mask:
            undrained = [
                obj
                for obj, is_undrained in zip(task.objects, undrained_mask, strict=True)
                if is_undrained
            ]
            self._quarantine_objects(task_id, undrained, "left DMA undrained")

        bitmap = Bitmap(len(task.keys))
        loaded_bytes = 0
        for i, succeeded in enumerate(result.succeeded_mask):
            if succeeded:
                bitmap.set(i)
                loaded_bytes += task.objects[i].shm_byte_length
        loaded_objects = bitmap.popcount()
        with self._loaded_lock:
            self._loaded_objects += loaded_objects
            self._loaded_bytes += loaded_bytes
        if not all(result.succeeded_mask):
            self._channel.retire()
        return bitmap

    # --------------------
    # Lifecycle / status
    # --------------------

    def get_memory_tags(self) -> MemoryTags:
        """Return the memory tags of this adapter: a peer's DRAM L1."""
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def report_status(self) -> dict[str, Any]:
        """Return peer health and task counts without waiting for a handshake.

        A store stays in flight during its handshake. Health reflects the
        last completed handshake and whether lookups are being skipped.

        Returns:
            Peer endpoints, health, consecutive handshake failures, in-flight
            task counts, write enablement and quarantined buffer statistics.
        """
        with self._loaded_lock:
            loaded_objects, loaded_bytes = self._loaded_objects, self._loaded_bytes
        handshake_failures = self._channel.failures
        with self._store_lock:
            in_flight_stores = len(self._store_tasks)
        with self._load_lock:
            in_flight_loads = len(self._load_tasks)
            quarantined_count = len(self._quarantined_objects)
            quarantined_bytes = self._quarantined_bytes
        status = super().report_status()
        return {
            **status,
            "is_healthy": status["is_healthy"] and handshake_failures == 0,
            "handshake_failures": handshake_failures,
            "type": "P2PL2Adapter",
            "peer_transfer_channel_server_url": (
                self._config.peer_transfer_channel_server_url
            ),
            "in_flight_loads": in_flight_loads,
            "loaded_objects": loaded_objects,
            "loaded_bytes": loaded_bytes,
            "write_enabled": self._config.write_enabled,
            "in_flight_stores": in_flight_stores,
            "quarantined_object_count": quarantined_count,
            "quarantined_bytes": quarantined_bytes,
        }

    def _stores_need_polling(self) -> bool:
        """Poll for store completions only when stores reach the peer."""
        return self._config.write_enabled

    def _on_reservation_answered(
        self,
        task_id: L2TaskId,
        keys: list[ObjectKey],
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> None:
        """Accept granted buffers and start the transfer if already connected.

        Args:
            task_id: The store the reservation belongs to.
            keys: The keys the reservation was requested for.
            reserve_future: The answered reservation request.

        Note:
            Runs on the thread that completed the request, normally the
            request client's receive thread. Never wait for a connection
            here. A late answer to a timed-out store returns granted buffers
            immediately instead of waiting for the peer's write TTL.
        """
        with self._store_lock:
            if self._closing:
                # The last owner may still be draining a handshake. Serialize
                # a late discard with the base class closing the RPC client.
                with self._lookup_lock:
                    if not self._closed:
                        self._discard_late_reservation(keys, reserve_future)
                return
            task = self._store_tasks.get(task_id)
            if task is None:
                self._discard_late_reservation(keys, reserve_future)
                return
            result = self._accept_reservation(task, reserve_future)
            if result is None:
                return
            self._channel.finish(task.handshake)
            del self._store_tasks[task_id]
            self._completed_store_tasks[task_id] = result
            self._store_efd.notify()

    def _discard_late_reservation(
        self,
        keys: list[ObjectKey],
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> None:
        """Tell the peer to drop the buffers of a reservation nobody will use.

        Args:
            keys: The keys the reservation was requested for.
            reserve_future: The reservation, answered after its store failed.
        """
        try:
            addresses = reserve_future.result()
        except REQUEST_FAILURES:
            # The request itself failed, so the peer reserved nothing.
            return
        reserved = []
        registration_id = ""
        for key, addr in zip(keys, addresses, strict=True):
            if addr.is_valid():
                reserved.append(key)
                registration_id = addr.registration_id
        if reserved:
            self._finish_write(reserved, [False] * len(reserved), registration_id)

    def _discard_reserved_buffers(self, task: _StoreTask) -> None:
        """Tell the peer to discard only the buffers it actually reserved."""
        self._finish_write(
            task.reserved_keys,
            [False] * len(task.reserved_keys),
            task.remote_addresses[0].registration_id,
        )

    def _finish_write(
        self, keys: list[ObjectKey], succeeded: list[bool], registration_id: str
    ) -> MessagingFuture[list[bool]]:
        """One reservation reply always belongs to one server registration."""
        if registration_id:
            return self._req_client.p2p_finish_write(keys, succeeded, registration_id)
        return self._req_client.p2p_finish_write(keys, succeeded)

    def _on_commit_answered(self, commit_future: MessagingFuture[list[bool]]) -> None:
        """Wake the store loop to collect a store whose commit was answered.

        Args:
            commit_future: The answered commit request.
        """
        with self._store_lock:
            if not self._closing:
                self._store_efd.notify()

    def _advance_store_task(self, task: _StoreTask, now: float) -> L2StoreResult | None:
        """Take one store as far as it can go without waiting.

        Args:
            task: The store to advance.
            now: ``time.monotonic()`` of this poll.

        Returns:
            The store's result once it is known, else None.
        """
        if task.commit_future is not None:
            return self._check_commit(task, task.commit_future, now)
        if task.handshake is None:
            return self._fail_store_if_expired(task, now, "reservation")
        return self._advance_transfer(task, task.handshake, now)

    def _accept_reservation(
        self,
        task: _StoreTask,
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> L2StoreResult | None:
        """Keep the granted address pairs until the shared handshake resolves.

        Args:
            task: The store whose reservation was answered.
            reserve_future: The answered reservation request.

        Returns:
            A failure if the reservation or handshake failed, no buffers
            were reserved, or the store expired before submission. Otherwise
            None while connecting or writing.
        """
        try:
            addresses = reserve_future.result()
        except REQUEST_FAILURES:
            logger.exception(
                "P2P store to %s failed: the reservation request failed",
                self._config.peer_mq_server_url,
            )
            return L2StoreResult(False, 0)

        for key, obj, addr in zip(task.keys, task.objects, addresses, strict=True):
            if addr.is_valid():
                task.reserved_keys.append(key)
                task.sources.append(obj)
                task.remote_addresses.append(addr)
        if not task.reserved_keys:
            logger.debug(
                "P2P store to %s failed: the peer reserved none of %d keys",
                self._config.peer_mq_server_url,
                len(task.keys),
            )
            return L2StoreResult(False, 0)

        now = time.monotonic()
        expired = self._fail_store_if_expired(task, now, "reservation")
        if expired is not None:
            self._discard_reserved_buffers(task)
            return expired
        task.handshake = self._channel.connect()
        return self._advance_transfer(task, task.handshake, now)

    def _advance_transfer(
        self, task: _StoreTask, handshake: _Handshake, now: float
    ) -> L2StoreResult | None:
        """Poll a shared attempt and submit once, or poll an existing write."""
        if not handshake.done():
            expired = self._fail_store_if_expired(task, now, "handshake")
            if expired is not None:
                self._discard_reserved_buffers(task)
            return expired
        connection = handshake.result()
        if connection is None:
            self._discard_reserved_buffers(task)
            return L2StoreResult(False, 0)
        context, client = connection
        if task.write_task_id is not None:
            return self._check_write(task, client, task.write_task_id, now)
        if not self._matches_registration(client, task.remote_addresses):
            # Avoid sending an obsolete grant to a different registration.
            return L2StoreResult(False, 0)
        try:
            local = context.get_transfer_channel_address(
                [(obj.shm_offset, obj.shm_byte_length) for obj in task.sources]
            )
            expired = self._fail_store_if_expired(task, time.monotonic(), "handshake")
            if expired is None:
                task.write_task_id = client.submit_write(local, task.remote_addresses)
                return None
        except (RuntimeError, OSError, ValueError):
            logger.exception(
                "P2P write submission failed for %s", self._config.peer_mq_server_url
            )
            self._channel.retire()
            self._discard_reserved_buffers(task)
            return L2StoreResult(False, 0)
        self._discard_reserved_buffers(task)
        return expired

    def _protect_write_sources(self, sources: list[MemoryObj]) -> None:
        """The store controller releases its read locks on failure, even mid-DMA."""
        for obj in sources:
            obj.pin()
        self._channel.retire()

    def _check_write(
        self,
        task: _StoreTask,
        client: TransferChannelClient,
        write_task_id: int,
        now: float,
    ) -> L2StoreResult | None:
        """Once the transfer finished, tell the peer what to commit."""
        try:
            result = client.query_status(write_task_id)
        except (RuntimeError, OSError, KeyError):
            # The transport may already have consumed the id. Do not poll it
            # twice or let the peer reuse a target that might still be live.
            logger.exception("P2P write status failed for transfer %d", write_task_id)
            self._protect_write_sources(task.sources)
            return L2StoreResult(False, 0)
        if not result.is_finished():
            expired = self._fail_store_if_expired(task, now, "transfer")
            if expired is not None:
                try:
                    stopped = client.cancel(write_task_id)
                except (RuntimeError, OSError, KeyError):
                    logger.exception("Cannot cancel P2P write %d", write_task_id)
                    stopped = False
                if stopped:
                    self._discard_reserved_buffers(task)
                else:
                    self._protect_write_sources(task.sources)
            return expired

        if any(result.undrained_mask):
            drained_keys = []
            succeeded = []
            live = []
            for key, obj, ok, pending in zip(
                task.reserved_keys,
                task.sources,
                result.succeeded_mask,
                result.undrained_mask,
                strict=True,
            ):
                if pending:
                    live.append(obj)
                else:
                    drained_keys.append(key)
                    succeeded.append(ok)
            self._protect_write_sources(live)
            if drained_keys:
                self._finish_write(
                    drained_keys, succeeded, task.remote_addresses[0].registration_id
                )
            return L2StoreResult(False, 0)

        if not all(result.succeeded_mask):
            self._channel.retire()
        # The peer keeps the keys that were written and drops the rest, but
        # the task only succeeds if every one of its keys made it.
        future = self._finish_write(
            task.reserved_keys,
            result.succeeded_mask,
            task.remote_addresses[0].registration_id,
        )
        if len(task.reserved_keys) < len(task.keys) or not all(result.succeeded_mask):
            logger.debug(
                "P2P store to %s failed: %d of %d keys were written",
                self._config.peer_mq_server_url,
                sum(result.succeeded_mask),
                len(task.keys),
            )
            return L2StoreResult(False, 0)
        task.commit_future = future
        future.add_done_callback(self._on_commit_answered)
        return None

    def _check_commit(
        self,
        task: _StoreTask,
        commit_future: MessagingFuture[list[bool]],
        now: float,
    ) -> L2StoreResult | None:
        """Once the peer answered the commit, report the store's result."""
        if not commit_future.query():
            return self._fail_store_if_expired(task, now, "commit")
        try:
            committed = commit_future.result()
        except REQUEST_FAILURES:
            logger.exception(
                "P2P store to %s failed: the commit request failed",
                self._config.peer_mq_server_url,
            )
            return L2StoreResult(False, 0)
        if not all(committed):
            logger.warning(
                "P2P store to %s failed: the peer committed %d of %d keys",
                self._config.peer_mq_server_url,
                sum(committed),
                len(task.keys),
            )
            return L2StoreResult(False, 0)
        return L2StoreResult(True, sum(obj.shm_byte_length for obj in task.objects))

    def _fail_store_if_expired(
        self, task: _StoreTask, now: float, step: str
    ) -> L2StoreResult | None:
        """Return a failure when the store's deadline passed, else None."""
        if now < task.deadline:
            return None
        logger.warning(
            "P2P store to %s timed out waiting for the %s",
            self._config.peer_mq_server_url,
            step,
        )
        return L2StoreResult(False, 0)

    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
        started_at: float,
    ) -> Bitmap:
        """Cache each hit's transfer address for the following load."""
        bitmap = Bitmap(len(keys))
        for i, (key, addr) in enumerate(zip(keys, addresses, strict=True)):
            if addr.is_valid():
                bitmap.set(i)
                self._remote_addresses[key] = addr
                self._locked_lookups[key] = self._locked_lookups.get(key, 0) + 1
        return bitmap


# Self-register config type and adapter factory
register_l2_adapter_type("p2p", P2PL2AdapterConfig)


def _create_p2p_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create a P2PL2Adapter from config (l1_memory_desc is unused)."""
    return P2PL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("p2p", _create_p2p_adapter)

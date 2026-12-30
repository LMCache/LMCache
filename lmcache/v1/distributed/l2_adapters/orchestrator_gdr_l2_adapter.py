# SPDX-License-Identifier: Apache-2.0
"""Use a memory orchestrator's region as a P2P peer (prototype).

To an MP server a memory orchestrator and its memory node
(``lmcache.v1.memory_orchestrator.memory_node``) are one more peer: the
orchestrator answers the peer's lookup, unlock and write-reservation calls,
and the memory node is the peer's transfer channel. So the peer adapters are
used unchanged, with :class:`OrchestratorPeerClient` in place of the peer RPC
client:

- role ``borrow`` is ``p2p_gdr``: a lookup hit is lent to the shadow L1 and
  read from the memory node straight into GPU memory.
- role ``store`` is ``p2p`` with writes enabled: it copies objects from the
  local L1 into the region.

The storage manager ties an adapter to one L1, so a server that stores and
borrows lists the adapter twice, with different ``client_id`` values: role
``store`` first (it can create the transfer channel), then role ``borrow``.
"""

# Standard
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar, cast
import time

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter import (
    GdrPeerL2Adapter,
    GdrPeerL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2Adapter
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.transfer_channel import (
    get_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.memory_orchestrator.api import (
    ReadRequest,
    ReadStatus,
    TokenStatus,
    WireLayout,
    WriteRequest,
    WriteStatus,
)
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.futures import MessagingFuture

T = TypeVar("T")
ROLE_BORROW = "borrow"
ROLE_STORE = "store"
# Seconds one store may take before it fails.
_STORE_TIMEOUT_S = 30.0
_NO_ADDRESS = TransferChannelAddress(offset=-1, size=0)


class OrchestratorGdrL2AdapterConfig(GdrPeerL2AdapterConfig):
    """Config of a peer adapter whose peer is a memory orchestrator's region.

    Args:
        orchestrator_url: ``HOST:PORT`` of the region's orchestrator.
        region_id: The orchestrator's region.
        memory_node_url: ``HOST:PORT`` of the memory node's transfer channel.
        client_id: Identity of this adapter at the orchestrator, stable
            across restarts and different for each adapter.
        role: ``borrow`` or ``store``.
        load_timeout_s: Deadline of one read from the memory node.
        transfer_listen_url: ``HOST:PORT`` the transfer channel binds if the
            server has none yet.
        transfer_advertise_url: ``HOST:PORT`` that channel advertises;
            defaults to ``transfer_listen_url``.

    Raises:
        ValueError: If the role is unknown.
    """

    def __init__(
        self,
        orchestrator_url: str,
        region_id: str,
        memory_node_url: str,
        client_id: str,
        *,
        role: str = ROLE_BORROW,
        load_timeout_s: float = 10.0,
        transfer_listen_url: str = "",
        transfer_advertise_url: str = "",
    ) -> None:
        if role not in (ROLE_BORROW, ROLE_STORE):
            raise ValueError(
                f"role must be {ROLE_BORROW!r} or {ROLE_STORE!r}, got {role!r}"
            )
        super().__init__(
            peer_mq_server_url=orchestrator_url,
            peer_transfer_channel_server_url=memory_node_url,
            load_timeout_s=load_timeout_s,
            write_enabled=role == ROLE_STORE,
            store_timeout_s=_STORE_TIMEOUT_S,
        )
        self.region_id = region_id
        self.client_id = client_id
        self.role = role
        self.transfer_listen_url = transfer_listen_url
        self.transfer_advertise_url = transfer_advertise_url or transfer_listen_url

    @classmethod
    def from_dict(cls, d: dict) -> "OrchestratorGdrL2AdapterConfig":
        """Build the config from its fields.

        Raises:
            ValueError: If a required field is missing or a value is invalid.
        """
        optional = (
            "role",
            "load_timeout_s",
            "transfer_listen_url",
            "transfer_advertise_url",
        )
        try:
            return cls(
                d["orchestrator_url"],
                d["region_id"],
                d["memory_node_url"],
                d["client_id"],
                **{name: d[name] for name in optional if name in d},
            )
        except (KeyError, TypeError) as e:
            raise ValueError(f"Invalid orchestrator_gdr config: {e}") from e

    @classmethod
    def help(cls) -> str:
        """Return the fields of the orchestrator-backed adapter."""
        return (
            "Orchestrator GPU-direct adapter config fields:\n"
            "- orchestrator_url (str): memory orchestrator HOST:PORT (required)\n"
            "- region_id (str): the orchestrator's region (required)\n"
            "- memory_node_url (str): memory node transfer HOST:PORT (required)\n"
            "- client_id (str): stable identity, one per role (required)\n"
            "- role (str): borrow (lookup and load) or store (default borrow)\n"
            "- load_timeout_s (float): deadline of one read (default 10)\n"
            "- transfer_listen_url (str): HOST:PORT to bind if no channel exists\n"
            "- transfer_advertise_url (str): HOST:PORT that channel advertises"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return ``(DRAM, SHADOW)`` for role ``borrow``, whose tags select
        NIC DMA, and ``(DRAM, LOCAL)`` for role ``store``."""
        residency = (
            MemoryResidency.SHADOW
            if self.role == ROLE_BORROW
            else MemoryResidency.LOCAL
        )
        return (MemoryTags(MemorySegment.DRAM, residency),)


class OrchestratorPeerClient(P2PClient):
    """The peer RPCs, answered by a memory orchestrator.

    A peer's read lock is a read lease and its write reservation a write
    token. A peer drops a read lock after its read TTL; the orchestrator
    never does, so a lease not unlocked within ``config.read_ttl_s`` is
    returned here. Every call runs on one worker thread, in order.

    Args:
        config: The orchestrator, the region, this client's identity and role.

    Raises:
        RuntimeError: If the region needs a reset, or no transfer channel
            exists.
        ValueError: If the region's alignment differs from the local L1's.
        OrchestratorError: If the orchestrator cannot be reached.
    """

    def __init__(self, config: OrchestratorGdrL2AdapterConfig) -> None:
        # The parent's constructor would open a channel to a peer MP server.
        self._lookups_enabled = config.role == ROLE_BORROW
        self._read_ttl_s = config.read_ttl_s
        # Worker-thread state. Lookup results by task id; per key, the leases
        # not unlocked yet; every lease in grant order, for expiry; per key,
        # the token of the write in flight.
        self._lookups: dict[int, list[TransferChannelAddress]] = {}
        self._next_lookup = 0
        self._leases: dict[ObjectKey, deque[bytes]] = {}
        self._lease_order: deque[tuple[float, ObjectKey, bytes]] = deque()
        self._write_tokens: dict[ObjectKey, bytes] = {}
        self._client = MemoryOrchestratorClient(
            config.peer_mq_server_url, config.region_id, config.client_id
        )
        try:
            contract = self._client.describe_region()
            if contract.reset_required:
                raise RuntimeError(
                    f"Region {config.region_id!r} needs an offline reset"
                )
            # A remote address is indexed with the local alignment.
            local_align = get_transfer_channel_context().align_bytes
            if local_align != contract.alignment_bytes:
                raise ValueError(
                    f"Region alignment {contract.alignment_bytes} differs from the "
                    f"transfer channel's L1 alignment {local_align}"
                )
            # This server reaches the region only through the memory node,
            # which maps all of it, so the contract's own values are echoed.
            self._client.register(
                layout_fingerprint=contract.layout_fingerprint,
                mapped_bytes=contract.capacity_bytes,
                visibility_mode=contract.visibility_mode,
            )
        except Exception:
            self._client.close()
            raise
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="orchestrator-peer")

    def p2p_lookup_and_lock(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> MessagingFuture[int]:
        """Lease the keys; the task id is answered once the result is ready."""
        return self._call(self._lookup, keys)

    def p2p_query_lookup_results(
        self, task_id: int
    ) -> MessagingFuture[list[TransferChannelAddress] | None]:
        """Return a lookup's extents once; a miss has no valid address."""
        return self._call(self._lookups.pop, task_id, None)

    def p2p_unlock_objects(self, keys: list[ObjectKey]) -> MessagingFuture[None]:
        """Return the oldest lease of each key."""
        return self._call(self._unlock, keys)

    def p2p_reserve_write(
        self, keys: list[ObjectKey], layout_desc: MemoryLayoutDesc
    ) -> MessagingFuture[list[TransferChannelAddress]]:
        """Reserve an extent per key; a key already stored or busy gets none."""
        return self._call(self._reserve_write, keys, layout_desc)

    def p2p_finish_write(
        self, keys: list[ObjectKey], succeeded: list[bool]
    ) -> MessagingFuture[list[bool]]:
        """Commit the written keys, abort the others, and report residency."""
        return self._call(self._finish_write, keys, succeeded)

    def probe(self) -> MessagingFuture[None]:
        """Answer at once: a failed lookup is only a miss here."""
        return self._call(lambda: None)

    def close(self) -> None:
        """Finish the queued calls, then close this client at the orchestrator."""
        self._pool.shutdown()
        self._client.close()

    def _call(self, fn: Callable[..., T], *args: Any) -> MessagingFuture[T]:
        """Run ``fn`` on the worker thread; a failure is a request failure."""
        future: MessagingFuture[T] = MessagingFuture()

        def run() -> None:
            try:
                result = fn(*args)
            # Every orchestrator failure becomes what a peer RPC raises.
            except Exception as exc:
                future.set_exception(MPRequestError("ORCHESTRATOR", str(exc)))
            else:
                future.set_result(result)

        self._pool.submit(run)
        return future

    def _lookup(self, keys: list[ObjectKey]) -> int:
        self._return_expired_leases()
        addresses = [_NO_ADDRESS] * len(keys)
        if self._lookups_enabled and keys:
            grants = self._client.reserve_read([ReadRequest(key, 1) for key in keys])
            now = time.monotonic()
            for i, (key, grant) in enumerate(zip(keys, grants, strict=True)):
                if grant.status is not ReadStatus.READ_GRANTED:
                    continue
                token = grant.leases[0]
                self._leases.setdefault(key, deque()).append(token)
                self._lease_order.append((now, key, token))
                addresses[i] = TransferChannelAddress(
                    offset=cast(Any, grant.handle).offset, size=grant.payload_bytes
                )
        self._next_lookup += 1
        self._lookups[self._next_lookup] = addresses
        return self._next_lookup

    def _unlock(self, keys: list[ObjectKey]) -> None:
        tokens = [self._leases[key].popleft() for key in keys if self._leases.get(key)]
        if tokens:
            self._client.finish_read(tokens)

    def _return_expired_leases(self) -> None:
        """Return the leases the adapter stopped tracking at the read TTL."""
        expired = []
        limit = time.monotonic() - self._read_ttl_s
        while self._lease_order and self._lease_order[0][0] < limit:
            _, key, token = self._lease_order.popleft()
            held = self._leases.get(key)
            if held and token in held:
                held.remove(token)
                expired.append(token)
            if not held:
                self._leases.pop(key, None)
        if expired:
            self._client.finish_read(expired)

    def _reserve_write(
        self, keys: list[ObjectKey], layout_desc: MemoryLayoutDesc
    ) -> list[TransferChannelAddress]:
        size = get_size_bytes(layout_desc.shapes, layout_desc.dtypes)
        layout = WireLayout(
            shapes=tuple(tuple(shape) for shape in layout_desc.shapes),
            dtypes=tuple(
                str(dtype).removeprefix("torch.") for dtype in layout_desc.dtypes
            ),
        )
        grants = self._client.reserve_write(
            [WriteRequest(key, size, layout) for key in keys]
        )
        addresses = [_NO_ADDRESS] * len(keys)
        for i, (key, grant) in enumerate(zip(keys, grants, strict=True)):
            if grant.status is WriteStatus.WRITE_GRANTED:
                self._write_tokens[key] = cast(bytes, grant.token)
                addresses[i] = TransferChannelAddress(
                    offset=cast(Any, grant.handle).offset, size=size
                )
        return addresses

    def _finish_write(self, keys: list[ObjectKey], succeeded: list[bool]) -> list[bool]:
        tokens = [self._write_tokens.pop(key) for key in keys]
        written = [t for t, ok in zip(tokens, succeeded, strict=True) if ok]
        failed = [t for t, ok in zip(tokens, succeeded, strict=True) if not ok]
        if failed:
            self._client.abort_write(failed)
        statuses = iter(self._client.finish_write(written) if written else ())
        return [ok and next(statuses) is TokenStatus.OK for ok in succeeded]


class OrchestratorGdrL2Adapter(GdrPeerL2Adapter):
    """``p2p_gdr`` whose peer is a memory orchestrator and its memory node."""

    def _create_peer_client(self) -> P2PClient:
        return OrchestratorPeerClient(
            cast(OrchestratorGdrL2AdapterConfig, self._config)
        )


class OrchestratorStoreL2Adapter(P2PL2Adapter):
    """Write-enabled ``p2p`` whose peer is a memory orchestrator's region."""

    def _create_peer_client(self) -> P2PClient:
        return OrchestratorPeerClient(
            cast(OrchestratorGdrL2AdapterConfig, self._config)
        )


def _create_orchestrator_gdr_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create the role's peer adapter, and the transfer channel if P2P did not.

    Raises:
        RuntimeError: If there is no transfer channel and the config or the
            L1 does not allow creating one.
    """
    config = cast(OrchestratorGdrL2AdapterConfig, config)
    try:
        get_transfer_channel_context()
    except RuntimeError:
        if not config.transfer_listen_url or l1_memory_desc is None:
            raise RuntimeError(
                "orchestrator_gdr needs a transfer channel: enable P2P, or list "
                "a role=store adapter with transfer_listen_url before this one"
            ) from None
        # The MP server deletes the context at shutdown.
        initialize_transfer_channel_context(
            "nixl",
            l1_memory_desc,
            listen_url=config.transfer_listen_url,
            advertise_url=config.transfer_advertise_url,
        )
    if config.role == ROLE_BORROW:
        return OrchestratorGdrL2Adapter(config)
    return OrchestratorStoreL2Adapter(config)


register_l2_adapter_type("orchestrator_gdr", OrchestratorGdrL2AdapterConfig)
register_l2_adapter_factory("orchestrator_gdr", _create_orchestrator_gdr_adapter)

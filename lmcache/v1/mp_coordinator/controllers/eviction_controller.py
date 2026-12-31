# SPDX-License-Identifier: Apache-2.0
"""Fleet-wide per-``cache_salt`` L2 eviction control loop.

See ``docs/design/v1/mp_coordinator/usage_and_eviction.md``.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, cast
import asyncio
import contextlib

# Third Party
import httpx
import msgspec

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    EncodedObjectKey,
    ObjectKey,
    ObjectKeyIdentity,
    Tier,
)
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.eviction_policy.isolated_lru import (
    IsolatedLRUEvictionPolicy,
)
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.controllers.base import (
    Controller,
    ControllerRuntime,
)
from lmcache.v1.mp_coordinator.controllers.eviction_http_api import build_routers
from lmcache.v1.mp_coordinator.http_routes import HttpRoutes
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import CacheEventConsumer
from lmcache.v1.mp_coordinator.persistence.durable_component import (
    Durability,
    DurableComponent,
    PersistenceType,
)
from lmcache.v1.mp_coordinator.utils.http import instance_url
from lmcache.v1.mp_coordinator.views.instance_registry import InstanceRegistry
from lmcache.v1.mp_coordinator.views.usage_manager import CacheUsageManager
from lmcache.v1.multiprocess.cache_control.object_service import (
    MAX_DELETE_BATCH,
)

if TYPE_CHECKING:
    # Third Party
    from fastapi import APIRouter

    # First Party
    from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
    from lmcache.v1.mp_coordinator.discovery import Registry
    from lmcache.v1.mp_coordinator.views.base import View
    from lmcache.v1.mp_coordinator.views.instance_registry import InstanceRegistry

logger = init_logger(__name__)


@dataclass(frozen=True)
class PinnedKey:
    """One L2-pinned key and how many pins hold it.

    Attributes:
        key: The pinned key.
        pin_count: Active pins on the key. ``unpin`` lowers it by one per
            call; ``drop_pins`` removes the key outright.
    """

    key: ObjectKey
    pin_count: int


class FleetEvictionController(
    Controller, CacheEventConsumer, Durability, DurableComponent, HttpRoutes
):
    """Per-``cache_salt`` L2 eviction controller for the fleet.

    Owns the quota registry it enforces (exposed for the ``/quota``
    endpoints) and reads the fleet usage view on the ``l2`` tier.
    :meth:`run` drives the loop, :meth:`execute_evictions` one pass of it.

    Args:
        usage_manager: The fleet usage view. A consumer in its own
            right, registered on the broadcaster **before** this
            controller so it has accounted a batch by the time
            :meth:`consume` reads sizes from it.
        registry: The fleet membership view; supplies the address a
            victim's DELETE is sent to.
        eviction_ratio: Fraction of tracked keys to evict per cycle.
        trigger_watermark: Eviction fires when usage reaches this
            fraction of the quota.
        check_interval: Seconds between sweeps. Zero runs no loop.
        token_delete_optional_tags: Tags that token-addressed deletes can omit.
    """

    def __init__(
        self,
        usage_manager: CacheUsageManager,
        registry: InstanceRegistry,
        eviction_ratio: float = 0.5,
        trigger_watermark: float = 1.0,
        check_interval: float = 0.0,
        *,
        token_delete_optional_tags: frozenset[str] = frozenset(),
    ) -> None:
        self._quota_manager = QuotaManager()
        self._usage_manager = usage_manager
        self._registry = registry
        self._eviction_ratio = max(0.0, min(1.0, eviction_ratio))
        self._trigger_watermark = trigger_watermark
        self._check_interval = check_interval
        self._token_delete_optional_tags = token_delete_optional_tags
        self._policy = IsolatedLRUEvictionPolicy()
        self._in_flight_dispatches: set[asyncio.Task] = set()
        self._pin_counts: dict[ObjectKey, int] = {}

    @property
    def quota(self) -> QuotaManager:
        """The budgets this controller enforces."""
        return self._quota_manager

    @property
    def policy(self) -> EvictionPolicy:
        """The eviction policy, persisted as a durable component.

        What it stores is the policy's business: an ordering-based policy
        carries its order, one that derives everything from the keys
        carries nothing.
        """
        return self._policy

    def consume(self, batch: CacheEventBatch) -> None:
        """Apply one gate-admitted batch to the LRU.

        Stores reach the policy ordered by prompt (see
        :func:`_order_stored_keys`), accesses in emission order (their
        entries carry no token offsets). The policy can then put a prompt's
        later chunks nearest the LRU head: evicting a chunk strands every
        chunk after it, since chunk hashes are prefix-chained. Of two
        prompts stored in one batch, the earlier one stays nearer the head.

        A delete drops the key from the LRU only once its **last** L2
        placement is gone: usage is per placement, so while another copy
        still holds bytes the key must stay evictable, or those bytes
        could exceed quota with nothing for the planner to select. That
        size read is correct because the usage view consumed the same
        batch first, which registration order in ``create_app``
        guarantees.

        Args:
            batch: The admitted batch; other tiers are ignored.
        """
        if batch.tier != Tier.L2:
            return
        # The policy walks each call's keys in reverse, so a prompt's last
        # chunk is the first of its chunks to be evicted.
        if batch.event_type == CacheEventType.STORE:
            self.on_store(_order_stored_keys(batch.entries))
            return
        keys = [entry.key.to_object_key() for entry in batch.entries]
        if batch.event_type == CacheEventType.ACCESS:
            self.on_lookup(keys)
        elif batch.event_type == CacheEventType.DELETE:
            for key in keys:
                if self._usage_manager.get_key_bytes(Tier.L2, key) == 0:
                    self.on_remove(key)

    def fence_instance(self, instance_id: str) -> None:
        """No-op: fencing voids L1 only, and this controller's LRU
        tracks L2 keys, which outlive the reporting process.

        Args:
            instance_id: The restarted or departed instance (unused).
        """

    def on_store(self, keys: list[ObjectKey]) -> None:
        """Register stored keys in the LRU (bytes go to the usage view).

        Args:
            keys: Keys in chunk order, the most recent prompt first; the
                policy puts the last one nearest the LRU head.
        """
        self._policy.on_keys_created(keys)

    def on_lookup(self, keys: list[ObjectKey]) -> None:
        """Touch ``keys`` in the LRU (move to MRU end), in chunk order.

        Args:
            keys: Keys in emission order, as for :meth:`on_store`.
        """
        self._policy.on_keys_touched(keys)

    def on_remove(self, key: ObjectKey) -> None:
        """Drop ``key`` from the LRU (bytes go to the usage view)."""
        self._policy.on_keys_removed([key])

    def pin(self, keys: list[ObjectKey]) -> None:
        """Increment the pin count of each chunk ``keys`` name, excluding it
        from eviction.

        A pin covers the key's chunk in every object group and on every rank
        of its world size (see :func:`_pinned_chunk_key`). Each chunk counts
        once per call, however many of its keys the call names: a tokens-form
        pin names a chunk once per rank, and one unpin must release it.
        """
        for chunk_key in dict.fromkeys(map(_pinned_chunk_key, keys)):
            self._pin_counts[chunk_key] = self._pin_counts.get(chunk_key, 0) + 1

    def unpin(self, keys: list[ObjectKey]) -> None:
        """Decrement the pin count of each chunk ``keys`` name, once per call,
        floored at 0."""
        for chunk_key in dict.fromkeys(map(_pinned_chunk_key, keys)):
            count = self._pin_counts.get(chunk_key, 0)
            if count <= 1:
                self._pin_counts.pop(chunk_key, None)
            else:
                self._pin_counts[chunk_key] = count - 1

    @classmethod
    def from_config(
        cls,
        config: "MPCoordinatorConfig",
        views: "Registry[View]",
    ) -> "FleetEvictionController":
        """Build the controller from configuration and the fleet's views.

        The usage view comes from the registry rather than being made
        here: the coordinator has exactly one, and the eviction plan is
        only correct if it reads the same bytes the fleet reported.

        Args:
            config: The coordinator configuration.
            views: The fleet's read models.

        Returns:
            The configured fleet eviction controller.

        Raises:
            ValueError: The configured optional tags are not a list of names.
        """
        optional_tags = config.extra_config.get("token_delete_optional_tags", [])
        if not isinstance(optional_tags, list) or any(
            not isinstance(tag, str) or not tag for tag in optional_tags
        ):
            raise ValueError("token_delete_optional_tags must be a list of tag names")
        return cls(
            usage_manager=views.get(CacheUsageManager),
            registry=views.get(InstanceRegistry),
            eviction_ratio=config.eviction_ratio,
            trigger_watermark=config.trigger_watermark,
            check_interval=config.eviction_check_interval,
            token_delete_optional_tags=frozenset(optional_tags),
        )

    def resolve_token_delete_optional_tags(
        self, override: list[str] | None
    ) -> frozenset[str]:
        """Pick the optional tags for one token-addressed delete.

        Args:
            override: The request's list of names, or None to use the startup
                default. An empty list requests exact matching.

        Returns:
            The names that can be omitted from the token query.
        """
        return (
            self._token_delete_optional_tags
            if override is None
            else frozenset(override)
        )

    def get_routers(self) -> tuple[APIRouter, ...]:
        """Return the ``/quota``, ``/cache/pins`` and ``/cache/delete``
        endpoints, bound to this controller.

        They act on state only this controller holds, so they are built around
        it rather than resolving it per request -- and go away with it when an
        operator leaves it unbuilt, rather than lingering as paths that cannot
        answer.
        """
        return build_routers(self)

    def get_durable_components(self) -> tuple[DurableComponent, ...]:
        """Return the state this controller owns that must outlive the process.

        Each carries its own ``persistence_type``, so a caller routes
        them without knowing what this controller is made of.

        Returns:
            The pin table (this object), the quota limits, and the policy.
        """
        return (self, self._quota_manager, self._policy)

    @property
    def persistence_type(self) -> PersistenceType:
        """Pins are operator intent; nothing else can reconstruct them."""
        return PersistenceType.METADATA

    @property
    def name(self) -> str:
        """Name of the pin table's section in the metadata document."""
        return "pins"

    def capture(self) -> Mapping[str, object]:
        """Return the pin table in its durable form.

        Returns:
            ``{"entries": [{"key": <EncodedObjectKey fields>, "count":
            int}]}``.
        """
        return {
            "entries": [
                {"key": asdict(key.to_encoded_object_key()), "count": count}
                for key, count in self._pin_counts.items()
            ]
        }

    def restore(self, state: Mapping[str, object]) -> None:
        """Replace the pin table with a captured one.

        The document is the coordinator's own, so values are taken as
        written.

        A document saved while pins were per group or per rank can hold
        several entries for one chunk. Entries for different groups were
        separate pin calls, so their counts add up; entries for different
        ranks were written by the same calls (one key per rank), so they
        load as the largest of their counts, not the sum.

        Args:
            state: A :meth:`capture` value, as decoded from the
                metadata document — see there for the shape; non-positive
                counts are dropped.
        """
        entries = cast("list[Mapping[str, object]]", state["entries"])
        counts_per_group: dict[tuple[ObjectKey, int], int] = {}
        for key, count in (_decode_pin(entry) for entry in entries):
            if count > 0:
                group = (_pinned_chunk_key(key), key.object_group_id)
                counts_per_group[group] = max(counts_per_group.get(group, 0), count)
        pin_counts: dict[ObjectKey, int] = {}
        for (chunk_key, _), count in counts_per_group.items():
            pin_counts[chunk_key] = pin_counts.get(chunk_key, 0) + count
        self._pin_counts = pin_counts

    def filter_unpinned(self, keys: list[ObjectKey]) -> list[ObjectKey]:
        """Return the subset of ``keys`` with no active L2 pin, in input order.

        Used by non-force delete to skip L2-pinned keys.
        """
        return [key for key in keys if _pinned_chunk_key(key) not in self._pin_counts]

    def drop_pins(self, keys: list[ObjectKey]) -> None:
        """Remove each key from the L2 pin set (used by force delete; idempotent)."""
        for key in keys:
            self._pin_counts.pop(_pinned_chunk_key(key), None)

    def list_pins(
        self, cache_salt: str, model_name: str, offset: int, limit: int
    ) -> tuple[int, list[PinnedKey]]:
        """Page through the L2 pin table.

        Keys come back in the order they were first pinned. Pins taken
        between two page reads can shift later pages by one.

        Args:
            cache_salt: Keep keys with this salt. Empty keeps every salt.
            model_name: Keep keys for this model. Empty keeps every model.
            offset: Matching keys to skip.
            limit: Maximum keys to return.

        Returns:
            The number of keys matching the filters, and the requested page.
        """
        matching = [
            PinnedKey(key=key, pin_count=count)
            for key, count in self._pin_counts.items()
            if (not cache_salt or key.cache_salt == cache_salt)
            and (not model_name or key.model_name == model_name)
        ]
        return len(matching), matching[offset : offset + limit]

    def compute_eviction_plan(self) -> dict[str, list[ObjectKey]]:
        """Select eviction candidates per ``cache_salt``.

        Salts over ``watermark * quota`` get ``eviction_ratio`` of
        their LRU keys; a quota of ``0`` means full eviction. Salts
        without an explicit quota use the registry's default limit
        (``QuotaManager.effective_limit_bytes``): until the external
        quota controller sets one (``PUT /quota/config``), the
        coordinator will not start evicting unquota'd salts.
        """
        tracked_salts = self._policy.get_tracked_salts()
        eviction_plan: dict[str, list[ObjectKey]] = {}

        for cache_salt in tracked_salts:
            current_bytes = self._usage_manager.get_salt_bytes(Tier.L2, cache_salt)
            if current_bytes <= 0:
                continue
            limit = self._quota_manager.effective_limit_bytes(cache_salt)
            if limit is None:
                # No explicit quota and no default configured yet —
                # exempt until the quota controller arms enforcement.
                continue
            if current_bytes < self._trigger_watermark * limit:
                continue

            effective_ratio = 1.0 if limit == 0 else self._eviction_ratio
            actions = self._policy.get_eviction_actions(
                effective_ratio,
                cache_salt=cache_salt,
                key_eligible_filter=lambda key: (
                    _pinned_chunk_key(key) not in self._pin_counts
                ),
            )
            keys_to_evict: list[ObjectKey] = []
            for action in actions:
                keys_to_evict.extend(action.keys)

            if keys_to_evict:
                eviction_plan[cache_salt] = keys_to_evict
                evict_bytes = sum(
                    self._usage_manager.get_key_bytes(Tier.L2, k) for k in keys_to_evict
                )
                logger.info(
                    "Eviction plan for cache_salt=%r: %d keys "
                    "(%d bytes) to free; usage=%d, quota=%d, "
                    "watermark=%.2f, ratio=%.2f",
                    cache_salt,
                    len(keys_to_evict),
                    evict_bytes,
                    current_bytes,
                    limit,
                    self._trigger_watermark,
                    effective_ratio,
                )

        return eviction_plan

    @asynccontextmanager
    async def run(self, runtime: ControllerRuntime) -> AsyncIterator[None]:
        """Sweep on a cadence while the app serves, then drain.

        A dispatch is fire-and-forget, so one the last sweep launched
        would otherwise die with the process; the exit half waits for it.

        Args:
            runtime: Supplies the client for the outbound DELETEs and the
                runner the sweep loop is started on (as ``eviction``).
        """
        task: asyncio.Task | None = None
        if self._check_interval > 0:
            task = runtime.background_loops.start(
                "eviction",
                self._check_interval,
                lambda: self.execute_evictions(runtime.http_client),
            )
        else:
            logger.debug("Eviction loop disabled (check_interval=0)")
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await self.wait_for_in_flight_dispatches()

    async def execute_evictions(
        self,
        http_client: httpx.AsyncClient,
    ) -> dict[str, list[ObjectKey]]:
        """Compute the plan and fire-and-forget ``DELETE /cache/objects``
        to one random registered MP server.

        Keys are chunked at ``MAX_DELETE_BATCH`` because the MP endpoint
        rejects a larger single request with HTTP 400. Returns as soon as
        the dispatch tasks are spawned; the LRU clears only when the
        matching ``delete`` event comes back on the cache-event stream.
        At-least-once, safe because the delete is idempotent.

        Args:
            http_client: Client for the outbound DELETE requests.

        Returns:
            The plan dispatched, keyed by ``cache_salt``; empty when
            there was nothing to evict or no server to send it to.
        """
        plan = self.compute_eviction_plan()
        if not plan:
            return plan

        target = self._registry.random_instance()
        if target is None:
            logger.warning(
                "Eviction plan computed (%d salts) but no MP servers are "
                "registered; skipping dispatch",
                len(plan),
            )
            return plan

        url = instance_url(target, "/cache/objects")
        all_keys: list[ObjectKey] = [k for keys in plan.values() for k in keys]

        for start in range(0, len(all_keys), MAX_DELETE_BATCH):
            chunk = all_keys[start : start + MAX_DELETE_BATCH]
            body = {"keys": [asdict(k.to_encoded_object_key()) for k in chunk]}
            task = asyncio.create_task(
                self._dispatch_eviction(
                    http_client=http_client,
                    url=url,
                    body=body,
                    instance_id=target.instance_id,
                    key_count=len(chunk),
                    salt_count=len({k.cache_salt for k in chunk}),
                )
            )
            self._in_flight_dispatches.add(task)
            task.add_done_callback(self._in_flight_dispatches.discard)
        return plan

    async def wait_for_in_flight_dispatches(self) -> None:
        """Await every outstanding fire-and-forget dispatch."""
        await asyncio.gather(*self._in_flight_dispatches, return_exceptions=True)

    @staticmethod
    async def _dispatch_eviction(
        http_client: httpx.AsyncClient,
        url: str,
        body: Mapping[str, object],
        instance_id: str,
        key_count: int,
        salt_count: int,
    ) -> None:
        """Send the DELETE and log the outcome. Failures are not retried."""
        try:
            # ``httpx.AsyncClient.delete`` doesn't accept ``json=``;
            # ``request("DELETE", ...)`` is the supported form.
            resp = await http_client.request("DELETE", url, json=body)
            resp.raise_for_status()
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(
                "Eviction dispatch to %s (%d keys) failed: %s",
                instance_id,
                key_count,
                e,
            )
            return
        logger.info(
            "Eviction dispatched to %s: %d keys across %d salts",
            instance_id,
            key_count,
            salt_count,
        )


def _order_stored_keys(entries: list[CacheEventEntry]) -> list[ObjectKey]:
    """Order a store batch's keys the way the policy takes one prompt's.

    The policy evicts a list from its end. Every chunk therefore comes
    before the chunks that continue it, and of two prompts the one stored
    last comes first. A chunk counts as stored when the last chunk behind
    it was: a prompt that goes on after another one was stored takes its
    first chunks along.

    The batch does not say which chunks form a prompt: the store loop
    batches keys written by any request. A chunk continues the one before
    it, unless its offset or its parent hash says otherwise:

    - Nothing precedes offset 0.
    - A parent hash that is not the chunk before names the chunk it
      continues, if the batch holds that one. The parent has the rank, model
      and salt of the chunk itself.
    - Without a parent hash, an offset that does not rise starts a prompt.
      Chunks without an offset just before it go with that prompt: a last
      chunk filed there is only evicted late, but a first chunk filed with
      the earlier prompt would be evicted before the rest of its own.

    Args:
        entries: The batch's entries, in emission order.

    Returns:
        The batch's keys, for one :meth:`FleetEvictionController.on_store`.
    """
    keys: list[ObjectKey] = []
    parents: list[int | None] = []
    index_of: dict[ObjectKeyIdentity, int] = {}
    first_unplaced: int | None = None
    last_offset = UNKNOWN_TOKEN_OFFSET
    for i, entry in enumerate(entries):
        key = entry.key.to_object_key()
        parent = i - 1 if i else None
        offset = entry.token_offset
        if offset == UNKNOWN_TOKEN_OFFSET:
            if first_unplaced is None:
                first_unplaced = i
        else:
            parent_hash = bytes.fromhex(entry.parent_hash_hex)
            parent_id = replace(key.identity, chunk_hash=parent_hash)
            if offset == 0:
                parent = None
            elif parent_hash and keys and keys[-1].identity != parent_id:
                parent = index_of.get(parent_id)
            elif offset <= last_offset and first_unplaced is not None:
                parents[first_unplaced] = None
            elif offset <= last_offset and not parent_hash:
                parent = None
            first_unplaced = None
            last_offset = offset
        keys.append(key)
        parents.append(parent)
        index_of[key.identity] = i

    indexes = range(len(keys))
    # For each chunk, the index of the last one stored behind it.
    last_stored = list(indexes)
    for i in reversed(indexes):
        parent = parents[i]
        if parent is not None:
            last_stored[parent] = max(last_stored[parent], last_stored[i])
    return [keys[i] for i in sorted(indexes, key=lambda i: (-last_stored[i], i))]


def _decode_pin(entry: Mapping[str, object]) -> tuple[ObjectKey, int]:
    """Rebuild one pin from the form :meth:`capture` produced.

    Args:
        entry: One ``entries`` element of the pin section.

    Returns:
        The key and its pin count.
    """
    fields = cast("Mapping[str, object]", entry["key"])
    encoded = msgspec.convert(fields, type=EncodedObjectKey)
    return encoded.to_object_key(), cast(int, entry["count"])


def _pinned_chunk_key(key: ObjectKey) -> ObjectKey:
    """Return the key the pin table stores for ``key``'s chunk: its rank-0
    key in object group 0.

    A pin is on a chunk, which is stored once per rank and, with
    ``--separate-object-groups``, once per object group; one pin must cover
    them all, or eviction could take one share and leave the pinned chunk
    unusable. Keys of one world size are the same chunk, as the directory
    treats them for a delete; another world size is a different parallel
    setup's object and keeps its own pins.
    """
    world_size = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
    kv_rank = ObjectKey.ComputeKVRank(world_size, 0, world_size, 0)
    if key.object_group_id == 0 and key.kv_rank == kv_rank:
        return key
    return replace(
        key, identity=replace(key.identity, object_group_id=0, kv_rank=kv_rank)
    )

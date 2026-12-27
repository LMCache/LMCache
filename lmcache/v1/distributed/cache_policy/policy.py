# SPDX-License-Identifier: Apache-2.0
"""The cache policy interface.

The methods every cache policy has. A server and the coordinator each have a
policy class of their own, and each overrides only the methods its side
calls. A server's controllers ask its policy at their stage (lookup, write,
store, load, eviction), and that policy reads a ``CacheView``. The
coordinator calls only ``get_actions`` and ``on_event``, and its policy reads
the coordinator's own state.
"""

# Standard
from collections.abc import Mapping
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.distributed.api import (
    CacheEvent,
    FetchingPolicy,
    GroupedObjectKeys,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.cache_policy.actions import PolicyAction
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext

if TYPE_CHECKING:
    # First Party
    from lmcache.lmcache_native import Bitmap


class CachePolicy:
    """Decides what happens to KV cache objects.

    A decision takes as arguments only what belongs to that one call. What a
    policy is built from (its settings, and what it reads about locations) is
    up to each implementation, so this class has no constructor. One policy
    object serves many requests at once, so a decision must not keep
    per-request state between calls.

    Every decision returns a list of actions. A key that no returned action
    names is left alone: not probed, not written, not stored, not loaded, not
    evicted.

    Every decision of this class raises ``NotImplementedError`` and
    ``on_event`` does nothing, so a subclass overrides only the methods it
    decides: a server's policy the five stages, the coordinator's policy
    ``get_actions``. A policy that decides nothing at a stage returns an
    empty list there.
    """

    def get_lookup_actions(
        self, key_groups: list[GroupedObjectKeys], request: KVLoadContext
    ) -> list[PolicyAction]:
        """Decide which chunks of a request are looked up, and where.

        Asked when a request arrives, before the cache is probed.

        Args:
            key_groups: The chunks the request covers, one row per object
                group and kv rank.
            request: What the server knows about the lookup: the request
                id, the model and the request's ``lmcache.*`` settings.

        Returns:
            One ``Lookup`` per location to probe, with the keys to probe
            there. An empty list lets the engine compute the whole request.

        Raises:
            NotImplementedError: This policy does not decide lookups.
        """
        raise NotImplementedError(f"{type(self).__name__} does not decide lookups")

    def get_write_actions(self, keys: list[ObjectKey]) -> list[PolicyAction]:
        """Decide which L1 takes each chunk the engine offers to save.

        Args:
            keys: The chunks offered.

        Returns:
            ``Move`` actions from ``L0`` into an L1 that keep their source. A
            key that no action names is not written.

        Raises:
            NotImplementedError: This policy does not decide writes.
        """
        raise NotImplementedError(f"{type(self).__name__} does not decide writes")

    def get_store_actions(
        self, keys: list[ObjectKey], l1: MemoryTags
    ) -> list[PolicyAction]:
        """Decide where chunks that became readable in an L1 go next.

        Args:
            keys: The chunks that became readable.
            l1: The L1 holding them.

        Returns:
            ``Move`` actions from ``l1`` into L2 adapters, and ``Delete``
            actions at ``l1``. A ``Move`` with ``keep_src=False`` drops the
            L1 copy once the store finished.

        Raises:
            NotImplementedError: This policy does not decide stores.
        """
        raise NotImplementedError(f"{type(self).__name__} does not decide stores")

    def get_load_actions(
        self,
        key_groups: list[GroupedObjectKeys],
        hits: Mapping[str, list["Bitmap"]],
        fetching_policy: FetchingPolicy,
    ) -> list[PolicyAction]:
        """Decide which found chunks are served, and from where.

        Asked after the lookup probed its locations.

        Args:
            key_groups: The requested grid: row ``i`` is one object group and
                kv rank, column ``j`` is chunk ``j``.
            hits: Per location id, the chunks found and locked there: one
                bitmap per row of ``key_groups``.
            fetching_policy: Which found chunks are usable: ``prefix``,
                ``full`` or ``whole_chunk``.

        Returns:
            ``Move`` actions into ``L0`` for chunks served from an L1, and
            for chunks found in an L2 a ``Move`` into an L1 followed by one
            into ``L0``. A ``Move`` into ``L0`` with ``keep_src=False`` drops
            the L1 copy after serving.

        Raises:
            NotImplementedError: This policy does not decide loads.
        """
        raise NotImplementedError(f"{type(self).__name__} does not decide loads")

    def get_eviction_actions(self) -> list[PolicyAction]:
        """Decide what to evict.

        Asked on a server's timer. The policy reads each location's status
        from its ``CacheView`` and decides whether, where and how much to
        evict.

        Returns:
            ``Delete`` actions, and ``Move`` actions with ``keep_src=False``
            to evict from an L1 into an L2. A locked key is refused by its
            location when the action runs.

        Raises:
            NotImplementedError: This policy does not decide evictions.
        """
        raise NotImplementedError(f"{type(self).__name__} does not decide evictions")

    def get_actions(self) -> list[PolicyAction]:
        """Decide what to do across servers.

        Asked on the coordinator's timer, never by a server.

        Returns:
            Actions for the servers to run.

        Raises:
            NotImplementedError: This policy does not decide actions across servers.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not decide actions across servers"
        )

    def on_event(self, event: CacheEvent) -> None:
        """Take note of something that happened to keys at a location.

        Called in the thread where it happened, so it must return quickly.

        Args:
            event: What happened.
        """
        return None

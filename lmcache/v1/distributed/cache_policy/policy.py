# SPDX-License-Identifier: Apache-2.0
"""The cache policy interface.

One policy per server. A controller asks it at its stage (lookup, write,
store, load, eviction); the policy reads the ``CacheView`` and returns
actions. The same interface runs in the coordinator, where only
``get_actions`` and ``on_event`` are called.
"""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.distributed.api import (
    FetchingPolicy,
    GroupedObjectKeys,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.cache_policy.actions import PolicyAction
from lmcache.v1.distributed.cache_policy.events import CacheEvent
from lmcache.v1.distributed.cache_policy.view import CacheView

if TYPE_CHECKING:
    # First Party
    from lmcache.lmcache_native import Bitmap


@dataclass(frozen=True)
class LookupRequest:
    """What the server knows about a request when it decides what to look up.

    Attributes:
        request_id: The engine request id.
        model_name: The model the request is for.
        request_configs: The request's ``lmcache.*`` entries as the engine
            sent them. Empty when it carries none.
    """

    request_id: str
    model_name: str
    request_configs: Mapping[str, object]


class CachePolicy(ABC):
    """Decides what happens to KV cache objects.

    A decision takes as arguments only what belongs to that one call. Settings
    are the policy's ``params``; everything about locations is read from the
    view. One policy object serves many requests at once, so a decision must
    not keep per-request state between calls.

    Every decision returns a list of actions. A key that no returned action
    names is left alone: not probed, not written, not stored, not loaded, not
    evicted.
    """

    def __init__(self, view: CacheView, params: Mapping[str, object]) -> None:
        """Create a policy.

        Args:
            view: The locations the policy decides over.
            params: The policy's settings, by name.
        """
        self.view = view
        self.params = params

    @abstractmethod
    def get_lookup_actions(
        self, key_groups: list[GroupedObjectKeys], request: LookupRequest
    ) -> list[PolicyAction]:
        """Decide which chunks of a request are looked up, and where.

        Asked when a request arrives, before the cache is probed.

        Args:
            key_groups: The chunks the request covers, one row per object
                group and kv rank.
            request: The request the lookup is for.

        Returns:
            One ``Lookup`` per location to probe, with the keys to probe
            there. An empty list lets the engine compute the whole request.
        """

    @abstractmethod
    def get_write_actions(self, keys: list[ObjectKey]) -> list[PolicyAction]:
        """Decide which L1 takes each chunk the engine offers to save.

        Args:
            keys: The chunks offered.

        Returns:
            ``Move`` actions from ``L0`` into an L1 that keep their source. A
            key that no action names is not written.
        """

    @abstractmethod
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
        """

    @abstractmethod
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
        """

    @abstractmethod
    def get_eviction_actions(self) -> list[PolicyAction]:
        """Decide what to evict.

        Asked on a server's timer. The policy reads each location's status
        from the view and decides whether, where and how much to evict.

        Returns:
            ``Delete`` actions, and ``Move`` actions with ``keep_src=False``
            to evict from an L1 into an L2. A locked key is refused by its
            location when the action runs.
        """

    @abstractmethod
    def get_actions(self) -> list[PolicyAction]:
        """Decide what to do across servers.

        Asked on the coordinator's timer, never by a server.

        Returns:
            Actions for the servers to run.
        """

    @abstractmethod
    def on_event(self, event: CacheEvent) -> None:
        """Take note of something that happened to keys at a location.

        Called in the thread where it happened, so it must return quickly.

        Args:
            event: What happened.
        """

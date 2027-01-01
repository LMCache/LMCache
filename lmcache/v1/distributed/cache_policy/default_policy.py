# SPDX-License-Identifier: Apache-2.0
"""The default cache policy of a server.

It decides evictions; the other decisions still raise. No controller asks it
yet.
"""

# Standard
from dataclasses import dataclass, field
import threading

# First Party
from lmcache.v1.distributed.api import CacheEvent, CacheEventType, ObjectKey
from lmcache.v1.distributed.cache_policy.actions import Delete, PolicyAction
from lmcache.v1.distributed.cache_policy.policy import CachePolicy
from lmcache.v1.distributed.cache_policy.view import CacheView, LocationInfo
from lmcache.v1.distributed.config import EvictionConfig, L1ManagerConfig
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.eviction_policy import CreateEvictionPolicy


def _eviction_settings(info: LocationInfo) -> EvictionConfig:
    """Return the eviction settings in a location's own config.

    Args:
        info: The location.

    Returns:
        Its settings, or ``noop`` when it has none: such a location is never
        evicted.
    """
    config = info.config
    if isinstance(config, L1ManagerConfig):
        return config.eviction or EvictionConfig("noop")
    return config.eviction_config or EvictionConfig("noop")


@dataclass
class _KeyHistory:
    """What the policy remembers about the keys of one location."""

    order: EvictionPolicy
    """The keys, in the order the location's algorithm evicts them."""

    refused: set[ObjectKey] = field(default_factory=set)
    """L1 only: keys that the policy named and that had no event since. An L1
    deletes while the action runs, so it refused them: they are locked."""


class DefaultCachePolicy(CachePolicy):
    """Evicts from every location that is full, by the location's own settings.

    A location at or above its ``trigger_watermark`` loses ``eviction_ratio``
    of its keys, at least one, in the order of its ``eviction_policy``. It
    loses nothing when it has no eviction settings or no known capacity.

    The policy cannot see that a key is locked. When an L1 refuses to delete a
    key, the next ticks step over it, so locked keys delay an eviction but do
    not block it. The policy names the key again after its next event, once
    the L1 is below its watermark, or when no other key is left. An L2 only
    submits a delete, so there a key is named until its ``DELETE`` arrives.

    Thread-safe. Events may arrive while a location holds its own lock, so the
    policy never reads the view under its lock.
    """

    def __init__(self, view: CacheView) -> None:
        """Start with an empty history for every location.

        Args:
            view: The server's locations.

        Raises:
            ValueError: A location is configured with ``IsolatedLRU``, which
                evicts by tenant quota. A policy knows no quotas.
        """
        self._view = view
        self._lock = threading.Lock()
        # By location id. Guarded by _lock, and so is every ``refused`` in it.
        self._histories: dict[str, _KeyHistory] = {}
        for info in view.locations():
            self._history_of(info)

    def on_event(self, event: CacheEvent) -> None:
        """Update the eviction order of the location the event names.

        Args:
            event: What happened. Any event of a location that is no longer
                attached drops the location's history.
        """
        try:
            info = self._view.info(event.location)
        except KeyError:
            with self._lock:
                self._histories.pop(event.location.id, None)
            return
        history = self._history_of(info)
        if event.type is CacheEventType.RESERVE:
            history.order.on_keys_reserved(event.keys)
        elif event.type is CacheEventType.STORE:
            history.order.on_keys_created(event.keys)
        elif event.type is CacheEventType.ACCESS:
            history.order.on_keys_touched(event.keys)
        elif event.type is CacheEventType.DELETE:
            history.order.on_keys_removed(event.keys)
        with self._lock:
            history.refused.difference_update(event.keys)

    def get_eviction_actions(self) -> list[PolicyAction]:
        """Name the keys to evict at each full location.

        Returns:
            At most one ``Delete`` per location.
        """
        actions: list[PolicyAction] = []
        for info in self._view.locations():
            try:
                status = self._view.status(info.tags)
            except KeyError:
                continue  # removed after the view listed it
            settings = _eviction_settings(info)
            is_full = (
                status.capacity_bytes > 0
                and status.used_bytes / status.capacity_bytes
                >= settings.trigger_watermark
            )
            history = self._history_of(info)
            keys = self._next_keys(history, settings.eviction_ratio) if is_full else []
            if keys:
                actions.append(Delete(keys, info.tags))
            if isinstance(info.config, L1ManagerConfig):
                with self._lock:
                    if keys:
                        history.refused.update(keys)
                    else:  # it has room again, or it refused every key
                        history.refused.clear()
        return actions

    def _history_of(self, info: LocationInfo) -> _KeyHistory:
        """Return a location's history, an empty one on first use."""
        with self._lock:
            history = self._histories.get(info.tags.id)
            if history is None:
                order = CreateEvictionPolicy(_eviction_settings(info))
                if order.support_isolation:
                    raise ValueError(
                        f"Location {info.tags.id!r}: a cache policy cannot run "
                        "IsolatedLRU, which evicts by tenant quota"
                    )
                history = self._histories[info.tags.id] = _KeyHistory(order)
            return history

    def _next_keys(self, history: _KeyHistory, ratio: float) -> list[ObjectKey]:
        """Return the next ``ratio`` of a location's keys that were not refused."""
        with self._lock:
            refused = frozenset(history.refused)
        actions = history.order.get_eviction_actions(
            ratio, key_eligible_filter=lambda key: key not in refused
        )
        return [key for action in actions for key in action.keys]

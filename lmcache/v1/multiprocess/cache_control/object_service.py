# SPDX-License-Identifier: Apache-2.0
"""Node-local cache object operations (adapter listing, object listing, delete).

:class:`ObjectService` wraps the storage manager's L2 adapters and exposes
adapter resolution, paginated listing, and key-addressed deletion. It performs
its own validation and raises transport-agnostic domain errors (see
:mod:`cache_control.errors`); the HTTP layer maps those to status codes.
Blocking adapter I/O is off-loaded to a worker thread so callers can ``await``.
"""

# Standard
from typing import Any
import asyncio

# First Party
from lmcache.v1.distributed.api import EncodedObjectKey, MemoryTags, Tier
from lmcache.v1.multiprocess.cache_control.errors import (
    InvalidRequest,
    NotFound,
    Unavailable,
)

# Hard cap on how many keys a single delete request may target. Keeps the
# request body bounded and prevents one call from monopolizing the adapter's
# I/O loop for an unbounded interval.
MAX_DELETE_BATCH = 10_000

# Object operations address the L2 tier today; other tiers are rejected.
_SUPPORTED_TIER = Tier.L2


class ObjectService:
    """Adapter-listing, object-listing, and key-addressed deletion on one node.

    Args:
        engine: The node's cache engine; its ``storage_manager`` owns the L2
            adapters.
    """

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @staticmethod
    def _require_supported_tier(tier: Tier) -> None:
        """Raise :class:`InvalidRequest` unless ``tier`` is the supported one."""
        if tier != _SUPPORTED_TIER:
            raise InvalidRequest(
                f"tier {tier.value!r} not supported; only {_SUPPORTED_TIER.value!r}"
            )

    def _resolve_adapter(
        self, selector: str | None, shared: bool | None = None
    ) -> tuple[Any, Any]:
        """Resolve the ``(descriptor, adapter)`` pair a request targets.

        ``selector=None`` picks the primary (first-configured) adapter.
        ``shared``, when not ``None``, narrows ``selector`` to the adapter
        with that fleet-shared flag; it is ignored without ``selector``.

        Raises:
            Unavailable: No adapters configured.
            NotFound: ``selector`` (with ``shared``) matches none.
        """
        adapters = self._engine.storage_manager.l2_adapters()
        if not adapters:
            raise Unavailable("no L2 adapters configured")
        if selector is None:
            return adapters[0]
        for desc, adapter in adapters:
            if desc.type_name == selector and (
                shared is None or desc.config.shared == shared
            ):
                return desc, adapter
        if shared is None:
            raise NotFound(f"no L2 adapter with type_name={selector!r}")
        raise NotFound(f"no L2 adapter with type_name={selector!r} and shared={shared}")

    def list_adapters(self) -> dict[str, object]:
        """Return the live L2 adapter inventory.

        Returns:
            ``{"adapters": [{index, type_name, tier, primary, reconfigurable},
            ...]}`` (empty list when no backends are configured).
            ``reconfigurable`` is ``True`` for adapters that accept runtime
            ``/reconfigure`` operations; the ``{backend}`` path parameter for
            those routes is the adapter's ``type_name``. This is the single live
            adapter listing -- it supersedes the old ``/reconfigure/backends``.
        """
        sm = self._engine.storage_manager
        adapters = sm.l2_adapters()
        reconfigurable = sm.reconfigurable_l2_backends()
        return {
            "adapters": [
                {
                    "index": i,
                    "type_name": desc.type_name,
                    "tier": _SUPPORTED_TIER.value,
                    "primary": i == 0,
                    "reconfigurable": desc.type_name in reconfigurable,
                }
                for i, (desc, _) in enumerate(adapters)
            ]
        }

    async def list_objects(
        self,
        tier: Tier,
        adapter_selector: str | None,
        model_name: str | None,
        page_size: int,
        page_token: str | None,
    ) -> dict[str, object]:
        """List keys resident in one adapter, paginated.

        Returns:
            ``{"adapter", "shared", "entries", "next_page_token"}`` —
            ``shared`` is the adapter's fleet-shared-pool flag
            (``L2AdapterConfigBase.shared``).

        Raises:
            InvalidRequest: unsupported ``tier`` or malformed ``page_token``.
            Unavailable: no adapters configured, or the adapter does not
                implement listing.
            NotFound: ``adapter_selector`` matches none.
        """
        self._require_supported_tier(tier)
        desc, adapter = self._resolve_adapter(adapter_selector)
        try:
            page = await asyncio.to_thread(
                adapter.list_l2_keys,
                model_name=model_name,
                page_size=page_size,
                cursor=page_token,
            )
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        except NotImplementedError as exc:
            raise Unavailable(
                f"L2 adapter {desc.type_name!r} does not support listing: {exc}"
            ) from None
        return {
            "adapter": desc.type_name,
            "shared": desc.config.shared,
            "entries": page.entries,
            "next_page_token": page.next_page_token,
        }

    async def delete_objects(
        self,
        tier: Tier,
        adapter_selector: str | None,
        keys: list[EncodedObjectKey],
        force: bool = False,
        shared: bool | None = None,
    ) -> dict[str, object]:
        """Delete a caller-supplied list of keys from L1, L2, or both (``tier``).

        Key-addressed, through one ``StorageManager.delete_keys`` call. L1
        deletion covers every L1 manager and respects read/write locks unless
        ``force``. L2 deletion goes to every adapter that reports the memory
        tags of the resolved (primary or selected) adapter; absent / locked
        keys are skipped by the adapter. The L2 adapter is only resolved when
        the tier includes L2, so a pure ``l1`` delete works on an L1-only
        server. ``shared`` narrows ``adapter_selector`` to the adapter with
        that fleet-shared flag.

        Returns:
            ``{"accepted", "ok"[, "error"]}``: ``accepted`` is the number of
            keys handed to the storage manager for deletion. It is not a
            count of removed keys: which keys were deleted is reported only
            by the L1 / L2 key-deleted events. ``ok`` is ``False`` with
            ``error`` set and ``accepted`` 0 when the delete raised (a
            structured failure, not a crash).

        Raises:
            InvalidRequest: batch too large, or an ``ObjectKey`` invariant
                violation.
            Unavailable / NotFound: L2 adapter resolution (only when ``tier``
                includes L2).
        """
        if len(keys) > MAX_DELETE_BATCH:
            raise InvalidRequest(
                f"too many keys in a single request "
                f"(limit={MAX_DELETE_BATCH}, got={len(keys)})"
            )
        parsed = []
        for i, cache_key in enumerate(keys):
            try:
                parsed.append(cache_key.to_object_key())
            except ValueError as exc:
                raise InvalidRequest(f"keys[{i}]: {exc}") from None

        sm = self._engine.storage_manager
        l1_tags: frozenset[MemoryTags] | None = None
        l2_tags: frozenset[MemoryTags] | None = None
        if tier in (Tier.L1, Tier.ALL):
            l1_tags = frozenset(
                info.memory_tags for info in sm.describe_l1_memory().values()
            )
        if tier in (Tier.L2, Tier.ALL):
            _, adapter = self._resolve_adapter(adapter_selector, shared)
            l2_tags = frozenset({adapter.get_memory_tags()})

        try:
            # Off the event loop: some adapters block in ``delete``.
            await asyncio.to_thread(
                sm.delete_keys,
                parsed,
                l1_memory_tags=l1_tags,
                l2_memory_tags=l2_tags,
                force=force,
            )
        except Exception as exc:  # noqa: BLE001 - structured result, not a crash
            return {"accepted": 0, "ok": False, "error": str(exc)}
        return {"accepted": len(parsed), "ok": True}

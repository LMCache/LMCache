# SPDX-License-Identifier: Apache-2.0
"""GDS slab-file L1 manager."""

# Standard
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager, l1_mgr_synchronized
from lmcache.v1.distributed.memory_manager import GDSL1MemoryManager
from lmcache.v1.gpu_connector.gds_context import (
    close_l1_gds_context,
    get_l1_gds_context,
    initialize_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject

logger = init_logger(__name__)


class GdsL1Manager(BaseL1Manager):
    """L1 manager whose medium is an NVMe slab reached through GPUDirect Storage.

    Objects are slab offsets rather than host buffers, so this L1 exposes no
    registerable memory descriptor. The manager owns the process-wide GDS
    context for its slab: it is initialized here and closed in :meth:`close`.
    """

    def __init__(self, config: L1ManagerConfig) -> None:
        """Create the slab address space and the GDS context behind it.

        Args:
            config: L1 settings with ``gds_l1_config`` set.

        Raises:
            ValueError: If ``config.gds_l1_config`` is None, or another GDS
                slab is already active in this process.
            RuntimeError, OSError: If the GDS context cannot be initialized;
                the slab address space is released again first.
        """
        if config.gds_l1_config is None:
            raise ValueError("GdsL1Manager requires gds_l1_config")
        super().__init__(config, GDSL1MemoryManager(config.gds_l1_config))
        # finish_write inspects staging and delegates to base methods in one
        # critical section, so the lock must be re-entrant (same as ShadowL1Manager).
        self._lock = threading.RLock()  # type: ignore[assignment]
        # The context is keyed by the owner id drawn in the base constructor,
        # so it can only be created after it; undo the base registration if
        # the context fails, since the factory never sees this instance.
        try:
            initialize_l1_gds_context(self.l1_manager_id, config.gds_l1_config)
        except BaseException:
            super().close()
            raise
        if config.memory_config.use_hugepages:
            logger.warning(
                "l1-use-hugepages is a no-op for the GDS L1 tier; "
                "hugepages are ignored."
            )
        logger.info("GdsL1Manager: GDS L1 tier enabled; CPU pinned-DRAM L1 disabled")

    @property
    def backend_type(self) -> L1BackendType:
        """Return ``L1BackendType.GDS``."""
        return L1BackendType.GDS

    def get_memory_tags(self) -> MemoryTags:
        """Return ``(GDS, LOCAL)``."""
        return MemoryTags(segment=MemorySegment.GDS, residency=MemoryResidency.LOCAL)

    def close(self) -> None:
        """Close the GDS context, then free objects and the slab address space."""
        close_l1_gds_context(self.l1_manager_id)
        super().close()

    @l1_mgr_synchronized
    def finish_write(
        self,
        keys: list[ObjectKey],
        tag: str = "",
    ) -> dict[ObjectKey, L1Error]:
        """Admit reserved objects whose slab writes completed.

        Overrides :meth:`BaseL1Manager.finish_write` because that method
        admits every write-locked reservation. A deferred GDS failure is
        stored only in ``Submission.bytes_done``, so this override reads it
        first. The caller runs after the stream that issued the DMA, so the
        value is final: a full count is admitted, and a negative or short
        count is deleted and stays invisible to the next lookup.

        Args:
            keys: Keys reserved by ``reserve_write``, each key once.
            tag: The writer's tag passed to ``reserve_write``.

        Returns:
            ``SUCCESS`` for an admitted key, ``KEY_NOT_WRITABLE`` when its DMA
            failed, otherwise the base manager's error.
        """
        admitted: list[ObjectKey] = []
        failed: list[ObjectKey] = []
        # Each key once: a repeat pops the DMA record again and reports -EIO.
        for key in keys:
            staged = self._get_staging(key, tag)
            # Nothing staged, or the write lock expired: base finish_write reports it.
            if staged is None or not staged.write_lock.is_locked():
                admitted.append(key)
                continue
            obj = staged.memory_obj
            if not isinstance(obj, GDSMemoryObject):
                admitted.append(key)
                continue
            code = get_l1_gds_context(obj.get_l1_manager()).consume_write_error(obj)
            if code < 0:
                logger.error("GDS write failed for %s: %s", key, code)
                failed.append(key)
            else:
                admitted.append(key)
        result = super().finish_write(admitted, tag=tag) if admitted else {}
        if not failed:
            return result
        discarded = super().finish_write_and_delete(failed, tag=tag)
        for key, error in discarded.items():
            result[key] = (
                L1Error.KEY_NOT_WRITABLE if error == L1Error.SUCCESS else error
            )
        return result

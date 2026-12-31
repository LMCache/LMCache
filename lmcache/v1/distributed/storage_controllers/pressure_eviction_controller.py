# SPDX-License-Identifier: Apache-2.0
"""L1 eviction controller that also evicts when an L1 allocation fails."""

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)
from lmcache.v1.mp_observability.event import Event, EventType

logger = init_logger(__name__)


class PressureL1EvictionController(L1EvictionController):
    """An :class:`L1EvictionController` that also runs on memory pressure.

    Besides the watermark-driven loop, it subscribes to
    ``L1_ALLOCATION_FAILED``, which ``StorageManager.reserve_write`` publishes
    on L1 out-of-memory, and runs one eviction pass right away.
    """

    def __init__(
        self, l1_manager: L1ManagerInterface, eviction_config: EvictionConfig
    ) -> None:
        super().__init__(l1_manager, eviction_config)
        self._event_bus.subscribe(EventType.L1_ALLOCATION_FAILED, self._on_pressure)
        logger.info("L1 pressure eviction enabled (L1_ALLOCATION_FAILED).")

    def _on_pressure(self, event: Event) -> None:
        del event
        self.trigger_pressure_eviction()

    def trigger_pressure_eviction(self) -> int:
        """Run the eviction policy once, regardless of the watermark.

        Returns:
            Number of keys evicted.
        """
        actions = self._eviction_policy.get_eviction_actions(
            self._eviction_config.eviction_ratio,
            key_eligible_filter=self._l1_manager.is_key_evictable,
        )
        evicted = 0
        for action in actions:
            evicted += len(action.keys)
            self._execute_eviction_action(action)
        if evicted:
            logger.info("Pressure eviction: evicted %d keys from L1.", evicted)
        return evicted

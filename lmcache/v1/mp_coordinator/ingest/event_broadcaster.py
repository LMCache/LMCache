# SPDX-License-Identifier: Apache-2.0
"""Fan-out stage of the coordinator's cache-event ingest layer.

The :class:`EventGate` decides *what* reaches the coordinator's state;
this decides *who* sees it. Consumers attach by registration, so adding
one is a wiring change in ``app.py`` and nothing here changes.

See ``docs/design/v1/mp_coordinator/ingest.md``.
"""

# Standard
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.mp_coordinator.api import CacheEventBatch
from lmcache.v1.mp_coordinator.metric_sources import (
    MetricSource,
    register_metric_source,
)

logger = init_logger(__name__)


@runtime_checkable
class CacheEventConsumer(Protocol):
    """One downstream consumer of gate-admitted cache-event batches."""

    def consume(self, batch: CacheEventBatch) -> None:
        """Apply one gate-admitted batch to this consumer's state.

        Called once per admitted batch, in admission order. Only
        per-instance ordering is guaranteed, and skipping irrelevant
        tiers and event types is the consumer's own job.

        Args:
            batch: The admitted batch.
        """
        ...

    def fence_instance(self, instance_id: str) -> None:
        """Discard the **L1** state ``instance_id`` reported, before any
        batch of its new incarnation is consumed.

        Called on a restart or a departure. L2 bytes outlive the
        reporting process, so L2-only consumers no-op.

        May take seconds for a large instance, and returns when the state
        is discarded. It can run while :meth:`consume` applies batches of
        *other* instances on another thread; no batch of ``instance_id``
        is consumed until it returns. A consumer whose removal is long
        must not hold a lock its readers need for all of it.

        Args:
            instance_id: The instance whose reported L1 state is void.
        """
        ...


@dataclass
class ConsumerStats:
    """What one consumer has done with the batches handed to it since this
    process started.

    Attributes:
        batches_delivered: Batches handed to its ``consume``, failed or not.
        apply_seconds: Total time spent in those ``consume`` calls.
        consume_failures: ``consume`` calls that raised; each leaves this
            consumer disagreeing with the others.
        fence_failures: ``fence_instance`` calls that raised.
    """

    batches_delivered: int = 0
    apply_seconds: float = 0.0
    consume_failures: int = 0
    fence_failures: int = 0


class CacheEventBroadcaster(MetricSource):
    """Fans one gate-admitted cache-event batch out to every consumer.

    A consumer that raises is logged and counted, and the rest still run,
    so only that consumer misses the batch -- which leaves it disagreeing
    with the others. Keeps no locks: fan-out is thread-safe as long as each
    consumer is.
    """

    def __init__(self) -> None:
        self._consumers: list[tuple[CacheEventConsumer, ConsumerStats]] = []
        register_metric_source(self)

    def register_consumer(self, consumer: CacheEventConsumer) -> None:
        """Register a consumer for all subsequently broadcast batches.

        Consumers are invoked in registration order. Call during wiring,
        before batches flow: registration is not synchronized against
        concurrent :meth:`broadcast` calls.

        Args:
            consumer: The consumer to fan batches out to.
        """
        self._consumers.append((consumer, ConsumerStats()))

    def broadcast(self, batch: CacheEventBatch) -> None:
        """Deliver one gate-admitted batch to every consumer.

        Args:
            batch: The admitted batch.
        """
        for consumer, stats in self._consumers:
            started = time.perf_counter()
            failed = False
            try:
                consumer.consume(batch)
            except Exception:
                failed = True
                logger.exception(
                    "Cache-event consumer %s failed on batch %s/%d/%d",
                    type(consumer).__name__,
                    batch.instance_id,
                    batch.incarnation,
                    batch.seq,
                )
            stats.batches_delivered += 1
            stats.apply_seconds += time.perf_counter() - started
            if failed:
                stats.consume_failures += 1

    def fence_instance(self, instance_id: str) -> None:
        """Tell every consumer that ``instance_id``'s L1 state is void.

        Args:
            instance_id: The restarted or departed instance.
        """
        for consumer, stats in self._consumers:
            try:
                consumer.fence_instance(instance_id)
            except Exception:
                stats.fence_failures += 1
                logger.exception(
                    "Cache-event consumer %s failed to fence %s",
                    type(consumer).__name__,
                    instance_id,
                )

    def stats(self) -> dict[str, ConsumerStats]:
        """Return a copy of each consumer's stats since this process started.

        Returns:
            :class:`ConsumerStats` keyed by the consumer's class name.
            Discovery builds one instance per class, so the names are
            unique.
        """
        return {
            type(consumer).__name__: replace(stats)
            for consumer, stats in self._consumers
        }

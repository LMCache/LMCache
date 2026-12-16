# SPDX-License-Identifier: Apache-2.0
"""Departures of MP servers, run off the event loop.

When an instance leaves (``DELETE /instances``, or a heartbeat timeout
found by the health loop), the ingest gate fences it: every consumer
removes the L1 state the instance reported. For a large instance that
takes seconds, and before it starts the gate waits for as long as a
checkpoint holds the quiesce. Done on the event loop, that is time in
which the coordinator answers no heartbeat and no ``/healthz``: it then
sees the other instances as dead and fences them too, and Kubernetes can
restart it.

:class:`InstanceDepartures` runs each departure on a worker thread and
keeps what the event loop used to give for free: departures happen one
at a time, in the order they were asked for, and a registration that
arrives during the departure of the same instance is applied after it.

See ``docs/design/v1/mp_coordinator/ingest.md``.
"""

# Standard
import asyncio

# First Party
from lmcache.v1.mp_coordinator.ingest.event_gate import EventGate
from lmcache.v1.mp_coordinator.views.server_config import ServerConfigRegistry


class InstanceDepartures:
    """Drops departed instances on a worker thread, in order.

    Use it from one event loop. Its methods are coroutines, so a caller
    waits for a departure without holding the loop.

    Args:
        event_gate: Fences the instance on every consumer and forgets its
            stream cursor.
        server_configs: Holds the capacity declaration that leaves with
            the instance.
    """

    def __init__(
        self, event_gate: EventGate, server_configs: ServerConfigRegistry
    ) -> None:
        self._event_gate = event_gate
        self._server_configs = server_configs
        # One worker thread at a time: fences share the interpreter and
        # the directory lock, so two at once end no sooner than one after
        # the other, and they would take threads the checkpoint needs.
        self._one_at_a_time = asyncio.Lock()
        # The drops not yet finished, by instance.
        self._in_progress: dict[str, list[asyncio.Task[None]]] = {}

    async def drop(self, instance_id: str) -> None:
        """Fence ``instance_id``, forget its stream cursor and its
        capacity declaration.

        Returns when all of it is done. The work is not tied to the
        caller: if the caller is cancelled, the drop still runs to its
        end (see :meth:`wait_until_idle`).

        Args:
            instance_id: The departed instance. It must already be out of
                the instance registry.
        """
        await asyncio.shield(self.start_drop(instance_id))

    def start_drop(self, instance_id: str) -> asyncio.Task[None]:
        """Ask for the drop of ``instance_id`` and return without waiting.

        The drop counts as asked for from this call on: a registration of
        ``instance_id`` that arrives later waits for it (see
        :meth:`wait_until_departed`). A caller that drops several
        instances asks for all of them before it awaits the first, so a
        registration cannot slip in before the drop of its instance is
        known.

        Args:
            instance_id: The departed instance. It must already be out of
                the instance registry.

        Returns:
            The task that runs the drop. Await it through
            ``asyncio.shield`` so that a cancelled caller does not cancel
            the drop.
        """
        drop = asyncio.get_running_loop().create_task(self._drop(instance_id))
        self._in_progress.setdefault(instance_id, []).append(drop)
        return drop

    async def wait_until_departed(self, instance_id: str) -> None:
        """Return once no drop of ``instance_id`` is in progress.

        A registration awaits this before it touches the registry or the
        gate, so it is applied after the departures that were asked for
        before it. Returns at once for an instance that is not leaving.

        Args:
            instance_id: The instance that registers.
        """
        while drops := self._in_progress.get(instance_id):
            await asyncio.wait(drops)

    async def wait_until_idle(self) -> None:
        """Return once no drop is in progress. For shutdown, before the
        last checkpoint: a checkpoint cannot be taken during a fence."""
        while self._in_progress:
            await asyncio.wait(
                [drop for drops in self._in_progress.values() for drop in drops]
            )

    # -- Internals ------------------------------------------------------------

    async def _drop(self, instance_id: str) -> None:
        """Run one drop on a worker thread, after the drops before it."""
        try:
            async with self._one_at_a_time:
                await asyncio.to_thread(self._event_gate.drop_instance, instance_id)
            self._server_configs.forget(instance_id)
        finally:
            drops = self._in_progress[instance_id]
            drops.remove(asyncio.current_task())  # type: ignore[arg-type]
            if not drops:
                del self._in_progress[instance_id]

# SPDX-License-Identifier: Apache-2.0
"""Device capability for independent staging slots and their producer event."""

# Standard
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager


class SlotStreamContext(ABC):
    """A cache context that can lease staging slots on independent streams."""

    @property
    @abstractmethod
    def slot_streams_enabled(self) -> bool:
        """Whether this registration requested an independently streamed layout."""

    @abstractmethod
    def get_slot_stream(self, slot: int) -> object:
        """Return the persistent device stream for one existing staging slot."""

    @abstractmethod
    def slot_transfer_scope(self) -> AbstractContextManager[None]:
        """Exclude reuse and teardown until the transfer group exits."""

    @abstractmethod
    def record_slot_inputs_ready(self) -> object:
        """Record a producer event on the primary stream inside the lease."""

    @abstractmethod
    def use_slot_stream(
        self, stream: object, ready: object | None = None
    ) -> AbstractContextManager[None]:
        """Issue work on the slot stream after its optional producer event."""

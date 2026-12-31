# SPDX-License-Identifier: Apache-2.0
"""A submitted transfer-channel read or write, polled until it stops."""

# Standard
from typing import Callable
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.transfer_channel.abstract import TransferChannelClient

logger = init_logger(__name__)

# Pause between attempts to cancel a transfer that is past its deadline.
_CANCEL_RETRY_S = 0.01


class PendingChannelTransfer:
    """One submitted transfer-channel read or write.

    Past its deadline it is cancelled, and it is reported finished only once
    the transport confirms the transfer stopped: one still running could
    land in memory that is reused.
    """

    def __init__(
        self,
        client: TransferChannelClient,
        task_id: int,
        deadline: float,
        on_finished: Callable[[], None],
    ) -> None:
        """
        Args:
            client: The client the transfer was submitted to.
            task_id: The task id the submit returned.
            deadline: time.monotonic() value after which it is cancelled.
            on_finished: Called once, when the transfer is seen stopped.
        """
        self._client = client
        self._task_id = task_id
        self._deadline = deadline
        self._on_finished = on_finished
        self._succeeded: bool | None = None
        self._timed_out = False
        # A finished task can be queried only once: one poller at a time.
        self._lock = threading.Lock()

    def is_finished(self) -> bool:
        """Return whether the transport stopped the transfer; latches the
        result. Any thread may call it."""
        with self._lock:
            return self._poll()

    def _poll(self) -> bool:
        if self._succeeded is not None:
            return True
        try:
            result = self._client.query_status(self._task_id)
            if result.is_finished():
                # Finishing after the deadline is too late: what the caller
                # holds for the transfer may have lapsed.
                self._succeeded = not self._timed_out and all(result.succeeded_mask)
            elif time.monotonic() > self._deadline:
                self._timed_out = True
                if self._client.cancel(self._task_id):
                    logger.warning("Transfer task %d timed out", self._task_id)
                    self._succeeded = False
                else:
                    # Still running; ask again shortly.
                    self._deadline = time.monotonic() + _CANCEL_RETRY_S
        except KeyError:
            # The client was closed, which released the transfer.
            logger.debug("Transfer task %d is gone", self._task_id)
            self._succeeded = False
        except Exception:
            # A transport error: it failed once it is confirmed stopped.
            if self._stopped_after_error():
                logger.exception("Transfer task %d failed", self._task_id)
                self._succeeded = False
        if self._succeeded is None:
            return False
        self._on_finished()
        return True

    def succeeded(self) -> bool:
        """Return whether every byte arrived; only meaningful once finished."""
        return self._succeeded is True

    def _stopped_after_error(self) -> bool:
        """Cancel the transfer after a transport error; whether it is stopped.

        An error from the cancel itself counts as stopped: nothing more can
        stop the transfer, and waiting would never end.
        """
        try:
            return self._client.cancel(self._task_id)
        except Exception:
            return True

# SPDX-License-Identifier: Apache-2.0
"""Scheduling primitives shared by engine benchmark workloads."""

# Standard
from collections.abc import Awaitable, Callable, Iterable
import asyncio
import time

# First Party
from lmcache.cli.commands.bench.engine_bench.request_sender import (
    OnFinishedCallback,
    RequestSender,
)
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult


async def run_schedule(step: Callable[[float], Awaitable[float]]) -> None:
    """Call step with elapsed seconds until it returns a negative deadline.

    A nonnegative return value is the next wakeup in seconds from the start.
    Exceptions from the workload propagate to the caller.
    """
    start = time.monotonic()
    while True:
        deadline = await step(time.monotonic() - start)
        if deadline < 0:
            return
        # Yield even when the next request is due immediately so HTTP tasks run.
        await asyncio.sleep(max(0.0, deadline - (time.monotonic() - start)))


class RequestRunner:
    """Dispatch streams on one event loop and drain all requests at phase boundaries."""

    def __init__(self, sender: RequestSender) -> None:
        self._sender = sender
        self._pending: set[asyncio.Task[RequestResult]] = set()
        self._error: Exception | None = None

    def submit(
        self,
        request_id: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        on_finished: OnFinishedCallback | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Schedule a stream and deliver its result and text to on_finished.

        request_id identifies the request, messages and max_tokens form the
        payload, and headers apply only to this stream. Errors surface at drain.
        """
        self.check_errors()
        task = asyncio.create_task(
            self._sender.send_request(
                request_id,
                messages,
                max_tokens=max_tokens,
                on_finished=on_finished,
                headers=headers,
            )
        )
        self._pending.add(task)
        task.add_done_callback(self._completed)

    async def drain(self) -> None:
        """Wait for all submitted requests and propagate the first dispatch error."""
        if self._pending:
            await asyncio.wait(tuple(self._pending))
        self.check_errors()

    def check_errors(self) -> None:
        """Raise the first dispatch or completion callback error."""
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    async def wait_for_capacity(self, limit: int) -> None:
        """Wait for a free request slot. Raise ValueError if limit is nonpositive."""
        if limit < 1:
            raise ValueError("concurrency must be positive")
        while len(self._pending) >= limit:
            await asyncio.wait(
                tuple(self._pending), return_when=asyncio.FIRST_COMPLETED
            )
        self.check_errors()

    async def batch(
        self,
        prompts: Iterable[str],
        max_tokens: int,
        concurrency: int,
        on_finished: OnFinishedCallback,
    ) -> None:
        """Send indexed user prompts with at most concurrency active streams.

        Each completion calls on_finished with its zero-based request ID and text.
        Raises ValueError for nonpositive concurrency. Drains before returning.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        try:
            for index, prompt in enumerate(prompts):
                await self.wait_for_capacity(concurrency)
                self.submit(
                    str(index),
                    [{"role": "user", "content": prompt}],
                    max_tokens,
                    on_finished,
                )
        finally:
            await self.drain()

    def _completed(self, task: asyncio.Task[RequestResult]) -> None:
        self._pending.discard(task)
        if not task.cancelled():
            error = task.exception()
            if isinstance(error, Exception) and self._error is None:
                self._error = error

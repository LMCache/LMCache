# SPDX-License-Identifier: Apache-2.0
"""Exercise bounded dispatch and draining with deliberately blocked requests."""

# Standard
from unittest.mock import Mock
import asyncio

# Third Party
import pytest

# First Party
from lmcache.cli.commands.bench.engine_bench.request_sender import RequestSender
from lmcache.cli.commands.bench.engine_bench.runner import RequestRunner
from lmcache.cli.commands.bench.engine_bench.stats import RequestResult


@pytest.mark.asyncio
async def test_batch_drains_after_failure() -> None:
    """An error stops a queued request and waits for the other active stream."""
    started: list[str] = []
    both_active = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def send(
        request_id: str, messages: list[dict[str, str]], **kwargs: object
    ) -> RequestResult:
        started.append(request_id)
        if len(started) == 2:
            both_active.set()
        await both_active.wait()
        if request_id == "0":
            raise RuntimeError("stream failed")
        await release.wait()
        finished.set()
        return Mock(spec=RequestResult)

    sender = Mock(spec=RequestSender)
    sender.send_request.side_effect = send
    runner = RequestRunner(sender)
    task = asyncio.create_task(runner.batch(["a", "b", "c"], 1, 2, Mock()))
    await asyncio.wait_for(both_active.wait(), timeout=5)
    assert started == ["0", "1"]
    assert not task.done()
    release.set()
    with pytest.raises(RuntimeError, match="stream failed"):
        await asyncio.wait_for(task, timeout=5)
    assert finished.is_set()
    assert started == ["0", "1"]

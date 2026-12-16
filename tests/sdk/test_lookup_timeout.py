# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK lookup results over the real gRPC transport."""

# Standard
from collections.abc import Iterator
from contextlib import closing, contextmanager
from queue import Queue
from threading import Event
from typing import Literal
from unittest.mock import Mock

# Third Party
import pytest
import requests
import torch

# First Party
from lmcache.sdk import kvcache
from lmcache.sdk.context import LMCacheSDKContext, LMCacheSDKError
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server import GrpcMultiprocessServer
from lmcache.v1.platform.devices.cpu.shm import CpuShmTensorWrapper
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.qstore import QRingInfo

CHUNK_SIZE = 256
MODEL_NAME = "test-model"


class LookupHandlers:
    """Provide a hit or miss, with an optional RPC held past the SDK timeout."""

    def __init__(self, hit_tokens: int, delayed_rpc: str | None) -> None:
        self.hit_tokens = hit_tokens
        self.delayed_rpc = delayed_rpc
        self.release = Event()
        self.lookup_ids: Queue[str] = Queue()
        self.ended_ids: Queue[str] = Queue()
        self.replies: Queue[int] = Queue()
        self.freed_ids: Queue[str] = Queue()
        self.fail_cleanup: Literal["END_SESSION", "FREE_LOOKUP_LOCKS"] | None = None
        self.delay_after_replies = 0

    @request_handler(HandlerType.BLOCKING)
    def get_q_ring(self, model_name: str, world_size: int) -> list[QRingInfo]:
        """Complete registration with a CPU ring that no lookup transfers data into."""
        ring = CpuShmTensorWrapper.wrap(torch.empty(0, 1))
        return [QRingInfo(1, 0, [ring], [], 0)]

    @request_handler(HandlerType.BLOCKING)
    def lookup(self, key: IPCCacheServerKey, tp_size: int) -> None:
        """Record the submitted request and optionally delay its acknowledgment."""
        self.lookup_ids.put(key.request_id)
        if self.delayed_rpc == "LOOKUP":
            assert self.release.wait(timeout=5)

    @request_handler(HandlerType.BLOCKING)
    def query_prefetch_status(self, request_id: str) -> int | None:
        """Return the configured hit length after the optional response delay."""
        if (
            self.delayed_rpc == "QUERY_PREFETCH_STATUS"
            and self.replies.qsize() >= self.delay_after_replies
        ):
            assert self.release.wait(timeout=5)
        self.replies.put(self.hit_tokens)
        return self.hit_tokens

    @request_handler(HandlerType.BLOCKING)
    def end_session(self, request_id: str) -> None:
        """Record the request whose session the SDK ended."""
        self.ended_ids.put(request_id)
        if self.fail_cleanup == "END_SESSION":
            raise NotImplementedError("END_SESSION unavailable")

    @request_handler(HandlerType.BLOCKING)
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Record which warm-up locks the SDK releases."""
        self.freed_ids.put(key.request_id)
        if self.fail_cleanup == "FREE_LOOKUP_LOCKS":
            raise NotImplementedError("FREE_LOOKUP_LOCKS unavailable")


@pytest.fixture
def sdk_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply HTTP metadata for a dense KV layout with one group and one worker."""
    config = Mock(spec=requests.Response)
    config.json.return_value = {"mp": {"chunk_size": CHUNK_SIZE}}
    status = Mock(spec=requests.Response)
    status.json.return_value = {
        "cache_context_meta": {
            "1": {
                "model_name": MODEL_NAME,
                "world_size": 1,
                "kv_cache_layout": {
                    "kernel_groups": [
                        {"tokens_per_block": CHUNK_SIZE, "slots_per_block": CHUNK_SIZE}
                    ]
                },
            }
        },
        "object_layouts": [
            {
                "model_name": MODEL_NAME,
                "world_size": 1,
                "object_groups": [
                    {
                        "object_group_idx": 0,
                        "kind": "attention",
                        "num_chunks_in_sw": -1,
                        "chunk_object_shapes": [[2, 1, CHUNK_SIZE, 1]],
                        "chunk_object_dtypes": ["float16"],
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(requests, "get", Mock(side_effect=[config, status]))


@contextmanager
def _connected(handlers: LookupHandlers) -> Iterator[LMCacheSDKContext]:
    """Open a CPU SDK context and unblock any delayed handler before shutdown."""
    server = GrpcMultiprocessServer(
        "grpc://127.0.0.1:0",
        max_cpu_workers=2,
        max_gpu_workers=1,
        grpc_server_workers=2,
    )
    try:
        server.add_modules([handlers])
        server.start()
        url = f"grpc://127.0.0.1:{server.bound_port}"
        with closing(
            kvcache.connect(url, "http://localhost", MODEL_NAME, timeout=0.5)
        ) as ctx:
            yield ctx
    finally:
        handlers.release.set()
        server.close(wait=True)


@pytest.mark.usefixtures("sdk_metadata")
@pytest.mark.parametrize(
    ("hit_tokens", "delayed_rpc"),
    [
        (0, None),
        (CHUNK_SIZE, None),
        (CHUNK_SIZE, "LOOKUP"),
        (CHUNK_SIZE, "QUERY_PREFETCH_STATUS"),
    ],
    ids=["miss", "hit", "submission-timeout", "status-timeout"],
)
def test_lookup_distinguishes_a_miss_from_a_timeout(
    hit_tokens: int, delayed_rpc: str | None
) -> None:
    """Return the hit length or raise an SDK error caused by a timeout."""
    handlers = LookupHandlers(hit_tokens, delayed_rpc)
    with _connected(handlers) as ctx:
        if delayed_rpc is None:
            assert ctx.lookup(range(CHUNK_SIZE)) == hit_tokens
        else:
            with pytest.raises(LMCacheSDKError, match=delayed_rpc) as exc:
                ctx.lookup(range(CHUNK_SIZE))
            assert isinstance(exc.value.__cause__, TimeoutError)

        assert handlers.ended_ids.get_nowait() == handlers.lookup_ids.get_nowait()
        handlers.release.set()
        if delayed_rpc != "LOOKUP":
            assert handlers.replies.get(timeout=5) == hit_tokens


@pytest.mark.usefixtures("sdk_metadata")
@pytest.mark.parametrize("delayed_rpc", [None, "LOOKUP"])
def test_end_session_failure_preserves_lookup_error(delayed_rpc: str | None) -> None:
    """Surface cleanup errors only when the lookup itself succeeded."""
    handlers = LookupHandlers(CHUNK_SIZE, delayed_rpc)
    handlers.fail_cleanup = "END_SESSION"
    with _connected(handlers) as ctx:
        if delayed_rpc is None:
            with pytest.raises(MPRequestError, match="END_SESSION"):
                ctx.lookup(range(CHUNK_SIZE))
        else:
            with pytest.raises(LMCacheSDKError, match="LOOKUP") as exc:
                ctx.lookup(range(CHUNK_SIZE))
            assert isinstance(exc.value.__cause__, TimeoutError)


@pytest.mark.usefixtures("sdk_metadata")
@pytest.mark.parametrize("fail_cleanup", [None, "END_SESSION", "FREE_LOOKUP_LOCKS"])
def test_retrieve_timeout_releases_warmup_locks(
    fail_cleanup: Literal["END_SESSION", "FREE_LOOKUP_LOCKS"] | None,
) -> None:
    """Attempt both session closes and warm-up lock release after a timeout."""
    handlers = LookupHandlers(CHUNK_SIZE, "QUERY_PREFETCH_STATUS")
    handlers.delay_after_replies = 1
    handlers.fail_cleanup = fail_cleanup
    with _connected(handlers) as ctx:
        with pytest.raises(LMCacheSDKError, match="QUERY_PREFETCH_STATUS") as exc:
            ctx.retrieve(range(CHUNK_SIZE))
        assert isinstance(exc.value.__cause__, TimeoutError)
        warmup = handlers.lookup_ids.get_nowait()
        transfer = handlers.lookup_ids.get_nowait()
        assert handlers.freed_ids.get_nowait() == warmup
        assert {handlers.ended_ids.get_nowait(), handlers.ended_ids.get_nowait()} == {
            warmup,
            transfer,
        }

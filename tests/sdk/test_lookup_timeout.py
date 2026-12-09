# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK lookup results over the real gRPC transport."""

# Standard
from contextlib import closing
from queue import Queue
from threading import Event
from unittest.mock import Mock

# Third Party
import pytest
import requests
import torch

# First Party
from lmcache.sdk import kvcache
from lmcache.sdk.context import LMCacheSDKError
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server import GrpcMultiprocessServer
from lmcache.v1.platform.devices.cpu.shm import CpuShmTensorWrapper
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
        if self.delayed_rpc == "QUERY_PREFETCH_STATUS":
            assert self.release.wait(timeout=5)
        self.replies.put(self.hit_tokens)
        return self.hit_tokens

    @request_handler(HandlerType.BLOCKING)
    def end_session(self, request_id: str) -> None:
        """Record the request whose session the SDK ended."""
        self.ended_ids.put(request_id)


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
    finally:
        handlers.release.set()
        server.close(wait=True)

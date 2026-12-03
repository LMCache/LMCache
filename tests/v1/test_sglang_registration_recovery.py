# SPDX-License-Identifier: Apache-2.0
"""Check SGLang recovery when a live MP server loses the worker registration."""

# Standard
from contextlib import ExitStack
from pathlib import Path
from typing import Literal
import time

# Third Party
from transformers import LlamaConfig
import pytest
import torch
import yaml

# First Party
from lmcache.integration.sglang.unified_lmcache_mp_connector import (
    UnifiedLMCacheMPConnector,
)
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.gc_monitor import shutdown_gc_monitor
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.server import run_cache_server
from lmcache.v1.multiprocess.transport.grpc_impl.server_base import (
    GrpcMultiprocessServerBase,
)

# The standalone LMCache CPU unit-test environment omits SGLang.
model_config = pytest.importorskip("sglang.srt.configs.model_config")
allocator = pytest.importorskip("sglang.srt.mem_cache.allocator.token")
memory_pool = pytest.importorskip("sglang.srt.mem_cache.memory_pool")
components = pytest.importorskip("sglang.srt.mem_cache.unified_cache.components")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["engine_driven", "lmcache_driven"])
def test_sglang_recovers_registration_while_ping_succeeds(
    tmp_path: Path, mode: Literal["engine_driven", "lmcache_driven"]
) -> None:
    """A successful PING cannot hide the loss of either KV registration.

    Args:
        tmp_path: Test directory for local engine and connector configuration.
        mode: Transfer context whose server-side registration will be removed.
    """
    eviction = EvictionConfig(eviction_policy="LRU")
    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=8 << 20, use_lazy=True, shm_name=""
            ),
        ),
        eviction_config=eviction,
    )
    with ExitStack() as cleanup:
        cleanup.callback(shutdown_gc_monitor)
        cleanup.callback(lambda: get_event_bus().stop())
        started = run_cache_server(
            MPServerConfig(
                host="127.0.0.1", port=0, chunk_size=8, supported_transfer_mode=mode
            ),
            storage_config,
            ObservabilityConfig(grpc_metrics_enabled=False),
            return_engine=True,
            start_prometheus_http_server=False,
        )
        assert started is not None
        server, engine = started
        cleanup.callback(engine.close)
        cleanup.callback(server.close)
        assert isinstance(server, GrpcMultiprocessServerBase)
        config = tmp_path / "lmcache.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "mp_host": "127.0.0.1",
                    "mp_port": server.bound_port,
                    "extra_config": {
                        "lmcache.mp.mp_transfer_mode": mode,
                        "lmcache.mp.mq_timeout": 2,
                        "lmcache.mp.heartbeat_interval": 0.3,
                    },
                }
            ),
            encoding="utf-8",
        )
        model_path = tmp_path / "model"
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(model_path)
        model = model_config.ModelConfig(str(model_path), trust_remote_code=False)
        pool = memory_pool.MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        connector = UnifiedLMCacheMPConnector(
            config_file=str(config),
            model_config=model,
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            page_size=1,
            token_to_kv_pool_allocator=allocator.TokenToKVPoolAllocator(
                32, torch.float32, "cpu", pool, False
            ),
            req_to_token_pool=memory_pool.ReqToTokenPool(1, 32, "cpu", False),
            tree_components=(components.ComponentType.FULL,),
            mamba_component=None,
            sliding_window_size=None,
        )
        cleanup.callback(connector.close)
        client = RequestClientFactory.create(connector.server_url)
        cleanup.callback(client.close)

        instance_id = connector.instance_id
        if mode == "engine_driven":
            registration = "register_kv_cache_engine_driven_context"
            unregister = client.unregister_kv_cache_engine_driven_context
        else:
            registration = "register_kv_cache"
            unregister = client.unregister_kv_cache

        assert client.ping_registered(instance_id, registration).result(timeout=2)
        unregister(instance_id).result(timeout=2)
        assert client.ping(instance_id).result(timeout=2)

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            registered = client.ping_registered(instance_id, registration).result(
                timeout=2
            )
            if registered and connector.is_healthy:
                break
            time.sleep(0.02)
        else:
            pytest.fail("SGLang did not restore its KV registration on a live server")

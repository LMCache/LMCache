# SPDX-License-Identifier: Apache-2.0
"""Tests for MP HTTP server routes and lifespan wiring."""

# Standard
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock
import asyncio

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import torch
import uvicorn.config

# First Party
from lmcache.v1.common.logging import HTTP_LOG_LEVELS
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.mp_coordinator import cache_events as cache_events_module
from lmcache.v1.mp_coordinator.cache_events import (
    CacheEventSink,
)
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess import http_server as http_server_module
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    HTTPFrontendConfig,
    KafkaCacheEventSinkConfig,
    MPServerConfig,
    P2PConfig,
)
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_server import app
import lmcache.lmcache_native as lmcache_native


def test_lifespan_owns_transport_neutral_request_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HTTP lifecycle exposes and closes the transport-neutral RequestServer."""
    request_server = MagicMock()
    engine = MagicMock()
    event_bus = MagicMock()
    mp_config = MagicMock()
    mp_config.runtime_plugin_config.locations = []

    monkeypatch.setattr(
        http_server_module,
        "_configs",
        {
            "mp": mp_config,
            "storage_manager": MagicMock(),
            "observability": MagicMock(),
        },
    )
    monkeypatch.setattr(
        http_server_module,
        "run_cache_server",
        MagicMock(return_value=(request_server, engine)),
    )
    monkeypatch.setattr(http_server_module, "build_context", MagicMock())
    monkeypatch.setattr(
        http_server_module,
        "get_event_bus",
        MagicMock(return_value=event_bus),
    )

    async def exercise_lifespan() -> None:
        test_app = FastAPI()
        async with http_server_module.lifespan(test_app):
            assert test_app.state.request_server is request_server
            assert test_app.state.engine is engine

    asyncio.run(exercise_lifespan())

    request_server.close.assert_called_once_with()
    engine.close.assert_called_once_with()
    event_bus.stop.assert_called_once_with()


def _patch_lifespan_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    coordinator_config: CoordinatorConfig,
    request_server: MagicMock,
    engine: MagicMock,
    event_bus: MagicMock,
) -> None:
    """Point the lifespan at stand-ins so it runs without a cache engine.

    Coordinator registration is replaced by a task that never contacts a
    coordinator, so a config with a URL exercises the wiring only.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        coordinator_config: Coordinator settings the lifespan reads.
        request_server: Returned by the patched ``run_cache_server``.
        engine: Returned by the patched ``run_cache_server``.
        event_bus: Returned by the patched ``get_event_bus``.
    """
    monkeypatch.setattr(
        http_server_module,
        "_configs",
        {
            "mp": MPServerConfig(),
            "storage_manager": MagicMock(),
            "observability": ObservabilityConfig(),
            "http": HTTPFrontendConfig(),
            "coordinator": coordinator_config,
        },
    )
    monkeypatch.setattr(
        http_server_module,
        "run_cache_server",
        MagicMock(return_value=(request_server, engine)),
    )
    monkeypatch.setattr(http_server_module, "build_context", MagicMock())
    monkeypatch.setattr(
        http_server_module,
        "get_event_bus",
        MagicMock(return_value=event_bus),
    )

    async def _never_registers(*args: object, **kwargs: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(http_server_module, "keep_registered", _never_registers)


def test_event_reporting_builds_sink_from_transport_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The lifespan passes the coordinator and MP auth configs to the sink."""
    coordinator_config = CoordinatorConfig(
        url="http://coordinator:9300",
        event_reporting=True,
        event_sink_config=KafkaCacheEventSinkConfig(bootstrap_servers="broker:9092"),
    )
    request_server = MagicMock()
    engine = MagicMock()
    event_bus = MagicMock()
    create_sink = MagicMock(return_value=MagicMock(spec=CacheEventSink))
    _patch_lifespan_dependencies(
        monkeypatch, coordinator_config, request_server, engine, event_bus
    )
    key_file = tmp_path / "coordinator-key"
    key_file.write_text("secret\n", encoding="utf-8")
    http_server_module._configs["mp"].api_key_files = [str(key_file)]
    monkeypatch.setattr(cache_events_module, "create_cache_event_sink", create_sink)

    async def exercise_lifespan() -> None:
        async with http_server_module.lifespan(FastAPI()):
            create_sink.assert_called_once_with(coordinator_config, [str(key_file)])
            event_bus.register_subscriber.assert_called_once()

    asyncio.run(exercise_lifespan())

    event_bus.stop.assert_called_once_with()
    request_server.close.assert_called_once_with()
    engine.close.assert_called_once_with()


def test_http_event_reporting_without_coordinator_url_registers_no_subscriber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default HTTP transport still needs a coordinator URL to report."""
    coordinator_config = CoordinatorConfig(event_reporting=True)
    event_bus = MagicMock()
    create_sink = MagicMock()
    _patch_lifespan_dependencies(
        monkeypatch, coordinator_config, MagicMock(), MagicMock(), event_bus
    )
    monkeypatch.setattr(cache_events_module, "create_cache_event_sink", create_sink)

    async def exercise_lifespan() -> None:
        async with http_server_module.lifespan(FastAPI()):
            create_sink.assert_not_called()
            event_bus.register_subscriber.assert_not_called()

    asyncio.run(exercise_lifespan())


def _start_server_with_p2p(
    monkeypatch: pytest.MonkeyPatch,
    p2p_config: P2PConfig,
    store_policy: str = "default",
    prefetch_policy: str = "default",
) -> StorageManagerConfig:
    """Run ``run_http_server`` without serving and return the storage
    manager configuration the server would start with."""
    size = 1 << 20
    storage_manager_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=size, use_lazy=False, init_size_in_bytes=size
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        store_policy=store_policy,
        prefetch_policy=prefetch_policy,
    )
    monkeypatch.setattr(http_server_module, "_configs", {})
    monkeypatch.setattr(http_server_module.uvicorn, "Server", MagicMock())
    http_server_module.run_http_server(
        HTTPFrontendConfig(),
        MPServerConfig(p2p_config=p2p_config),
        storage_manager_config,
        ObservabilityConfig(),
        CoordinatorConfig(url="http://coordinator:9000"),
    )
    return http_server_module.app.state.configs["storage_manager"]


@pytest.mark.parametrize(
    ("enable_write", "chosen", "expected"),
    [
        pytest.param(
            True,
            ("default", "default"),
            ("p2p", "skip_l1"),
            id="writes-select-both-policies",
        ),
        pytest.param(
            True,
            ("p2p", "default"),
            ("p2p", "skip_l1"),
            id="an-explicit-p2p-store-policy-still-selects-the-prefetch-policy",
        ),
        pytest.param(
            True,
            ("skip_l1", "default"),
            ("skip_l1", "skip_l1"),
            id="an-explicit-store-policy-is-kept",
        ),
        pytest.param(
            True,
            ("default", "retain"),
            ("p2p", "retain"),
            id="an-explicit-prefetch-policy-is-kept",
        ),
        pytest.param(
            False,
            ("default", "default"),
            ("default", "default"),
            id="no-writes-no-change",
        ),
    ],
)
def test_p2p_write_picks_the_store_and_prefetch_policies(
    monkeypatch: pytest.MonkeyPatch,
    enable_write: bool,
    chosen: tuple[str, str],
    expected: tuple[str, str],
) -> None:
    started_with = _start_server_with_p2p(
        monkeypatch,
        P2PConfig(advertise_url="10.0.0.1:8700", enable_write=enable_write),
        store_policy=chosen[0],
        prefetch_policy=chosen[1],
    )

    assert (started_with.store_policy, started_with.prefetch_policy) == expected


@pytest.mark.parametrize("load_mode", ["l1", "gdr"])
def test_p2p_through_a_transfer_channel_needs_a_single_l1_region(
    monkeypatch: pytest.MonkeyPatch, load_mode: str
) -> None:
    """Load modes that register the L1 with a transfer channel refuse a
    Device-DAX L1, which is not one region."""
    size = 1 << 20
    devdax = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=size,
                use_lazy=False,
                devdax_path="/dev/dax0.0",
                shm_name="",
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    monkeypatch.setattr(http_server_module, "_configs", {})
    monkeypatch.setattr(http_server_module.uvicorn, "Server", MagicMock())
    p2p_config = P2PConfig(
        advertise_url="10.0.0.1:8700",
        load_mode=load_mode,  # type: ignore[arg-type]
        transfer_engine="nixl",
    )
    with pytest.raises(ValueError, match="single L1 memory region"):
        http_server_module.run_http_server(
            HTTPFrontendConfig(),
            MPServerConfig(p2p_config=p2p_config),
            devdax,
            ObservabilityConfig(),
            CoordinatorConfig(url="http://coordinator:9000"),
        )


def test_p2p_write_without_p2p_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="--p2p-advertise-url"):
        _start_server_with_p2p(monkeypatch, P2PConfig(enable_write=True))


def test_registration_carries_the_modules_discovery_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the modules publish reaches the coordinator with the registration."""
    engine = MagicMock(discovery_metadata={"slab": "{}"})
    _patch_lifespan_dependencies(
        monkeypatch,
        CoordinatorConfig(url="http://coordinator:9300"),
        MagicMock(),
        engine,
        MagicMock(),
    )
    registered: dict[str, object] = {}

    async def register(*args: object, **kwargs: object) -> None:
        registered.update(kwargs)

    monkeypatch.setattr(http_server_module, "keep_registered", register)

    async def exercise_lifespan() -> None:
        async with http_server_module.lifespan(FastAPI()):
            await asyncio.sleep(0)

    asyncio.run(exercise_lifespan())

    assert registered["metadata"] == {"slab": "{}"}


def test_shutdown_flushes_cache_events_before_deregistering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coordinator fences a server's L1 when it deregisters, so the
    final cache-event flush has to reach it first."""
    order: list[str] = []
    event_bus = MagicMock()
    event_bus.stop.side_effect = lambda: order.append("event bus stopped")
    _patch_lifespan_dependencies(
        monkeypatch,
        CoordinatorConfig(url="http://coordinator:9300"),
        MagicMock(),
        MagicMock(),
        event_bus,
    )

    async def registered_until_cancelled(*args: object, **kwargs: object) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            order.append("deregistered")

    monkeypatch.setattr(
        http_server_module, "keep_registered", registered_until_cancelled
    )

    async def exercise_lifespan() -> None:
        async with http_server_module.lifespan(FastAPI()):
            await asyncio.sleep(0)

    asyncio.run(exercise_lifespan())

    assert order == ["event bus stopped", "deregistered"]


def _make_kv_tensors(
    num_layers: int = 2,
    num_blocks: int = 4,
    block_size: int = 4,
    num_heads: int = 2,
    head_size: int = 8,
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Create deterministic CPU KV tensors for testing."""
    torch.manual_seed(42)
    return [
        torch.randn(
            2,
            num_blocks,
            block_size,
            num_heads,
            head_size,
            dtype=dtype,
        )
        for _ in range(num_layers)
    ]


@pytest.fixture
def mock_gpu_ctx():
    """Create a mock GPUCacheContext with kv_tensors."""
    ctx = MagicMock()
    tensors = _make_kv_tensors()
    type(ctx).kv_tensors = PropertyMock(return_value=tensors)
    type(ctx).block_size = PropertyMock(return_value=4)
    # KV tensors are built as [2, NB, BS, NH, HS] -> NL_X_TWO_NB_BS_NH_HS;
    # one homogeneous kernel group, so every layer reports the same format.
    fmt = lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    ctx.engine_kv_formats.return_value = [fmt]
    ctx.engine_kv_format_per_layer.return_value = [fmt] * len(tensors)
    return ctx


@pytest.fixture
def mock_mixed_engine():
    """Engine whose context mixes two KV formats (a key+value layer and a
    key-only layer), so the endpoint gathers each along its own axis."""
    ctx = MagicMock()
    kv_kv = torch.randn(2, 4, 4, 2, 8)
    kv_idx = torch.randn(4, 4, 8)
    type(ctx).kv_tensors = PropertyMock(return_value=[kv_kv, kv_idx])
    ctx.engine_kv_format_per_layer.return_value = [
        lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
        lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
    ]
    engine = MagicMock()
    engine.cache_contexts = {0: ctx}
    return engine


@pytest.fixture
def mock_engine(mock_gpu_ctx):
    """Create a mock engine with cache_contexts."""
    engine = MagicMock()
    engine.cache_contexts = {0: mock_gpu_ctx}
    return engine


@pytest.fixture
def client_with_engine(mock_engine):
    """Create a test client with a mocked engine wired onto the per-app context.

    The cache handlers resolve the engine through ``get_context`` (i.e.
    ``app.state.context``), so the context must be built, not just
    ``app.state.engine``.
    """
    app.state.engine = mock_engine
    app.state.context = build_context(mock_engine)
    client = TestClient(app)
    yield client
    client.close()
    app.state.engine = None
    app.state.context = None


@pytest.fixture
def client_no_engine():
    """Create a test client without an engine/context."""
    app.state.engine = None
    app.state.context = None
    client = TestClient(app)
    yield client
    client.close()


class TestCacheChecksumsEndpoint:
    """Tests for POST /cache/checksums."""

    def test_success_basic(self, client_with_engine):
        """Basic successful checksum request."""
        # chunk_size is in blocks; 1 block + chunk_size=1 -> 1 chunk.
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["chunk_size"] == 1
        assert data["num_chunks"] == 1
        assert len(data["chunk_checksums"]) == 1
        assert "block_id_ranges" in data

    def test_success_layerwise(self, client_with_engine):
        """Layerwise mode returns per-layer checksums."""
        resp = client_with_engine.post(
            "/cache/checksums",
            json={"block_ids": [0], "chunk_size": 1, "layerwise": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["layerwise"] is True
        cks = data["chunk_checksums"]
        assert "layer_0" in cks
        assert "layer_1" in cks

    def test_deterministic(self, client_with_engine):
        """Same request produces identical checksums."""
        body = {"block_ids": [0], "chunk_size": 1}
        d1 = client_with_engine.post("/cache/checksums", json=body).json()
        d2 = client_with_engine.post("/cache/checksums", json=body).json()
        assert d1["chunk_checksums"] == d2["chunk_checksums"]

    def test_mixed_format_supported(self, mock_mixed_engine):
        """Two different KV formats are gathered per layer, not rejected."""
        app.state.engine = mock_mixed_engine
        app.state.context = build_context(mock_mixed_engine)
        client = TestClient(app)
        try:
            resp = client.post(
                "/cache/checksums",
                json={"block_ids": [0], "chunk_size": 1, "layerwise": True},
            )
        finally:
            client.close()
            app.state.engine = None
            app.state.context = None
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        # Both layers checksummed despite different formats / block axes.
        assert set(data["chunk_checksums"]) == {"layer_0", "layer_1"}

    def test_range_block_ids(self, client_with_engine):
        """Two block ids -> two single-block chunks."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0, 1], "chunk_size": 1}
        )
        assert resp.status_code == 200
        data = resp.json()
        # 2 blocks, chunk_size=1 block -> 2 chunks
        assert data["num_chunks"] == 2

    def test_multiple_block_ids(self, client_with_engine):
        """Three block ids -> three single-block chunks."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0, 1, 2], "chunk_size": 1}
        )
        assert resp.status_code == 200
        data = resp.json()
        # 3 blocks, chunk_size=1 block -> 3 chunks
        assert data["num_chunks"] == 3

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    def test_no_engine(self, client_no_engine):
        """503 when the engine/context is not initialized."""
        resp = client_no_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        assert resp.status_code == 503

    def test_no_cache_contexts(self, client_with_engine, mock_engine):
        """501 when engine has no cache_contexts attribute."""
        mock_engine.cache_contexts = None
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        assert resp.status_code == 501

    def test_unknown_instance_id(self, client_with_engine):
        """404 when instance_id is not registered."""
        resp = client_with_engine.post(
            "/cache/checksums",
            json={"block_ids": [0], "chunk_size": 1, "instance_id": 99},
        )
        assert resp.status_code == 404

    def test_missing_block_ids(self, client_with_engine):
        """400 when block_ids is empty."""
        resp = client_with_engine.post("/cache/checksums", json={"chunk_size": 1})
        assert resp.status_code == 400
        assert "block_ids" in resp.json()["detail"]

    def test_missing_chunk_size(self, client_with_engine):
        """400 when chunk_size is missing (defaults to 0)."""
        resp = client_with_engine.post("/cache/checksums", json={"block_ids": [0]})
        assert resp.status_code == 400
        assert "chunk_size" in resp.json()["detail"]

    def test_zero_chunk_size(self, client_with_engine):
        """400 when chunk_size is zero."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 0}
        )
        assert resp.status_code == 400

    def test_negative_chunk_size(self, client_with_engine):
        """400 when chunk_size is negative."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": -1}
        )
        assert resp.status_code == 400

    def test_empty_kv_caches(self, client_with_engine, mock_gpu_ctx):
        """404 when kv_tensors is empty."""
        type(mock_gpu_ctx).kv_tensors = PropertyMock(
            return_value=[],
        )
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        assert resp.status_code == 404

    # ------------------------------------------------------------------
    # Chunk boundary edge cases
    # ------------------------------------------------------------------

    def test_partial_last_chunk(self, client_with_engine):
        """3 blocks with chunk_size=2 blocks -> 2 chunks (2+1)."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0, 1, 2], "chunk_size": 2}
        )
        data = resp.json()
        assert data["num_chunks"] == 2
        assert len(data["chunk_checksums"]) == 2

    def test_single_block_single_chunk(self, client_with_engine):
        """Single block with chunk_size=1 block produces one chunk."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        data = resp.json()
        assert data["num_chunks"] == 1

    # ------------------------------------------------------------------
    # Checksum validity
    # ------------------------------------------------------------------

    def test_checksums_are_valid_md5(self, client_with_engine):
        """All checksums are 32-char hex strings."""
        # 2 blocks, chunk_size=1 block -> 2 md5 digests.
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0, 1], "chunk_size": 1}
        )
        data = resp.json()
        for cksum in data["chunk_checksums"]:
            assert len(cksum) == 32
            int(cksum, 16)  # must be valid hex

    def test_block_id_ranges_in_response(
        self,
        client_with_engine,
    ):
        """Response includes compressed block_id_ranges."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0], "chunk_size": 1}
        )
        data = resp.json()
        assert "block_id_ranges" in data
        # Single block id is kept as-is (no range compression).
        assert data["block_id_ranges"] == [0]

    # ------------------------------------------------------------------
    # block_ids addressing
    # ------------------------------------------------------------------

    def test_block_ids_basic(self, client_with_engine):
        """block_ids with a block-level chunk_size."""
        # 2 blocks, chunk_size=1 block -> 2 chunks.
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": [0, 1], "chunk_size": 1}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["num_chunks"] == 2
        assert data["block_id_ranges"] == [0, 1]

    def test_block_ids_invalid_type(self, client_with_engine):
        """422 when block_ids is not a list of ints (FastAPI validation)."""
        resp = client_with_engine.post(
            "/cache/checksums", json={"block_ids": "abc", "chunk_size": 1}
        )
        assert resp.status_code == 422


class TestHealthAndMiscEndpoints:
    """Smoke tests for other endpoints on the MP HTTP server."""

    @pytest.fixture(autouse=True)
    def _reset_state(self):
        yield
        app.state.engine = None
        app.state.context = None

    def test_root(self, client_no_engine):
        """GET / returns ok."""
        resp = client_no_engine.get("/")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_healthcheck_no_engine(self, client_no_engine):
        """503 when engine is not set."""
        resp = client_no_engine.get("/healthcheck")
        assert resp.status_code == 503

    def test_healthcheck_with_engine(
        self,
        client_with_engine,
    ):
        """200 when engine is available."""
        resp = client_with_engine.get("/healthcheck")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    def test_clear_cache_no_engine(self, client_no_engine):
        """503 when engine/context is not set."""
        resp = client_no_engine.post("/cache/clear", json={})
        assert resp.status_code == 503

    def test_clear_cache_success(
        self,
        client_with_engine,
        mock_engine,
    ):
        """200 and engine.clear() called."""
        resp = client_with_engine.post("/cache/clear", json={"tier": "l1"})
        assert resp.status_code == 200
        mock_engine.clear.assert_called_once_with(force=False)

    def test_status_no_engine(self, client_no_engine):
        """503 when engine is not set."""
        resp = client_no_engine.get("/status")
        assert resp.status_code == 503

    def test_status_success(
        self,
        client_with_engine,
        mock_engine,
    ):
        """200 and engine.report_status() called."""
        mock_engine.report_status.return_value = {"ok": True}
        resp = client_with_engine.get("/status")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True


@pytest.mark.parametrize(
    ("http_config", "log_level", "access_log"),
    [
        pytest.param(HTTPFrontendConfig(), "info", True, id="defaults"),
        pytest.param(
            HTTPFrontendConfig(http_log_level="warning", http_access_log=False),
            "warning",
            False,
            id="quiet",
        ),
    ],
)
def test_http_logging_settings_reach_uvicorn(
    monkeypatch: pytest.MonkeyPatch,
    http_config: HTTPFrontendConfig,
    log_level: str,
    access_log: bool,
) -> None:
    """The HTTP server starts uvicorn with the configured log level and
    access-log switch."""
    size = 1 << 20
    server_cls = MagicMock()
    monkeypatch.setattr(http_server_module, "_configs", {})
    monkeypatch.setattr(http_server_module.uvicorn, "Server", server_cls)
    http_server_module.run_http_server(
        http_config,
        MPServerConfig(),
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=size, use_lazy=False, init_size_in_bytes=size
                ),
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
        ),
        ObservabilityConfig(),
        CoordinatorConfig(),
    )

    (uvicorn_config,) = server_cls.call_args.args
    assert uvicorn_config.log_level == log_level
    assert uvicorn_config.access_log is access_log


def test_http_log_levels_match_uvicorn() -> None:
    """``--http-log-level`` offers exactly the levels uvicorn accepts, so a
    uvicorn release that adds or drops a level fails here."""
    assert set(HTTP_LOG_LEVELS) == set(uvicorn.config.LOG_LEVELS)

# SPDX-License-Identifier: Apache-2.0
"""External L1 eviction through the MP CLI and storage manager."""

# Standard
from collections.abc import Iterator
from pathlib import Path
import gc
import importlib
import json
import os
import subprocess
import sys
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.usage_telemetry import MPServerMessage
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import EvictionConfig, parse_args
from lmcache.v1.distributed.eviction_policy.factory import (
    CreateEvictionPolicy,
    create_l1_eviction_policy,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.mp_observability.event_bus import (
    EventBusConfig,
    get_event_bus,
    init_event_bus,
)
from lmcache.v1.mp_observability.gc_monitor import GCMonitorConfig, shutdown_gc_monitor
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.server import run_cache_server
from tests.import_utils import lmcache_subprocess_env
import lmcache.v1.memory_management as memory_management


@pytest.fixture
def plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Expose an unregistered policy module outside the checkout."""
    name = "sample_l1_policy"
    (tmp_path / f"{name}.py").write_text(
        """\
from threading import Event
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.eviction_policy import LRUEvictionPolicy

instances = []

class TrackLRU(LRUEvictionPolicy):
    def __init__(self):
        super().__init__()
        self.removed = Event()
        instances.append(self)

    def on_keys_removed(self, keys):
        super().on_keys_removed(keys)
        self.removed.set()

class Broken(LRUEvictionPolicy):
    def __init__(self):
        raise RuntimeError("eviction setup failed")

class Incomplete(EvictionPolicy):
    pass

class Invalid(LRUEvictionPolicy):
    get_eviction_actions = None
"""
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield name
    finally:
        sys.modules.pop(name, None)


def test_server_rejects_failed_constructor(plugin: str, tmp_path: Path) -> None:
    """The CLI surfaces plugin failures and never silently falls back to LRU."""
    env = lmcache_subprocess_env()
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env["PYTHONPATH"]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lmcache.cli.main",
            "server",
            "--l1-size-gb",
            "0.03125",
            "--no-l1-use-lazy",
            "--eviction-policy",
            f"{plugin}:Broken",
            "--http-port",
            "0",
            "--port",
            "0",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "eviction setup failed" in result.stderr, result.stderr
    assert result.returncode > 0


@pytest.fixture
def host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use ordinary host memory in place of pinned allocations."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *a, **kw: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **kw: None)


def test_failed_start_releases_observers(plugin: str, host_memory: None) -> None:
    """An embedded server must release its event bus and GC callback."""
    config = parse_args(
        [
            "--l1-size-gb",
            "0.03125",
            "--no-l1-use-lazy",
            "--eviction-policy",
            f"{plugin}:Broken",
        ]
    )
    observers = ObservabilityConfig(
        metrics_enabled=False,
        grpc_metrics_enabled=False,
        logging_enabled=False,
        gc_monitor=GCMonitorConfig(enabled=True),
    )
    before = list(gc.callbacks)
    threads = set(threading.enumerate())
    try:
        with pytest.raises(RuntimeError, match="eviction setup failed"):
            run_cache_server(
                MPServerConfig(),
                config,
                observers,
                return_engine=True,
                start_prometheus_http_server=False,
            )
        assert not any(
            t.name == "EventBus" for t in set(threading.enumerate()) - threads
        )
        assert gc.callbacks == before
    finally:
        get_event_bus().stop()
        init_event_bus(EventBusConfig(enabled=False))
        shutdown_gc_monitor()


def test_controller_evicts_with_external_policy(plugin: str, host_memory: None) -> None:
    """Run the actual L1 loop with a separate policy instance per manager."""
    selector = f"{plugin}:TrackLRU"
    config = parse_args(
        [
            "--eviction-policy",
            selector,
            "--eviction-trigger-watermark",
            "0",
            "--eviction-ratio",
            "1",
            "--l1-manager",
            '{"type":"DRAM","tag":"first","size_gb":0.03125}',
            "--l1-manager",
            json.dumps(
                {
                    "type": "DRAM",
                    "tag": "second",
                    "size_gb": 0.03125,
                    "eviction": {"eviction_policy": selector},
                }
            ),
        ]
    )
    assert plugin not in sys.modules
    manager = StorageManager(config)
    try:
        first, second = importlib.import_module(plugin).instances
        assert first is not second
        key = ObjectKey(b"external", "model", 0)
        objects = manager.reserve_write(
            [key], MemoryLayoutDesc([torch.Size([1024])], [torch.float32])
        )
        assert key in objects
        manager.finish_write([key], l1_owners_of(objects))
        assert first.removed.wait(5)
        assert not second.removed.is_set()
        assert manager.l1_managers()[0].get_memory_usage()[0] == 0
    finally:
        manager.close()


@pytest.mark.parametrize(
    "selection, error",
    [
        ("missing_l1_plugin:Policy", ModuleNotFoundError),
        ("sample_l1_policy:Missing", AttributeError),
        ("sample_l1_policy:Event", ValueError),
        ("sample_l1_policy:instances", ValueError),
        ("sample_l1_policy:Incomplete", ValueError),
        ("sample_l1_policy:Invalid", ValueError),
        (
            "lmcache.v1.distributed.eviction_policy:IsolatedLRUEvictionPolicy",
            ValueError,
        ),
        ("sample_l1_policy:", ValueError),
        ("sample_l1_policy:TrackLRU:Other", ValueError),
    ],
)
def test_invalid_external_policy(
    plugin: str, selection: str, error: type[Exception]
) -> None:
    """Invalid selectors fail before the controller thread starts."""
    with pytest.raises(error):
        create_l1_eviction_policy(EvictionConfig(selection))


def test_external_policy_is_l1_only(plugin: str) -> None:
    """The factory used by L2 never imports an operator module."""
    with pytest.raises(ValueError, match="Unsupported eviction policy"):
        CreateEvictionPolicy(EvictionConfig(f"{plugin}:TrackLRU"))
    assert plugin not in sys.modules


def test_per_l1_override_redacts_only_external_names(plugin: str) -> None:
    """Retain built-in names and manager order in anonymous telemetry."""
    config = parse_args(
        [
            "--eviction-policy",
            "ARC",
            "--l1-manager",
            '{"type":"DRAM","tag":"primary","size_gb":1}',
            "--l1-manager",
            json.dumps(
                {
                    "type": "DRAM",
                    "tag": "other",
                    "size_gb": 1,
                    "eviction": {"eviction_policy": f"{plugin}:TrackLRU"},
                }
            ),
        ]
    )
    assert (
        MPServerMessage.from_configs(MPServerConfig(), config).eviction_policy
        == "ARC,external"
    )
    assert plugin not in sys.modules


@pytest.mark.parametrize(
    "selector", ["FIFO", "unknown", ".invalid:Class", "module:", "a:b:c"]
)
def test_cli_rejects_invalid_selector(selector: str) -> None:
    """Keep internal-only names and malformed selectors out of CLI config."""
    with pytest.raises(SystemExit) as error:
        parse_args(["--l1-size-gb", "1", "--eviction-policy", selector])
    assert error.value.code == 2

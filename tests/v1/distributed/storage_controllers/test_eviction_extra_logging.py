# SPDX-License-Identifier: Apache-2.0

"""L1 eviction scheduling and opt-in memory usage logging."""

# Standard
import argparse
import logging
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    add_storage_manager_args,
    parse_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import EvictionAction, EvictionDestination
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)
from lmcache.v1.mp_observability.config import add_observability_args

_EVICTION_LOGGER = "lmcache.v1.distributed.storage_controllers.eviction_controller"


class TestExtraLoggingConfigPlumbing:
    def test_composed_parser_populates_eviction_config(self):
        parser = argparse.ArgumentParser()
        add_storage_manager_args(parser)
        add_observability_args(parser)
        args = parser.parse_args(
            [
                "--l1-size-gb",
                "1",
                "--eviction-policy",
                "noop",
                "--enable-extra-logging",
                "--extra-logging-interval",
                "3.0",
            ]
        )
        config = parse_args_to_config(args)
        assert config.eviction_config.extra_logging_enabled is True
        assert config.eviction_config.extra_logging_interval == 3.0

    def test_standalone_parser_defaults_to_disabled(self):
        config = parse_args(["--l1-size-gb", "1", "--eviction-policy", "noop"])
        assert config.eviction_config.extra_logging_enabled is False
        assert config.eviction_config.extra_logging_interval == 10.0


@pytest.fixture
def l1_manager():
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=torch_dev.is_available(),
            init_size_in_bytes=64 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    mgr = DramL1Manager(config)
    yield mgr
    mgr.close()


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _run_controller_and_capture(
    l1_manager: DramL1Manager, eviction_config: EvictionConfig
) -> list[str]:
    handler = _CaptureHandler()
    lg = logging.getLogger(_EVICTION_LOGGER)
    old_level = lg.level
    lg.addHandler(handler)
    lg.setLevel(logging.INFO)
    controller = L1EvictionController(
        l1_manager=l1_manager, eviction_config=eviction_config
    )
    try:
        controller.start()
        time.sleep(1.3)
    finally:
        controller.stop()
        lg.removeHandler(handler)
        lg.setLevel(old_level)
    return [r.getMessage() for r in handler.records if r.levelno == logging.INFO]


class TestEvictionLoopMemoryLogging:
    def test_logs_memory_usage_when_enabled(self, l1_manager):
        messages = _run_controller_and_capture(
            l1_manager,
            EvictionConfig(
                eviction_policy="noop",
                extra_logging_enabled=True,
                extra_logging_interval=0.001,
            ),
        )
        used_bytes, total_bytes = l1_manager.get_memory_usage()
        pct = 0.0 if total_bytes == 0 else used_bytes / total_bytes * 100.0
        expected = (
            f"L1 memory usage: {used_bytes / (1 << 30):.2f}"
            f"/{total_bytes / (1 << 30):.2f} GiB ({pct:.1f}%)"
        )
        assert any(expected in m for m in messages)

    def test_no_memory_usage_log_by_default(self, l1_manager):
        messages = _run_controller_and_capture(
            l1_manager, EvictionConfig(eviction_policy="noop")
        )
        assert not any("L1 memory usage" in m for m in messages)


def test_bulk_eviction_rechecks_readers_between_batches(l1_manager, monkeypatch):
    """A foreground read can start before the next batch and protect its key."""
    controller = L1EvictionController(
        l1_manager, EvictionConfig(eviction_policy="noop")
    )
    keys = [ObjectKey(i.to_bytes(8, "big"), "test", 0) for i in range(513)]
    last = keys[-1]
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    l1_manager.reserve_write([last], [False], layout, tag="write")
    l1_manager.finish_write([last], tag="write")
    delete = l1_manager.delete
    seen = []

    def discard(batch):
        result = delete(batch)
        if not seen:
            assert l1_manager.reserve_read([last])[last][0] == L1Error.SUCCESS
        seen.extend(batch)
        return result

    monkeypatch.setattr(l1_manager, "delete", discard)
    controller.execute_eviction_action(
        EvictionAction(destination=EvictionDestination.DISCARD, keys=keys)
    )
    assert seen == keys
    assert delete([last])[last] == L1Error.KEY_IS_LOCKED
    l1_manager.finish_read([last])
    assert delete([last])[last] == L1Error.SUCCESS

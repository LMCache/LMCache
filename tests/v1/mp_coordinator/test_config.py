# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MPCoordinatorConfig validation."""

# Third Party
import pytest

# First Party
from lmcache.v1.mp_coordinator.config import (
    HttpCacheEventSourceConfig,
    KafkaCacheEventSourceConfig,
    MPCoordinatorConfig,
)


def test_defaults_are_valid() -> None:
    config = MPCoordinatorConfig()
    assert config.host == "127.0.0.1"
    assert config.instance_timeout > 0
    assert config.metrics_enabled is True
    assert config.otlp_endpoint is None


def test_non_positive_intervals_rejected():
    with pytest.raises(ValueError):
        MPCoordinatorConfig(instance_timeout=0.0)
    with pytest.raises(ValueError):
        MPCoordinatorConfig(health_check_interval=-1.0)
    with pytest.raises(ValueError, match="eviction_check_interval.*non-negative"):
        MPCoordinatorConfig(eviction_check_interval=-1.0)
    with pytest.raises(ValueError, match="checkpoint_interval.*non-negative"):
        MPCoordinatorConfig(checkpoint_interval=-1.0)


def test_unknown_http_log_level_rejected() -> None:
    with pytest.raises(ValueError, match="http_log_level"):
        MPCoordinatorConfig(http_log_level="loud")


def test_no_env_loading() -> None:
    """Config is CLI-only: the env loader is gone, not merely unused."""
    assert not hasattr(MPCoordinatorConfig, "from_env")


def test_explicit_values_kept() -> None:
    config = MPCoordinatorConfig(
        host="127.0.0.1",
        port=7777,
        instance_timeout=42.0,
        metrics_enabled=False,
        otlp_endpoint="http://collector:4317",
    )
    assert config.host == "127.0.0.1"
    assert config.port == 7777
    assert config.instance_timeout == 42.0
    assert config.metrics_enabled is False
    assert config.otlp_endpoint == "http://collector:4317"
    # Unspecified fields keep their defaults.
    assert config.health_check_interval == MPCoordinatorConfig.health_check_interval


def test_event_source_defaults_to_http() -> None:
    config = MPCoordinatorConfig()
    assert isinstance(config.event_source_config, HttpCacheEventSourceConfig)


def test_kafka_source_config_requires_servers_topic_and_group() -> None:
    with pytest.raises(ValueError, match="bootstrap servers"):
        KafkaCacheEventSourceConfig()
    with pytest.raises(ValueError, match="topic"):
        KafkaCacheEventSourceConfig(bootstrap_servers="broker:9092", topic=" ")
    with pytest.raises(ValueError, match="consumer group"):
        KafkaCacheEventSourceConfig(bootstrap_servers="broker:9092", group_id="")


def test_kafka_source_config_defaults() -> None:
    config = KafkaCacheEventSourceConfig(bootstrap_servers="broker:9092")
    assert config.topic == "lmcache-cache-events"
    assert config.group_id == "lmcache-coordinator"


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
class TestNonFiniteTiming:
    def test_instance_timeout(self, value: float) -> None:
        with pytest.raises(ValueError, match="instance_timeout must be finite"):
            MPCoordinatorConfig(instance_timeout=value)

    def test_health_check_interval(self, value: float) -> None:
        with pytest.raises(ValueError, match="health_check_interval must be finite"):
            MPCoordinatorConfig(health_check_interval=value)

    def test_eviction_check_interval(self, value: float) -> None:
        with pytest.raises(ValueError, match="eviction_check_interval must be finite"):
            MPCoordinatorConfig(eviction_check_interval=value)

    def test_checkpoint_interval(self, value: float) -> None:
        with pytest.raises(ValueError, match="checkpoint_interval must be finite"):
            MPCoordinatorConfig(checkpoint_interval=value)


def test_zero_sweep_and_checkpoint_intervals_are_allowed() -> None:
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        checkpoint_interval=0.0,
    )
    assert config.health_check_interval == 0.0
    assert config.eviction_check_interval == 0.0
    assert config.checkpoint_interval == 0.0

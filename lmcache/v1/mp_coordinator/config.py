# SPDX-License-Identifier: Apache-2.0
"""Configuration for the mp coordinator process.

A small, explicit, frozen dataclass. Values come from ``lmcache coordinator``
CLI flags (see :mod:`lmcache.cli.commands.coordinator`); unset flags leave the
defaults below.
"""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field
import ipaddress

# First Party
from lmcache.v1.common.logging import HTTP_LOG_LEVELS
from lmcache.v1.multiprocess.config import DEFAULT_KAFKA_CACHE_EVENT_TOPIC

URL_HOST_DELIMITERS = frozenset("/\\:?#@[]")


def validate_peer_host(value: str, *, field_name: str = "host") -> str:
    """Validate a bare IP address or resolver host name without URL syntax.

    Args:
        value: A bare IPv4 address, IPv6 address, or resolver host name.
        field_name: Name included in ``ValueError`` messages.

    Returns:
        The unchanged address after validation.

    Raises:
        ValueError: If ``value`` is empty/whitespace or contains URL delimiters
            or control characters.
    """
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be non-empty")
    try:
        ipaddress.ip_address(value)
    except ValueError:
        if any(
            char in URL_HOST_DELIMITERS
            or char.isspace()
            or ord(char) < 0x20
            or ord(char) == 0x7F
            for char in value
        ):
            raise ValueError(
                f"{field_name} must be a bare IP address or host name without URL "
                "delimiters"
            ) from None
    return value


def normalize_peer_host(value: str) -> str:
    """Normalize an IP address or hostname for allowlist comparison.

    Args:
        value: Bare IP address or hostname.

    Returns:
        Compressed lowercase IP representation for IPs, or stripped lowercase
        hostname otherwise.
    """
    stripped = value.strip()
    try:
        return ipaddress.ip_address(stripped).compressed.lower()
    except ValueError:
        return stripped.lower()


@dataclass(frozen=True)
class HttpCacheEventSourceConfig:
    """Consume cache events pushed to ``POST /events`` (the default)."""


@dataclass(frozen=True)
class KafkaCacheEventSourceConfig:
    """Consume cache events from a Kafka topic instead of ``POST /events``.

    Attributes:
        bootstrap_servers: Comma-separated Kafka bootstrap servers.
        topic: Topic to consume; must match the MP servers'
            ``--coordinator-kafka-topic``.
        group_id: Consumer group the coordinator joins. Where a restart
            resumes is the checkpoint's business, not the group's (see
            :class:`~.ingest.stream_position.StreamPosition`); the group
            only decides how partitions are shared between members.
    """

    bootstrap_servers: str = ""
    topic: str = DEFAULT_KAFKA_CACHE_EVENT_TOPIC
    group_id: str = "lmcache-coordinator"

    def __post_init__(self) -> None:
        """Validate the bootstrap servers, topic, and consumer group.

        Raises:
            ValueError: If any of them is empty.
        """
        if not self.bootstrap_servers.strip():
            raise ValueError("Kafka bootstrap servers must be non-empty")
        if not self.topic.strip():
            raise ValueError("Kafka cache-event topic must be non-empty")
        if not self.group_id.strip():
            raise ValueError("Kafka consumer group must be non-empty")


@dataclass(frozen=True)
class MPCoordinatorConfig:
    """HTTP bind address and timing parameters for the coordinator.

    Attributes:
        host: Host the coordinator's HTTP server binds to.
        port: Port the coordinator's HTTP server binds to.
        instance_timeout: Seconds without a heartbeat after which an instance is
            considered dead and evicted. Set this comfortably above the mp
            servers' own heartbeat cadence (which they choose).
        health_check_interval: Seconds between health-check sweeps. A value of
            ``0`` disables the health-check loop.
        eviction_check_interval: Seconds between eviction sweeps. A value of
            ``0`` disables the eviction loop.
        eviction_ratio: Fraction of tracked keys (by count) to evict per
            cycle (0.0 to 1.0).
        trigger_watermark: Eviction fires when usage reaches this fraction
            of the quota (0.0 to 1.0).
        chunk_size: Fixed tokens per KV chunk for CacheBlend matching and
            pin-request token hashing. It must match every MP server connected
            to this coordinator.
        hash_algorithm: Token hash algorithm for pin key resolution. Must equal
            the MP servers' ``--hash-algorithm`` (default ``blake3``, which is
            self-contained; other algorithms require vLLM importable in the
            coordinator process).
        enable_blend_lookup: When ``True``, index stored chunk content so
            ``POST /directory/blend-lookup`` can serve fleet CacheBlend
            reuse. Off by default; a fleet without CacheBlend then hashes
            no content.
        blend_probe_stride: Positions between match probes; ``1`` gives full
            recall. Ignored unless ``enable_blend_lookup`` is set.
        checkpoint_path: File the coordinator's derived state is
            checkpointed to. Empty disables checkpointing, and the
            coordinator starts cold after every restart.
        checkpoint_interval: Seconds between checkpoint writes; ``0``
            writes only on a clean stop. Ignored without a path.
        metadata_path: File the operator-set state (L2 pins and
            per-``cache_salt`` quotas) is stored in. Empty disables it,
            and that state is lost on restart.
        timeout_keep_alive: Seconds the HTTP server keeps idle connections
            open before closing them. Must be greater than the heartbeat
            interval of MP servers to avoid race-condition disconnects.
        public_endpoints: Exact HTTP paths the coordinator serves without
            credentials when API-key authentication is on. ``None`` keeps the
            default, which is ``/healthz`` alone: the liveness probe must not
            require configuration, while ``/metrics`` describes fleet placement
            and reported bytes. An explicit tuple replaces that default -- the
            usual value is ``("/healthz", "/metrics")`` for a deployment that
            scrapes without a credential -- and an empty tuple requires a key
            on every path including the probe.
        extra_config: Settings the core config does not name, keyed by
            whatever reads them. Discovery means a new view or controller
            is one file; without this, giving it a setting would still
            mean editing this class, the CLI, and the docs. The
            coordinator itself reads two keys.
            ``controller_packages`` is a list of importable paths to load
            controllers from, which is how an out-of-tree controller gets
            in without anything here importing it;
            ``disabled_controllers`` is a list of class names to leave
            unbuilt, which is how one of them takes a built-in
            controller's place rather than running beside it. Views have
            no equivalent of either -- they are in-tree only.
        metrics_enabled: Whether to initialize OpenTelemetry metrics.
        otlp_endpoint: OTLP gRPC endpoint for metrics push mode. When unset,
            metrics use Prometheus pull mode on the coordinator HTTP port.
        event_source_config: The one transport the fleet's cache events
            arrive on. :class:`HttpCacheEventSourceConfig` (the default)
            serves ``POST /events``; :class:`KafkaCacheEventSourceConfig`
            consumes a Kafka topic instead -- one ``CacheEventsRequest`` JSON
            envelope per record, the same body ``POST /events`` accepts --
            and ``POST /events`` then answers 404. Kafka needs the
            ``lmcache[kafka]`` extra.
        http_log_level: Log level of the HTTP server (uvicorn), including
            its access log; one of ``HTTP_LOG_LEVELS``. ``LMCACHE_LOG_LEVEL``
            does not affect it.
        http_access_log: Whether the HTTP server logs one line per request,
            including heartbeats and polled endpoints.
        allowed_peer_hosts: Optional allowlist of bare IP addresses or hostnames
            permitted to register via ``POST /instances`` (checked against both
            ``ip`` and any non-empty ``p2p_advertised_url`` hostname). An empty
            tuple (the default) preserves unrestricted registration.
    """

    host: str = "127.0.0.1"
    port: int = 9300
    instance_timeout: float = 30.0
    health_check_interval: float = 10.0
    eviction_check_interval: float = 5.0
    eviction_ratio: float = 0.2
    trigger_watermark: float = 1.0
    chunk_size: int = 256
    hash_algorithm: str = "blake3"
    enable_blend_lookup: bool = False
    blend_probe_stride: int = 1
    checkpoint_path: str = ""
    checkpoint_interval: float = 60.0
    metadata_path: str = ""
    public_endpoints: tuple[str, ...] | None = None
    allowed_peer_hosts: tuple[str, ...] = ()
    extra_config: Mapping[str, object] = field(default_factory=dict)
    timeout_keep_alive: int = 10
    metrics_enabled: bool = True
    otlp_endpoint: str | None = None
    event_source_config: HttpCacheEventSourceConfig | KafkaCacheEventSourceConfig = (
        field(default_factory=HttpCacheEventSourceConfig)
    )
    http_log_level: str = "info"
    http_access_log: bool = True

    def __post_init__(self) -> None:
        """Validate timing parameters.

        Raises:
            ValueError: If a timing parameter is non-positive/negative, the
                HTTP log level is unknown, or a public endpoint is not an
                absolute path.
        """
        if self.instance_timeout <= 0:
            raise ValueError("instance_timeout must be positive")
        if self.health_check_interval < 0:
            raise ValueError("health_check_interval must be non-negative")
        if self.eviction_check_interval < 0:
            raise ValueError("eviction_check_interval must be non-negative")
        if not 0.0 <= self.eviction_ratio <= 1.0:
            raise ValueError("eviction_ratio must be between 0.0 and 1.0")
        if not 0.0 < self.trigger_watermark <= 1.0:
            raise ValueError(
                "trigger_watermark must be between 0.0 (exclusive) and 1.0"
            )
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not self.hash_algorithm:
            raise ValueError("hash_algorithm must be a non-empty string")
        if self.blend_probe_stride < 1:
            raise ValueError("blend_probe_stride must be positive")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be non-negative")
        if self.timeout_keep_alive <= 0:
            raise ValueError("timeout_keep_alive must be positive")
        if self.http_log_level not in HTTP_LOG_LEVELS:
            raise ValueError(
                f"http_log_level must be one of {', '.join(HTTP_LOG_LEVELS)}"
            )
        for endpoint in self.public_endpoints or ():
            if not endpoint.startswith("/"):
                raise ValueError(
                    f"public endpoint {endpoint!r} must be an absolute path "
                    "starting with '/'"
                )
        for peer_host in self.allowed_peer_hosts:
            validate_peer_host(peer_host, field_name="allowed_peer_hosts entry")

# SPDX-License-Identifier: Apache-2.0
"""``lmcache coordinator`` — launch the LMCache mp coordinator (HTTP).

The coordinator tracks mp server instances via a registry and evicts those
whose heartbeats lapse. Configuration comes from CLI flags only; an unset flag
leaves the corresponding :class:`MPCoordinatorConfig` default.
"""

# Standard
import argparse
import json

# First Party
from lmcache.cli.commands.base import BaseCommand
from lmcache.v1.common.logging import HTTP_LOG_LEVELS, init_logger
from lmcache.v1.common.security.api_key import add_api_key_args

logger = init_logger(__name__)


class CoordinatorCommand(BaseCommand):
    """CLI command that launches the LMCache mp coordinator (HTTP)."""

    def name(self) -> str:
        """Return the subcommand name.

        Returns:
            The string ``"coordinator"``.
        """
        return "coordinator"

    def help(self) -> str:
        """Return short help text.

        Returns:
            Help string shown by ``lmcache -h``.
        """
        return "Launch the LMCache mp coordinator (HTTP)."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add coordinator-specific arguments to the parser.

        Each flag defaults to ``None`` so that :meth:`execute` can tell an
        unset flag from an explicit one and leave the corresponding
        :class:`MPCoordinatorConfig` default in place.

        Args:
            parser: The ``ArgumentParser`` for this subcommand.
        """
        parser.add_argument(
            "--host",
            type=str,
            default=None,
            help="Host the coordinator's HTTP server binds to (default: 127.0.0.1).",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=None,
            help="Port the coordinator's HTTP server binds to (default: 9300).",
        )
        parser.add_argument(
            "--instance-timeout",
            type=float,
            default=None,
            help=(
                "Seconds without a heartbeat after which an instance is evicted "
                "(default: 30)."
            ),
        )
        parser.add_argument(
            "--health-check-interval",
            type=float,
            default=None,
            help=(
                "Seconds between health-check sweeps; 0 disables the loop "
                "(default: 10)."
            ),
        )
        parser.add_argument(
            "--eviction-check-interval",
            type=float,
            default=None,
            help=(
                "Seconds between L2 eviction sweeps; 0 disables the loop (default: 5)."
            ),
        )
        parser.add_argument(
            "--eviction-ratio",
            type=float,
            default=None,
            help=(
                "Fraction of tracked keys (by count) to evict per cycle, "
                "0.0 to 1.0 (default: 0.2)."
            ),
        )
        parser.add_argument(
            "--trigger-watermark",
            type=float,
            default=None,
            help=(
                "Eviction fires when usage reaches this fraction of the "
                "quota, 0.0 (exclusive) to 1.0 (default: 1.0)."
            ),
        )
        parser.add_argument(
            "--chunk-size",
            type=int,
            default=None,
            help=(
                "Tokens per KV chunk: the CacheBlend match unit and the unit used "
                "to resolve pin token_ids to keys. Must equal the MP servers' "
                "--chunk-size (default: 256)."
            ),
        )
        parser.add_argument(
            "--hash-algorithm",
            type=str,
            default=None,
            help=(
                "Token hash algorithm for pin key resolution; must equal the MP "
                "servers' --hash-algorithm. 'blake3' (default) is self-contained; "
                "other algorithms require vLLM importable in the coordinator."
            ),
        )
        parser.add_argument(
            "--enable-blend-lookup",
            action="store_true",
            default=None,
            help=(
                "Index stored chunk content so POST /directory/blend-lookup "
                "can serve fleet CacheBlend reuse. Off by default: hashing "
                "content costs CPU on every store and is useless without "
                "CacheBlend."
            ),
        )
        parser.add_argument(
            "--blend-probe-stride",
            type=int,
            default=None,
            help=(
                "Positions between CacheBlend match probes; 1 probes every "
                "offset for full recall (default: 1)."
            ),
        )
        parser.add_argument(
            "--checkpoint-path",
            type=str,
            default=None,
            help=(
                "File to checkpoint the coordinator's derived state to, so a "
                "restart resumes instead of starting cold. Unset disables it."
            ),
        )
        parser.add_argument(
            "--checkpoint-interval",
            type=float,
            default=None,
            help=(
                "Seconds between checkpoint writes; 0 writes only on a clean "
                "stop (default: 60). Ignored without --checkpoint-path."
            ),
        )
        parser.add_argument(
            "--extra-config",
            type=str,
            default=None,
            help=(
                "JSON object of settings the core flags do not name, read by "
                "whichever view or controller looks for them. The coordinator "
                'reads "controller_packages": a list of importable paths to '
                "load out-of-tree controllers from."
            ),
        )
        parser.add_argument(
            "--metadata-path",
            type=str,
            default=None,
            help=(
                "File to store operator-set state (L2 pins and per-cache_salt "
                "quotas) in. Unset means that state is lost on restart."
            ),
        )
        parser.add_argument(
            "--timeout-keep-alive",
            type=int,
            default=None,
            help=(
                "Seconds the HTTP server keeps idle connections open "
                "before closing them (default: 10)."
            ),
        )
        parser.add_argument(
            "--http-log-level",
            choices=HTTP_LOG_LEVELS,
            default=None,
            help=(
                "Log level of the HTTP server (uvicorn), including its access "
                "log. LMCACHE_LOG_LEVEL does not affect it (default: info)."
            ),
        )
        parser.add_argument(
            "--http-access-log",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Log one line per HTTP request, including heartbeats and "
                "polled endpoints such as /metrics and /directory/keys "
                "(default: on)."
            ),
        )
        parser.add_argument(
            "--disable-metrics",
            action="store_true",
            default=None,
            help="Disable OpenTelemetry metrics (enabled by default).",
        )
        parser.add_argument(
            "--otlp-endpoint",
            type=str,
            default=None,
            help=(
                "OTLP gRPC endpoint for metrics push mode. When unset, "
                "Prometheus scrapes /metrics on the coordinator HTTP port."
            ),
        )
        parser.add_argument(
            "--event-transport",
            choices=("http", "kafka"),
            default=None,
            help=(
                "Transport the fleet's cache events arrive on, exactly one: "
                "http (default) serves POST /events; kafka consumes "
                "--kafka-topic instead and POST /events answers 404 (needs "
                "the lmcache[kafka] extra)."
            ),
        )
        parser.add_argument(
            "--kafka-bootstrap-servers",
            type=str,
            default=None,
            help=(
                "Comma-separated Kafka bootstrap servers. Required with "
                "--event-transport kafka."
            ),
        )
        parser.add_argument(
            "--kafka-topic",
            type=str,
            default=None,
            help=(
                "Kafka topic to consume cache events from; must match the MP "
                "servers' --coordinator-kafka-topic (default: "
                "lmcache-cache-events). Ignored unless --event-transport kafka."
            ),
        )
        parser.add_argument(
            "--kafka-group-id",
            type=str,
            default=None,
            help=(
                "Consumer group whose committed offsets a restart resumes "
                "from (default: lmcache-coordinator). Ignored unless "
                "--event-transport kafka."
            ),
        )
        # Shared authentication option (--api-key-file / LMCACHE_API_KEY*). An
        # unset flag leaves the coordinator open; supplying a key closes every
        # route except /healthz.
        add_api_key_args(parser)
        parser.add_argument(
            "--public-endpoint",
            dest="public_endpoint",
            action="append",
            default=None,
            metavar="PATH",
            help=(
                "Serve PATH without credentials when API-key authentication is "
                "on. Repeat for several paths. Replaces the default list, which "
                "is /healthz alone, instead of extending it; /metrics and every "
                "other path require the key. Repeat this flag for each path you "
                "want public. Matching is exact."
            ),
        )
        parser.add_argument(
            "--no-public-endpoints",
            dest="no_public_endpoints",
            action="store_true",
            default=False,
            help=(
                "Require a valid API key for every HTTP path, including "
                "/healthz. Cannot be combined with --public-endpoint."
            ),
        )
        parser.add_argument(
            "--allowed-peer-host",
            dest="allowed_peer_host",
            action="append",
            default=None,
            metavar="HOST",
            help=(
                "Optional peer-host allowlist for POST /instances. Repeat for "
                "several hosts. When configured, both ip and the hostname of "
                "any non-empty p2p_advertised_url must be listed."
            ),
        )

    def execute(self, args: argparse.Namespace) -> None:
        """Build the coordinator config and serve the app with uvicorn.

        Builds the config from the supplied flags; every flag left unset keeps
        its :class:`MPCoordinatorConfig` default.

        Args:
            args: Parsed CLI arguments.

        Raises:
            SystemExit: When coordinator dependencies are not installed.
            ValueError: When ``--event-transport kafka`` is selected without
                ``--kafka-bootstrap-servers``.
        """
        # Standard
        import sys

        try:
            # Third Party
            import uvicorn

            # First Party
            from lmcache.v1.mp_coordinator.app import create_app
            from lmcache.v1.mp_coordinator.config import (
                KafkaCacheEventSourceConfig,
                MPCoordinatorConfig,
            )
            from lmcache.v1.mp_coordinator.http_auth import (
                CoordinatorAuthenticationConfig,
            )
            from lmcache.v1.mp_coordinator.observability import (
                init_coordinator_metrics,
            )
        except ImportError:
            print(
                "The 'lmcache coordinator' command requires the full lmcache "
                "installation.\nInstall with: pip install lmcache",
                file=sys.stderr,
            )
            sys.exit(1)

        fields = {
            field: value
            for field, value in (
                ("host", args.host),
                ("port", args.port),
                ("instance_timeout", args.instance_timeout),
                ("health_check_interval", args.health_check_interval),
                ("eviction_check_interval", args.eviction_check_interval),
                ("eviction_ratio", args.eviction_ratio),
                ("trigger_watermark", args.trigger_watermark),
                ("chunk_size", args.chunk_size),
                ("hash_algorithm", args.hash_algorithm),
                ("enable_blend_lookup", args.enable_blend_lookup),
                ("blend_probe_stride", args.blend_probe_stride),
                ("checkpoint_path", args.checkpoint_path),
                ("checkpoint_interval", args.checkpoint_interval),
                ("metadata_path", args.metadata_path),
                ("timeout_keep_alive", args.timeout_keep_alive),
                ("http_log_level", args.http_log_level),
                ("http_access_log", args.http_access_log),
                ("otlp_endpoint", args.otlp_endpoint),
            )
            if value is not None
        }
        if args.event_transport == "kafka":
            kafka_fields = {
                field: value
                for field, value in (
                    ("bootstrap_servers", args.kafka_bootstrap_servers),
                    ("topic", args.kafka_topic),
                    ("group_id", args.kafka_group_id),
                )
                if value is not None
            }
            fields["event_source_config"] = KafkaCacheEventSourceConfig(**kafka_fields)
        if args.disable_metrics is not None:
            fields["metrics_enabled"] = not args.disable_metrics
        public_endpoints = _resolve_public_endpoints(args)
        if public_endpoints is not None:
            fields["public_endpoints"] = public_endpoints
        allowed_peer_hosts = tuple(getattr(args, "allowed_peer_host", None) or ())
        if allowed_peer_hosts:
            fields["allowed_peer_hosts"] = allowed_peer_hosts
        extra_config = _parse_extra_config(args.extra_config)
        if extra_config is not None:
            fields["extra_config"] = extra_config
        config = MPCoordinatorConfig(**fields)

        init_coordinator_metrics(config)
        # ``api_key_file`` is registered by add_api_key_args; getattr keeps
        # hand-built Namespaces (e.g. unit tests) working when they omit it.
        key_files = getattr(args, "api_key_file", None) or []
        http_authentication = CoordinatorAuthenticationConfig.from_sources(key_files)
        app = create_app(config, http_authentication=http_authentication)
        uvicorn.run(
            app,
            host=config.host,
            port=config.port,
            log_level=config.http_log_level,
            access_log=config.http_access_log,
            timeout_keep_alive=config.timeout_keep_alive,
        )


def _resolve_public_endpoints(args: argparse.Namespace) -> tuple[str, ...] | None:
    """Resolve the credential-free coordinator paths.

    Args:
        args: Parsed coordinator arguments.

    Returns:
        ``None`` when neither flag is set, so the config default (``/healthz``
        and ``/metrics``) applies; an empty tuple for
        ``--no-public-endpoints``; otherwise the given paths in order.

    Raises:
        ValueError: If both flags are used, or a path is not absolute.
    """
    paths = getattr(args, "public_endpoint", None) or []
    if getattr(args, "no_public_endpoints", False):
        if paths:
            raise ValueError(
                "--no-public-endpoints cannot be combined with --public-endpoint"
            )
        return ()
    if not paths:
        return None
    return tuple(paths)


def _parse_extra_config(raw: str | None) -> dict[str, object] | None:
    """Parse ``--extra-config``.

    Args:
        raw: The JSON object as given, or ``None`` when the flag is unset.

    Returns:
        The parsed settings, or ``None`` so an unset flag leaves the
        config default alone.

    Raises:
        ValueError: If it is not JSON, or is not an object -- a list or a
            bare string would fail far from here, on the first lookup.
    """
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"--extra-config is not valid JSON: {e}") from None
    if not isinstance(parsed, dict):
        raise ValueError(
            f"--extra-config must be a JSON object, got {type(parsed).__name__}"
        )
    return parsed

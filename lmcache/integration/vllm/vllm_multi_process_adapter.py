# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Standard
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn, Protocol
import enum
import os
import threading
import time
import uuid

# Third Party
from prometheus_client import Counter, Gauge
import torch

# First Party
from lmcache import torch_dev
from lmcache.integration.request_telemetry.factory import RequestTelemetryFactory
from lmcache.integration.vllm.experimental import dispatch
from lmcache.integration.vllm.mp_lookup_state import LookupState
from lmcache.integration.vllm.mp_server_launcher import (
    maybe_start_mp_server_from_url,
    wait_for_mp_server_from_url,
)
from lmcache.integration.vllm.utils import vllm_layout_hints
from lmcache.v1.client.heartbeat import HeartbeatThread, send_ping
from lmcache.v1.client.kv_event_subscriber import (
    KVEventStreamClosed,
    MPKVEventSubscriber,
)
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.client.worker_transfer import (
    EngineDrivenTransferContext,
    TransferContext,
    create_transfer_context,
)
from lmcache.v1.common.custom_types import (
    KV_EVENT_KIND_REMOVED,
    KV_EVENT_KIND_STORED,
    BlockAllocationRecord,
    EngineType,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventRecord,
    RequestSnapshot,
    RequestSnapshotEntry,
)
from lmcache.v1.common.group_view import (
    EngineGroupInfo,
    expand_engine_block_ids,
    is_kv_writer,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import num_packed_tokens
from lmcache.v1.common.utils import (
    CacheEvent,
    CacheRemoveEvent,
    CacheStoreEvent,
    LayoutHints,
    _lmcache_nvtx_annotate,
)
from lmcache.v1.platform.fd_channel import fd_channel_path_for_url
from lmcache.v1.platform.ipc_policy import set_ipc_policy
from lmcache.v1.transport.errors import (
    REQUEST_FAILURES,
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient
from lmcache.v1.transport.rpc_context import rpc_context

if TYPE_CHECKING:
    # First Party
    from lmcache.integration.vllm.experimental import Dispatcher

logger = init_logger(__name__)

# Export through vLLM's multiprocess Prometheus registry, independently of drains.
_KV_EVENTS_BUFFERED = Gauge(
    "vllm:lmcache_mp_kv_events_buffered",
    "MP KV events waiting for vLLM to drain them.",
    ["model_name", "worker_id"],
    multiprocess_mode="livesum",
)
_KV_EVENTS_GENERATED = Counter(
    "vllm:lmcache_mp_kv_events_generated_total",
    "KV events streamed from MP servers into the scheduler buffer.",
    ["model_name", "worker_id"],
)
_KV_EVENTS_DRAINED = Counter(
    "vllm:lmcache_mp_kv_events_drained_total",
    "KV events drained from the scheduler buffer by vLLM.",
    ["model_name", "worker_id"],
)
_KV_EVENT_BATCHES = Counter(
    "vllm:lmcache_mp_kv_event_batches_total",
    "Batches received from the MP server's cache-event stream.",
    ["model_name", "worker_id"],
)
_KV_EVENT_RESYNCS = Counter(
    "vllm:lmcache_mp_kv_event_resyncs_total",
    "Times the scheduler withdrew announced LMCache placements because the "
    "server's cache-event log could not be followed exactly.",
    ["model_name", "worker_id", "reason"],
)


class ExtraConfigDefault(enum.Enum):
    """Centralized default values for extra_config keys.

    Each member's *name* is the key used in the extra_config dict, and
    its ``default`` attribute is the default value. Defaults live in an
    attribute rather than the enum value because equal enum values
    silently alias members (two ``False`` defaults would collapse into
    one member); each member's ``_value_`` is a unique ordinal instead.
    """

    #: The default value for this key (annotation only -- enum members
    #: are created from the assigned literals below, not from this).
    default: Any

    def __new__(cls, default: Any) -> "ExtraConfigDefault":
        obj = object.__new__(cls)
        obj._value_ = len(cls.__members__)
        obj.default = default
        return obj

    # Timeout (seconds) for blocking server requests: initial
    # chunk-size query, KV cache registration/unregistration,
    # and other synchronous operations.
    mq_timeout = 300.0
    # Interval (seconds) between periodic heartbeat pings
    # to the server.
    heartbeat_interval = 10.0
    # Poll status replies without blocking the scheduler by default.
    nonblocking_lookup_status = True
    # Routing mode for ``create_transfer_context``: ``auto`` resolves to
    # the device spec's declared default (derived from
    # ``is_lmcache_driven_available()``: CUDA and NPU -> lmcache_driven;
    # opt-in-only stacks and others -> engine_driven);
    # ``lmcache_driven`` forces the IPC / SHM zero-copy path where the
    # LMCache server pulls data via device handles;
    # ``engine_driven`` forces the worker-side gather/scatter copy path.
    # Mirrors the ``LMCACHE_MP_TRANSFER_MODE`` env var; this extra_config
    # key wins when both are set.
    mp_transfer_mode = "auto"
    # Whether IPC mechanisms must work across isolated containers (no
    # shared host IPC namespace or /dev/shm); see
    # lmcache.v1.platform.ipc_policy. Must match the LMCache server's
    # ``--isolated-ipc`` setting.
    isolated_ipc = False
    # Whether the engine allocates its KV cache through the CUDA VMM API
    # (vLLM's ``--enable-cumem-allocator``), so KV registration must use
    # VMM IPC instead of legacy CUDA IPC handles; see
    # lmcache.v1.platform.ipc_policy.
    use_vmm_api = False
    rebuild_sliding_window = False


# Backward-compatible aliases for callers that still pass these as
# positional/keyword args.
DEFAULT_MQ_TIMEOUT: float = ExtraConfigDefault.mq_timeout.default
DEFAULT_HEARTBEAT_INTERVAL: float = ExtraConfigDefault.heartbeat_interval.default

_EXTRA_CONFIG_KEY_PREFIX = "lmcache.mp."

# Floor (seconds) of the MP server's worker reap timeout. It only covers the
# default 10 s heartbeat interval (3 x 10 s); the adapter warns at startup
# when 3 x heartbeat_interval exceeds it (server timeout must be raised too).
_SERVER_REAP_TIMEOUT_FLOOR_SECONDS: float = 30.0

# Bounded monotonic lease (and RPC deadline) attached to each STORE/RETRIEVE.
# Guarantees the server rejects any late RPC arriving after lease expiry so
# degraded-mode callers can safely fence GPU block reuse without blocking.
_DEFAULT_TRANSFER_LEASE_S: float = 15.0


@dataclass
class _PendingDegradedStore:
    future: Any
    lease_until_ns: int
    event: "_IpcEvent | None" = None
    locally_cancelled: bool = False


@dataclass
class _PendingDegradedRetrieve:
    future: Any
    block_ids: list[int]
    lease_until_ns: int
    event: "_IpcEvent | None" = None
    locally_cancelled: bool = False


@dataclass
class _PendingDegradedPin:
    future: Any
    lease_until_ns: int
    locally_cancelled: bool = False


def _future_completed_on_server(future: Any) -> bool:
    """Return True if ``future`` definitively completed or was rejected by
    the server (as opposed to still pending or only cancelled locally).
    """
    cancelled_fn = getattr(future, "cancelled", None)
    if callable(cancelled_fn) and cancelled_fn() is True:
        return False
    try:
        if not future.query():
            return False
        future.result(timeout=0)
        return True
    except MPRequestError:
        return True
    except MPServerUnavailableError:
        return False
    except TimeoutError:
        return False


def _coerce_extra_config_value(default: Any, raw: Any) -> Any:
    """Coerce a user-provided extra_config value to its default's type.

    Args:
        default: The :class:`ExtraConfigDefault` member value, defining the
            target type.
        raw: The user-provided value (typed when the connector config came
            from JSON, a string when it came from a CLI passthrough).

    Returns:
        ``raw`` coerced to ``type(default)``. Booleans accept the usual
        string spellings (``1/true/yes/on``, case-insensitive) because
        ``bool("false")`` is ``True``.
    """
    if isinstance(default, bool):
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    return type(default)(raw)


def resolve_extra_config_value(
    extra_config: dict[str, Any] | None,
    item: ExtraConfigDefault,
) -> Any:
    """Resolve one extra_config key without logging it.

    Args:
        extra_config: User-supplied config dict (may be *None*), keyed with
            the ``lmcache.mp.`` prefix.
        item: The key to resolve.

    Returns:
        The value under ``lmcache.mp.<item.name>`` coerced to the type of
        ``item.default``, or ``item.default`` when the key is absent or
        *None*.
    """
    raw = (
        None
        if extra_config is None
        else extra_config.get(_EXTRA_CONFIG_KEY_PREFIX + item.name)
    )
    if raw is None:
        return item.default
    return _coerce_extra_config_value(item.default, raw)


def _resolve_extra_config(
    extra_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve extra_config against :class:`ExtraConfigDefault`.

    Keys in *extra_config* are expected to carry the
    ``lmcache.mp.`` prefix (e.g. ``lmcache.mp.mq_timeout``).
    The prefix is stripped before matching against
    :class:`ExtraConfigDefault` members.

    All ``lmcache.mp.*`` entries are logged.  Entries whose
    value differs from the default are additionally marked as
    *overridden*.

    Args:
        extra_config: User-supplied config dict (may be *None*).

    Returns:
        A dict keyed by :pyattr:`ExtraConfigDefault` member names.
    """
    resolved: dict[str, Any] = {}
    for item in ExtraConfigDefault:
        default = item.default
        value = resolve_extra_config_value(extra_config, item)
        if value != default:
            logger.info(
                "%s%s = %s (overridden, default: %s)",
                _EXTRA_CONFIG_KEY_PREFIX,
                item.name,
                value,
                default,
            )
        else:
            logger.info(
                "%s%s = %s",
                _EXTRA_CONFIG_KEY_PREFIX,
                item.name,
                value,
            )
        resolved[item.name] = value
    return resolved


class _IpcEvent(Protocol):
    def wait(self, stream: Any = None) -> None: ...


def get_lmcache_chunk_size(
    req_client: RequestClient,
    timeout: float = DEFAULT_MQ_TIMEOUT,
    required_chunk_alignment: int | None = None,
    client_minimum_chunk_size: int | None = None,
) -> int:
    """Resolve the client effective chunk size from server and model minima.

    Args:
        req_client: The LMCache multiprocess request client.
        timeout: Timeout in seconds for the blocking request.
        required_chunk_alignment: Optional model-derived chunk alignment.
        client_minimum_chunk_size: Optional client-configured minimum.

    Returns:
        The larger minimum rounded up to ``required_chunk_alignment``.

    Raises:
        ValueError: If a minimum or alignment is not positive.
    """
    server_minimum = req_client.get_chunk_size().result(timeout=timeout)
    if server_minimum <= 0:
        raise ValueError(
            f"LMCache server minimum chunk size must be positive, got {server_minimum}"
        )
    if client_minimum_chunk_size is not None and client_minimum_chunk_size <= 0:
        raise ValueError(
            "LMCache client minimum chunk size must be positive, got "
            f"{client_minimum_chunk_size}"
        )
    alignment = 1 if required_chunk_alignment is None else required_chunk_alignment
    if alignment <= 0:
        raise ValueError(f"required_chunk_alignment must be positive, got {alignment}")
    base = (
        server_minimum
        if client_minimum_chunk_size is None
        else max(server_minimum, client_minimum_chunk_size)
    )
    return ((base + alignment - 1) // alignment) * alignment


def _verify_recovered_chunk_size(
    req_client: RequestClient,
    expected_chunk_size: int,
    timeout: float,
    required_chunk_alignment: int | None,
    client_minimum_chunk_size: int | None,
    server_url: str,
) -> bool:
    """Re-resolve after recovery and verify the adapter's cached size."""
    try:
        recovered_chunk_size = get_lmcache_chunk_size(
            req_client,
            timeout=timeout,
            required_chunk_alignment=required_chunk_alignment,
            client_minimum_chunk_size=client_minimum_chunk_size,
        )
    except Exception:
        logger.exception(
            "Failed to restore chunk-size agreement with %s; "
            "will retry on next heartbeat",
            server_url,
        )
        return False
    if recovered_chunk_size != expected_chunk_size:
        logger.error(
            "LMCache server %s recovered with chunk size %d, but this adapter "
            "is using %d; keeping it unhealthy",
            server_url,
            recovered_chunk_size,
            expected_chunk_size,
        )
        return False
    return True


def get_experimental(
    req_client: RequestClient,
    timeout: float = DEFAULT_MQ_TIMEOUT,
) -> set[str]:
    """Query the experimental capabilities a server advertises.

    Args:
        req_client: The LMCache multiprocess request client.
        timeout: Seconds to wait for the server's response.

    Returns:
        Experimental features built into the server (now `transfer_query`).
    """
    future = req_client.get_experimental()
    try:
        return set(future.result(timeout=timeout))
    except TimeoutError:
        logger.warning(
            "LMCache server did not answer GET_EXPERIMENTAL within %ss; "
            "treating it as advertising no experimental capabilities.",
            timeout,
        )
        return set()


def _raise_server_unreachable(server_url: str, timeout: float) -> NoReturn:
    """Raise a verbose ConnectionError when the LMCache MP server is
    unreachable.

    The message intentionally spells out the most common cause (the
    standalone ``lmcache server`` process is not running), the URL that
    was being dialed, and the exact command to start it -- so that users
    landing here via ``vllm serve --kv-offloading-backend lmcache`` are
    not left guessing.
    """
    hint = (
        "Cannot reach the LMCache MP server at "
        f"'{server_url}' within {timeout}s.\n"
        "This usually means the standalone LMCache server is not "
        "running, or it is listening on a different host/port.\n"
        "To start one locally with the default port (5555):\n"
        "    lmcache server --l1-size-gb 20 --eviction-policy LRU\n"
        "To target a different host/port, override via "
        "kv_connector_extra_config (lmcache.mp.host / lmcache.mp.port), "
        "e.g.:\n"
        '    --kv-transfer-config \'{"kv_connector":'
        '"LMCacheMPConnector","kv_role":"kv_both",'
        '"kv_connector_extra_config":{"lmcache.mp.host":'
        '"grpc://localhost","lmcache.mp.port":5555}}\'\n'
        "See https://docs.lmcache.ai/mp/quickstart.html for details."
    )
    logger.warning(hint)
    raise ConnectionError(hint) from None


def _poll_transfer(request_id: str, future: Any) -> tuple[bool, Any]:
    """Return whether a store or retrieve has ended, and its result.

    A failed request ends with a false result, so losing the server costs the
    cache and not the engine. Any other error stays fatal: the server may
    still be working on the blocks, so they can't be handed back.
    """
    try:
        if not future.query():
            return False, None
        return True, future.result(timeout=60)
    except REQUEST_FAILURES as exc:
        logger.warning("Transfer failed for %s: %s", request_id, exc)
        return True, False


@dataclass
class ParallelStrategy:
    vllm_world_size: int
    """Number of workers managed by one vLLM scheduler (TP × PP; excludes DP).

    Mirrors ``vllm.parallel_config.world_size``.
    """

    vllm_worker_id: int
    """This worker's rank within its scheduler group."""

    tp_size: int
    """The tensor parallel size."""

    pp_size: int
    """The pipeline parallel size."""

    n_servers: int
    """Number of LMCache servers backing this deployment"""

    dcp_size: int = 1
    """Decode-context-parallel size: each chunk's KV is split into
    ``dcp_size`` token shards instead of one replicated copy."""

    @property
    def kv_world_size(self) -> int:
        """Number of kv ranks on one LMCache server. A chunk's KV is keyed
        per rank; the server folds the ranks a replicated group shares
        (``EngineGroupInfo.tp_replicas``) into one object."""
        return self.ranks_per_server

    @property
    def kv_worker_id(self) -> int:
        """This worker's kv rank in ``[0, kv_world_size)``."""
        return self.vllm_worker_id % self.ranks_per_server

    @property
    def kv_tp_size(self) -> int:
        """Tensor-parallel size as seen from a single LMCache server."""
        return self.tp_size // self.n_servers

    @property
    def ranks_per_server(self) -> int:
        """Workers assigned to one MP server in a contiguous rank block."""
        return max(1, self.vllm_world_size // self.n_servers)


def _normalize_adapter_init_args(
    vllm_block_size: int,
    parallel_strategy: ParallelStrategy | int,
    legacy_block_size: int | None,
    mq_timeout: float,
) -> tuple[int, ParallelStrategy, float, bool]:
    """Normalize adapter constructor args from old and new vLLM connectors.

    Args:
        vllm_block_size: The vLLM block size for the current connector API, or
            the legacy KV world size when ``parallel_strategy`` is an int.
        parallel_strategy: The current ``ParallelStrategy`` object, or the
            legacy KV worker id from older vLLM MP connectors.
        legacy_block_size: The legacy vLLM block size passed positionally by
            older vLLM MP connectors.
        mq_timeout: Timeout in seconds for blocking server requests.

    Returns:
        A tuple of normalized ``(vllm_block_size, parallel_strategy,
        mq_timeout, supports_autostart)``. ``supports_autostart`` is ``False``
        for legacy positional callers because they do not provide the actual
        vLLM worker rank needed for single-owner auto-start.

    Raises:
        TypeError: If the connector argument shape is not supported.
    """
    if isinstance(parallel_strategy, ParallelStrategy):
        return vllm_block_size, parallel_strategy, mq_timeout, True
    if not isinstance(parallel_strategy, int) or legacy_block_size is None:
        raise TypeError(
            "parallel_strategy must be ParallelStrategy, or legacy "
            "(kv_world_size, kv_worker_id, block_size) arguments"
        )

    kv_world_size = int(vllm_block_size)
    kv_worker_id = int(parallel_strategy)
    strategy = ParallelStrategy(
        vllm_world_size=kv_world_size,
        vllm_worker_id=kv_worker_id,
        tp_size=kv_world_size,
        pp_size=1,
        n_servers=1,
    )
    return int(legacy_block_size), strategy, mq_timeout, False


@dataclass
class LoadStoreOp:
    token_bytes: bytes
    """Token IDs for the load/store operation, packed per
    :mod:`lmcache.v1.common.token_codec`."""

    block_ids: list[list[int]]
    """Block IDs for the load/store operation, indexed by engine KV cache
    group (one inner list per engine group). Worker submit paths expand
    this to LMCache KV group order before sending requests to the server.
    """

    start: int = 0
    """Start token index"""

    end: int = 0
    """End token index"""

    skip_first_n_tokens: int = 0
    """Number of tokens to skip writing at the beginning of the retrieve
    range. Used to avoid overwriting APC-shared GPU blocks during retrieve."""

    pin_id: int | None = None
    """For a store: an id the scheduler gave the blocks it holds for this
    store, reported back by :meth:`LMCacheMPWorkerAdapter.pop_ended_pins`
    once the store ended. None when the scheduler holds nothing for it."""

    @property
    def flat_block_ids(self) -> list[int]:
        """Return all block IDs flattened for group-blind error paths.

        Handles both the normal ``list[list[int]]`` format and the
        IPC-flattened ``list[int]`` format that vLLM v0.19.0 produces when
        ``SchedulerOutput`` serializes single-element nested lists across
        process boundaries (e.g. ``[[20, 21]]`` → ``[20, 21]``).
        Returns an empty list when ``block_ids`` is empty.
        """
        if not self.block_ids:
            return []
        # Defend against IPC serialization flattening [[20, 21, …]] → [20, 21, …]
        if isinstance(self.block_ids[0], int):
            return list(self.block_ids)
        return [
            block_id
            for group_block_ids in self.block_ids
            for block_id in group_block_ids
        ]


StoreResult = bool
RetrieveResult = bool
LookupResult = int


# Connector extra-config key naming the file that holds the LMCache server's
# request API key, as opposed to the key this engine accepts inbound.
_API_KEY_FILE_KEY = "lmcache.mp.api_key_file"


def _connector_request_api_key(extra_config: dict[str, Any] | None) -> str | None:
    """Load the credential this connector sends to the LMCache server.

    The setting exists because the inbound key and the key an engine uses to
    call the server are different trust domains: with one shared key, every
    engine can also authenticate to every other service. An engine that only
    needs to read and write cache entries can therefore be given the server's
    key alone.

    Args:
        extra_config: Connector ``kv_connector_extra_config`` mapping.

    Returns:
        The configured key, or ``None`` when the setting is absent, in which
        case the request clients keep their environment fallback.

    Raises:
        ValueError: If the setting is not a string path, or the file does not
            hold exactly one non-empty key.
    """
    if not extra_config:
        return None
    path = extra_config.get(_API_KEY_FILE_KEY)
    if path is None:
        return None
    if not isinstance(path, str) or not path:
        raise ValueError(f"{_API_KEY_FILE_KEY} must be a non-empty path string")

    # First Party
    from lmcache.v1.common.security.api_key import load_api_keys_from_files

    keys = load_api_keys_from_files([path])
    if len(keys) != 1:
        raise ValueError(
            f"{_API_KEY_FILE_KEY} must name exactly one key file, got {len(keys)}"
        )
    return keys[0]


class LMCacheMPSchedulerAdapter:
    def __init__(
        self,
        server_urls: list[str],
        context: object | None,
        model_name: str,
        vllm_block_size: int,
        parallel_strategy: ParallelStrategy | int,
        legacy_block_size: int | None = None,
        *,
        mq_timeout: float = DEFAULT_MQ_TIMEOUT,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        extra_config: dict[str, Any] | None = None,
        required_chunk_alignment: int | None = None,
        enable_kv_events: bool = False,
    ):
        """
        Args:
            server_urls: LMCache multiprocess request server URLs.
            context: Unused. vLLM's connector still passes a ZMQ context.
            model_name: The model name used for LMCache keys
            vllm_block_size: The block size used in vLLM
            parallel_strategy:
                The parallel strategy, which includes `kv_world_size`,
                `kv_worker_id` and so on. Older vLLM
                connectors pass the KV worker id here.
            legacy_block_size: The vLLM block size passed positionally by
                older vLLM connectors.
            mq_timeout: Timeout in seconds for blocking server requests.
                Ignored when ``extra_config`` is provided.
            heartbeat_interval: Interval in seconds between heartbeat pings.
                Ignored when ``extra_config`` is provided.
            extra_config: Optional dict with keys starting with
                ``lmcache.mp.`` (e.g., ``lmcache.mp.mq_timeout``). When
                provided, it overrides ``mq_timeout`` / ``heartbeat_interval``.
            required_chunk_alignment: Optional model-derived chunk alignment
                used to resolve the client effective chunk size.
            enable_kv_events: Subscribe to CPU events on every backing server.
        """
        (
            vllm_block_size,
            parallel_strategy,
            mq_timeout,
            _supports_autostart,
        ) = _normalize_adapter_init_args(
            vllm_block_size,
            parallel_strategy,
            legacy_block_size,
            mq_timeout,
        )
        assert len(server_urls) >= 1, "At least one server url required"
        self._server_urls: list[str] = list(server_urls)
        request_api_key = _connector_request_api_key(extra_config)
        self.req_clients: dict[str, RequestClient] = {
            url: RequestClientFactory.create(url, api_key=request_api_key)
            for url in self._server_urls
        }
        self._nonblocking_lookup_status = (
            ExtraConfigDefault.nonblocking_lookup_status.default
        )
        client_minimum_chunk_size: int | None = None
        if extra_config is not None:
            cfg = _resolve_extra_config(extra_config)
            mq_timeout = cfg[ExtraConfigDefault.mq_timeout.name]
            heartbeat_interval = cfg[ExtraConfigDefault.heartbeat_interval.name]
            self._nonblocking_lookup_status = cfg[
                ExtraConfigDefault.nonblocking_lookup_status.name
            ]
            client_minimum_chunk_size = extra_config.get("lmcache.mp.chunk_size")
        self._mq_timeout = mq_timeout
        self._required_chunk_alignment = required_chunk_alignment
        self._client_minimum_chunk_size = client_minimum_chunk_size

        # Submitted lookups until cleanup_lookup_result. Each keeps its result
        # once resolved, so repeated checks return the same value after the
        # server has handed the hit count over (exactly once).
        self._lookups: dict[str, LookupState] = {}

        self.model_name = model_name
        self.parallel_strategy = parallel_strategy
        self._snapshot_scheduler_id = uuid.uuid4().hex
        self._snapshot_sequence = 0

        # Read chunk size from lmcache
        chunk_sizes: dict[str, int] = {}
        for url, client in self.req_clients.items():
            try:
                chunk_sizes[url] = get_lmcache_chunk_size(
                    client,
                    timeout=self._mq_timeout,
                    required_chunk_alignment=required_chunk_alignment,
                    client_minimum_chunk_size=client_minimum_chunk_size,
                )
            except TimeoutError:
                for c in self.req_clients.values():
                    c.close()
                _raise_server_unreachable(url, self._mq_timeout)

        # All servers must share chunk_size, otherwise the min() aggregation
        # over per-server hits would mix different granularities.
        unique_sizes = set(chunk_sizes.values())
        if len(unique_sizes) != 1:
            raise ValueError(
                f"All LMCache servers must share the same chunk_size, got {chunk_sizes}"
            )
        self.lmcache_tokens_per_chunk = unique_sizes.pop()

        if self.lmcache_tokens_per_chunk % vllm_block_size != 0:
            raise ValueError(
                f"LMCache chunk size {self.lmcache_tokens_per_chunk} must be a "
                f"multiple of {vllm_block_size} (the vLLM block size scaled by "
                f"decode_context_parallel_size). Set --chunk-size to a multiple "
                f"of {vllm_block_size}."
            )
        self.blocks_in_chunk = self.lmcache_tokens_per_chunk // vllm_block_size

        # Health state: one Event per server. The adapter is considered healthy
        # only if ALL per-server events are set (any unhealthy server taints
        # the whole adapter, matching the min() semantics used for lookups).
        self._health_events: dict[str, threading.Event] = {}
        for url in self._server_urls:
            ev = threading.Event()
            ev.set()
            self._health_events[url] = ev

        # Event subscriptions need heartbeats before the first lookup.
        self._heartbeat_interval = heartbeat_interval
        # ``None`` distinguishes "not started" from a populated per-server
        # heartbeat map.  An empty map cannot be used as the sentinel because
        # it is also the natural initial value before any heartbeat is made.
        self._heartbeats: dict[str, HeartbeatThread] | None = None
        self._heartbeat_lock = threading.Lock()

        # For TP/PP: track partial store completions across steps.
        # Events must be reported by all world_size workers before considered complete.
        self._expected_worker_count = parallel_strategy.vllm_world_size
        self._store_request_pending_counts: dict[str, int] = {}

        self._kv_events_enabled = enable_kv_events
        # Keep the UUID identity in the existing signed-int64 RPC field.
        self.instance_id: int | None = (
            uuid.uuid4().int & ((1 << 63) - 1) if enable_kv_events else None
        )
        self._kv_events: list[CacheEvent] = []
        self._kv_event_lock = threading.RLock()
        self._kv_event_subscriptions: dict[str, MPKVEventSubscriber] = {}
        self._kv_event_incarnations: dict[str, int | None] = {}
        # Each server invalidates only the CPU hashes it announced.
        self._announced_kv_hashes: dict[str, set[bytes]] = {}
        if enable_kv_events:
            labels = (model_name, self.instance_id)
            self._kv_events_buffered = _KV_EVENTS_BUFFERED.labels(*labels)
            self._kv_events_generated = _KV_EVENTS_GENERATED.labels(*labels)
            self._kv_events_drained = _KV_EVENTS_DRAINED.labels(*labels)
            self._kv_events_buffered.set(0)
            self._kv_event_batches = _KV_EVENT_BATCHES.labels(*labels)
            self._kv_event_resyncs = {
                reason: _KV_EVENT_RESYNCS.labels(*labels, reason)
                for reason in ("server_restart", "events_lost", "stream_closed")
            }
            assert self.instance_id is not None
            for url, client in self.req_clients.items():
                self._kv_event_incarnations[url] = None
                self._announced_kv_hashes[url] = set()
                self._kv_event_subscriptions[url] = MPKVEventSubscriber(
                    client,
                    self.instance_id,
                    self.model_name,
                    partial(self._drain_kv_event_updates, url),
                )
            self._ensure_heartbeat_started()
            for subscriber in self._kv_event_subscriptions.values():
                subscriber.start()

    @property
    def world_size(self) -> int:
        """Get the kv world size."""
        return self.parallel_strategy.kv_world_size

    @property
    def tp_size(self) -> int:
        """The tensor parallel size."""
        return self.parallel_strategy.kv_tp_size

    @property
    def is_healthy(self) -> bool:
        """True iff every backing LMCache server is healthy."""
        return all(ev.is_set() for ev in self._health_events.values())

    def _ensure_heartbeat_started(self) -> None:
        """Lazily start the heartbeat thread on first use."""
        if self._heartbeats is not None:
            return
        with self._heartbeat_lock:
            if self._heartbeats is not None:
                return
            heartbeats: dict[str, HeartbeatThread] = {}
            for url, client in self.req_clients.items():
                hb = HeartbeatThread(
                    req_client=client,
                    health_event=self._health_events[url],
                    interval=self._heartbeat_interval,
                    instance_id=self.instance_id,
                )

                def recover(
                    server_url: str = url, req_client: RequestClient = client
                ) -> bool:
                    return self._recover_server_chunk_size(server_url, req_client)

                hb.register_recover_callback(recover)
                hb.start()
                heartbeats[url] = hb
            self._heartbeats = heartbeats

    def _recover_server_chunk_size(
        self, server_url: str, req_client: RequestClient
    ) -> bool:
        """Restore one server's chunk-size agreement before marking it healthy."""
        return _verify_recovered_chunk_size(
            req_client,
            self.lmcache_tokens_per_chunk,
            self._mq_timeout,
            self._required_chunk_alignment,
            self._client_minimum_chunk_size,
            server_url,
        )

    @_lmcache_nvtx_annotate
    def maybe_submit_lookup_request(
        self,
        request_id: str,
        packed_token_ids: bytes,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
        reserve_last_token: bool = False,
        include_unfull_chunk: bool = False,
        start: int = 0,
    ) -> bool:
        """
        Submit a new lookup request to LMCache if there is no ongoing request.

        Sends LOOKUP to every server without waiting for the ack, so the
        scheduler thread is not blocked here. Each server's prefetch status
        is queried as soon as that server acks, and ``check_lookup_result``
        reports the result.

        Args:
            request_id: The ID of the lookup request. The same ID indicates it's
                from the same request
            packed_token_ids: Packed token IDs to lookup from LMCache.
            cache_salt: Per-user isolation salt. Requests with different
                cache_salt values produce separate cache entries.
            request_configs: Optional LMCache request configs to include in
                the IPC key.
            reserve_last_token: Whether to exclude the final token before
                aligning the lookup range.
            include_unfull_chunk: Send the unaligned lookup length, so the
                hit may end with an unfull chunk and ``check_lookup_result``
                can return a count that is not a multiple of the chunk size.
                Otherwise the length is floored to whole chunks.
            start: Chunk-aligned start token index of the lookup; tokens
                below it are covered by the engine's prefix cache, so the
                server touches but does not lock or prefetch them. A start
                at the aligned end is valid: the server submits no prefetch
                and reports the covered prefix as the hit.

        Returns:
            Whether a LOOKUP actually went out. Key per-lookup state off
            this so it cannot drift from what the server received.

        Notes:
            This function will have a side-effect: submitting a look up request to
            LMCache, which will essentially 'lock' the KV cache chunks in the LMCache
            for later retrieve operations.
            In the meantime, this function will record the lookup request, and the
            status of the look up request can be checked by `check_lookup_result`.
        """
        self._ensure_heartbeat_started()

        if not self.is_healthy:
            return False

        if request_id in self._lookups:
            # Skip if there is already a lookup request
            return False

        lookup_tokens = max(
            0, num_packed_tokens(packed_token_ids) - int(reserve_last_token)
        )
        aligned_end = (
            lookup_tokens // self.lmcache_tokens_per_chunk
        ) * self.lmcache_tokens_per_chunk
        end = lookup_tokens if include_unfull_chunk else aligned_end

        key = self._create_key(
            packed_token_ids,
            start=start,
            end=end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        ).no_worker_id_version()

        # Do not wait for the acknowledgement here: that is a full server
        # round trip on the scheduler thread.
        lookup = LookupState(
            key,
            self.req_clients,
            tp_size=self.tp_size,
            tokens_per_chunk=self.lmcache_tokens_per_chunk,
            timeout=self._mq_timeout,
            blocking_lookup=not self._nonblocking_lookup_status,
        )
        self._lookups[request_id] = lookup
        lookup.submit()
        return True

    @_lmcache_nvtx_annotate
    def check_lookup_result(self, request_id: str) -> int | None:
        """
        Check the result of a previously submitted lookup request.

        Never waits for a LOOKUP ack. A server's QUERY_PREFETCH_STATUS goes
        out once that server has acked, and is re-sent while the server
        answers that the prefetch is still running. By default this call does
        not wait for status replies either; setting
        ``lmcache.mp.nonblocking_lookup_status`` to False makes it wait for the
        replies in flight. Returns the matched token count once every server
        has reported, or None while the prefetch is in progress.

        A LOOKUP or status RPC that is not answered within ``mq_timeout``
        marks that server unhealthy and makes this return 0 from then on,
        matching the behaviour of a timed-out synchronous submit.

        Args:
            request_id: The ID of the lookup request submitted in
                `maybe_submit_lookup_request`

        Returns:
            An integer representing the total number of tokens matched
            in LMCache (prefix matching), or
            None if the lookup request is not finished yet.
        """
        lookup = self._lookups.get(request_id)
        if lookup is None or not self.is_healthy:
            # No job (unhealthy at submit time or already cleaned up), or a
            # server went down: give up on this lookup.
            return 0

        for url in lookup.on_scheduler_check():
            self._mark_lookup_timed_out(url)
        return lookup.get_result()

    def num_blocks_per_chunk(self) -> int:
        """
        Returns:
            The number of vllm blocks in a LMCache data chunk
        """
        return self.blocks_in_chunk

    def cleanup_lookup_result(self, request_id: str) -> None:
        """
        Clean up lookup state for a finished request to prevent memory leak.

        The request's lookup stops sending RPCs, and replies still in flight
        are ignored.

        Args:
            request_id: The ID of the finished request.
        """
        lookup = self._lookups.pop(request_id, None)
        if lookup is not None:
            lookup.close()

    def reset_cache(self) -> bool:
        """Ask every backing LMCache server to best-effort clear idle cache.

        Sends non-forced CLEAR to every backing LMCache server and waits for
        the RPCs to complete. Locked in-flight objects and scheduler-side
        lookup bookkeeping are preserved.

        Returns:
            True when every server answers CLEAR, False on timeout or RPC
            failure.
        """
        deadline = time.monotonic() + self._mq_timeout
        futures: dict[str, MessagingFuture[Any]] = {}
        success = True
        for url in self._server_urls:
            try:
                futures[url] = self.req_clients[url].clear(force=False)
            except Exception:
                logger.warning("Failed to submit CLEAR to %s.", url, exc_info=True)
                success = False

        for url, future in futures.items():
            try:
                remaining = max(0.0, deadline - time.monotonic())
                future.result(timeout=remaining)
            except TimeoutError:
                logger.warning(
                    "CLEAR to %s did not complete within the %ss reset budget.",
                    url,
                    self._mq_timeout,
                )
                success = False
            except Exception:
                logger.warning("CLEAR to %s failed.", url, exc_info=True)
                success = False

        return success

    def shutdown(self) -> None:
        """Join event receivers, stop heartbeats, then close borrowed clients."""
        for subscriber in self._kv_event_subscriptions.values():
            subscriber.close()
        with self._heartbeat_lock:
            if self._heartbeats is not None:
                for hb in self._heartbeats.values():
                    hb.stop()
        for client in self.req_clients.values():
            client.close()

    def get_kv_events(self) -> list[CacheEvent]:
        """Drain buffered CPU events in receiver order.

        The shared subscriber receives server batches independently of model
        steps; this adapter converts them on its notification callback. vLLM
        controls when the resulting buffer is drained and published.

        Returns:
            Buffered CPU events, or an empty list when disabled or unchanged.
        """
        if not self._kv_events_enabled:
            return []
        with self._kv_event_lock:
            events, self._kv_events = self._kv_events, []
            self._kv_events_drained.inc(len(events))
            self._kv_events_buffered.set(0)
            return events

    def free_lookup_locks(
        self,
        packed_token_ids: bytes,
        start: int,
        end: int,
        request_id: str,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Release read locks acquired during lookup without a full retrieve.

        Use this when some chunks matched by lookup overlap with blocks that
        vLLM has already computed, so they will never be retrieved.  Calling
        this prevents those chunks from holding read locks until TTL expiry.

        Or use this when a request is cancelled or aborted after lookup but
        before retrieve to avoid holding read locks until TTL expiry.

        When ``start`` or ``end`` is not aligned to the chunk size, the
        entire chunk containing start boundary is freed but not end boundary.
        It is caller's responsibility to properly align the boundaries.

        Args:
            packed_token_ids: Packed token IDs for the key (same as used
                in lookup).
            start: Start token index.
            end: End token index.
            request_id: The request ID.
            cache_salt: Per-user isolation salt.
            request_configs: Optional LMCache request configs to include in
                the IPC key.
            extra_ranges: Lock ranges left by this request's earlier,
                abandoned lookups, as ``(start, end)`` token pairs ending at
                that lookup's hit boundary. Released in the same RPC.
        """
        if not self.is_healthy:
            return

        # Free [start, end) and any extra ranges on every server.
        base_key = self._create_key(
            packed_token_ids,
            start=start,
            end=end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        ).no_worker_id_version()
        for url in self._server_urls:
            self.req_clients[url].free_lookup_locks(
                base_key, self.tp_size, extra_ranges
            )

    def end_session(self, request_id: str) -> None:
        """
        Notify LMCache server to remove the session for a finished request.

        If the request's lookup is still tracked, it stops sending RPCs, and
        this function blocks until its LOOKUP and status RPCs already in
        flight complete, so their handlers cannot recreate the session after
        END_SESSION.

        Args:
            request_id: The ID of the finished request.
        """
        if not self.is_healthy:
            return

        lookup = self._lookups.get(request_id)
        if lookup is not None:
            url = lookup.drain()
            if url is not None:
                self._mark_lookup_timed_out(url)
                return

        for url in self._server_urls:
            self.req_clients[url].end_session(request_id)

    def report_block_allocations(
        self,
        records: list[BlockAllocationRecord],
    ) -> None:
        """Report vLLM GPU block allocation deltas to LMCache server.

        Fire-and-forget: does not wait for a response. If the server
        is unhealthy the report is silently dropped.

        Args:
            records: List of BlockAllocationRecord with per-request
                block and token allocation deltas.
        """
        if not self.is_healthy or not records:
            return

        for url in self._server_urls:
            self.req_clients[url].report_block_allocation(
                os.getpid(), self.model_name, records
            )

    def report_request_snapshot(
        self,
        requests: tuple[RequestSnapshotEntry, ...],
        scheduling_policy: str,
    ) -> bool:
        """Submit a snapshot to every backing server without waiting for replies.

        Args:
            requests: Copied request records; their order is not scheduling order.
            scheduling_policy: vLLM scheduling policy name, such as ``fcfs``.

        Returns:
            True if submitted, False if skipped because the adapter is unhealthy.
        """
        if not self.is_healthy:
            return False

        self._snapshot_sequence += 1
        snapshot = RequestSnapshot(
            scheduler_id=self._snapshot_scheduler_id,
            sequence=self._snapshot_sequence,
            model_name=self.model_name,
            scheduling_policy=scheduling_policy,
            requests=requests,
        )
        for client in self.req_clients.values():
            client.report_request_snapshot(snapshot)
        return True

    # Helper functions
    def _buffer_kv_events(self, events: Sequence[CacheEvent]) -> None:
        """Append events to the buffer vLLM drains and update its metrics."""
        if not events:
            return
        with self._kv_event_lock:
            self._kv_events.extend(events)
            self._kv_events_generated.inc(len(events))
            self._kv_events_buffered.set(len(self._kv_events))

    def _drain_kv_event_updates(
        self, server_url: str, subscriber: MPKVEventSubscriber
    ) -> None:
        """Apply pushes on the receiver thread without waiting for a vLLM step."""
        with self._kv_event_lock:
            for update in subscriber.drain():
                if isinstance(update, KVEventStreamClosed):
                    if update.error is None:
                        self._resync_kv_events(server_url, "stream_closed")
                    else:
                        self._disable_kv_event_stream(server_url, update.error)
                else:
                    self._apply_kv_event_batch(server_url, update)

    def _disable_kv_event_stream(self, server_url: str, reason: str) -> None:
        """Withdraw this server's placements without announcing local stores."""
        logger.warning("Disabling KV events from %s: %s", server_url, reason)
        self._resync_kv_events(server_url, "stream_closed")

    def _apply_kv_event_batch(self, server_url: str, result: KVEventBatch) -> None:
        """Buffer one pushed batch; the caller holds the event lock."""
        self._kv_event_batches.inc()
        if not result.enabled:
            self._disable_kv_event_stream(
                server_url,
                "the LMCache server records no cache events; see the server's "
                "--kv-event-log-size and --disable-observability",
            )
            return
        if self._kv_event_incarnations[server_url] is None:
            # First contact: nothing was announced from this log yet, so a
            # trimmed log is not a loss.
            self._kv_event_incarnations[server_url] = result.incarnation
        elif result.incarnation != self._kv_event_incarnations[server_url]:
            self._kv_event_incarnations[server_url] = result.incarnation
            self._resync_kv_events(server_url, "server_restart")
        elif result.lost:
            self._resync_kv_events(server_url, "events_lost")
        for record in result.events:
            self._apply_kv_event_record(server_url, record)

    def _apply_kv_event_record(self, server_url: str, record: KVEventRecord) -> None:
        """Publish CPU changes once, removing only previously announced hashes."""
        if record.medium != "CPU":
            return
        announced = self._announced_kv_hashes[server_url]
        if record.kind == KV_EVENT_KIND_REMOVED:
            hashes = [h for h in record.block_hashes if h in announced]
            if not hashes:
                return
            announced.difference_update(hashes)
            self._buffer_kv_events(
                [CacheRemoveEvent(block_hashes=list(hashes), medium=record.medium)]
            )
        elif record.kind == KV_EVENT_KIND_STORED:
            hashes = [h for h in record.block_hashes if h not in announced]
            if not hashes or not record.token_ids:
                return
            announced.update(hashes)
            self._buffer_kv_events(
                [
                    CacheStoreEvent(
                        block_hashes=list(hashes),
                        parent_block_hash=record.parent_block_hash,
                        token_ids=list(record.token_ids),
                        block_size=self.lmcache_tokens_per_chunk,
                        lora_id=None,
                        medium=record.medium,
                        lora_name=None,
                    )
                ]
            )
        else:
            logger.warning("Ignoring KV event record of unknown kind %r", record.kind)

    def _resync_kv_events(self, server_url: str, reason: str) -> None:
        """Withdraw announced CPU placements after loss, restart, or stream failure."""
        self._kv_event_resyncs[reason].inc()
        logger.warning("Resynchronizing CPU KV events after %s", reason)
        if self._announced_kv_hashes[server_url]:
            self._buffer_kv_events(
                [
                    CacheRemoveEvent(
                        block_hashes=sorted(self._announced_kv_hashes[server_url]),
                        medium="CPU",
                    )
                ]
            )
            self._announced_kv_hashes[server_url].clear()

    def _create_key(
        self,
        token_bytes: bytes,
        start: int,
        end: int,
        request_id: str,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
    ) -> IPCCacheServerKey:
        """Convert packed token IDs to an IPC cache engine key.

        Args:
            token_bytes: The packed token IDs.
            start: Start token index.
            end: End token index.
            request_id: The request ID.
            cache_salt: Per-user isolation salt.
            request_configs: Optional LMCache request configs to include in
                the IPC key.

        Returns:
            IPCCacheServerKey: The constructed key.
        """
        # NOTE: for the scheduler adapter, we don't have a worker id,
        # so we set it to None in the key.
        return IPCCacheServerKey(
            model_name=self.model_name,
            world_size=self.world_size,
            worker_id=None,
            token_bytes=token_bytes,
            start=start,
            end=end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        )

    def update_pending_store_count(self, req_id: str, count: int) -> bool:
        """
        Update the pending store count for a request.

        Args:
            req_id: The request ID.
            count: The number of workers that have finished the request.

        Returns:
            True if the store request is finished, False otherwise.
        """
        total = self._store_request_pending_counts.get(req_id, 0) + count
        if total >= self._expected_worker_count:
            self._store_request_pending_counts.pop(req_id, None)
            return True
        else:
            self._store_request_pending_counts[req_id] = total
            return False

    def _mark_lookup_timed_out(self, url: str) -> None:
        """Log and mark ``url`` unhealthy after an unanswered lookup RPC."""
        logger.warning(
            "Lookup RPC to %s timed out after %ss. Marking server as unhealthy.",
            url,
            self._mq_timeout,
        )
        self._health_events[url].clear()


class LMCacheMPWorkerAdapter:
    def __init__(
        self,
        server_url: str,
        context: object | None,
        model_name: str,
        vllm_block_size: int,
        parallel_strategy: ParallelStrategy | int,
        legacy_block_size: int | None = None,
        *,
        mq_timeout: float = DEFAULT_MQ_TIMEOUT,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        extra_config: dict[str, Any] | None = None,
        required_chunk_alignment: int | None = None,
    ):
        """Initialize the worker adapter for current or legacy vLLM callers.

        Args:
            server_url: LMCache multiprocess request server URL.
            context: Unused. vLLM's connector still passes a ZMQ context.
            model_name: The model name used for LMCache keys.
            vllm_block_size: The block size used in vLLM, or legacy KV world
                size when ``parallel_strategy`` is an int.
            parallel_strategy: Current ``ParallelStrategy`` metadata, or the
                legacy KV worker id from older vLLM connectors.
            legacy_block_size: The vLLM block size passed positionally by
                older vLLM connectors.
            mq_timeout: Timeout in seconds for blocking server requests.
                Ignored when ``extra_config`` is provided.
            heartbeat_interval: Interval in seconds between heartbeat pings.
                Ignored when ``extra_config`` is provided.
            extra_config: Optional dict with keys starting with
                ``lmcache.mp.`` (e.g., ``lmcache.mp.mq_timeout``). When
                provided, it overrides ``mq_timeout`` / ``heartbeat_interval``.
            required_chunk_alignment: Optional model-derived chunk alignment
                used to resolve the client effective chunk size.

        Raises:
            TypeError: If the connector argument shape is unsupported.
            ValueError: If enabled auto-start configuration is invalid.
            ConnectionError: If auto-start fails or the MP server handshake fails.
        """
        (
            vllm_block_size,
            parallel_strategy,
            mq_timeout,
            supports_autostart,
        ) = _normalize_adapter_init_args(
            vllm_block_size,
            parallel_strategy,
            legacy_block_size,
            mq_timeout,
        )
        worker_set_id = (extra_config or {}).get("lmcache.mp.worker_set_id")
        if worker_set_id is not None and not isinstance(worker_set_id, str):
            raise ValueError("lmcache.mp.worker_set_id must be a string")
        self._worker_set_id = worker_set_id
        self._mp_server_launcher = None
        client_minimum_chunk_size: int | None = None
        if extra_config is not None:
            # Only connectors that pass the actual vLLM worker rank can elect a
            # unique local server owner.
            if supports_autostart and parallel_strategy.vllm_worker_id == 0:
                # Retain the Popen handle without tying it to adapter shutdown.
                # vLLM process-tree cleanup may still terminate the child server.
                self._mp_server_launcher = maybe_start_mp_server_from_url(
                    extra_config=extra_config,
                    server_url=server_url,
                    api_key=_connector_request_api_key(extra_config),
                )
            elif supports_autostart:
                wait_for_mp_server_from_url(
                    extra_config=extra_config,
                    server_url=server_url,
                    api_key=_connector_request_api_key(extra_config),
                )
            cfg = _resolve_extra_config(extra_config)
            mq_timeout = cfg[ExtraConfigDefault.mq_timeout.name]
            heartbeat_interval = cfg[ExtraConfigDefault.heartbeat_interval.name]
            client_minimum_chunk_size = extra_config.get("lmcache.mp.chunk_size")
            # Only treat ``mp_transfer_mode`` as an explicit override when
            # the user actually set it in extra_config; otherwise leave it
            # as ``None`` so ``create_transfer_context`` can still consult
            # the ``LMCACHE_MP_TRANSFER_MODE`` env var.
            mp_mode_key = (
                _EXTRA_CONFIG_KEY_PREFIX + ExtraConfigDefault.mp_transfer_mode.name
            )
            if mp_mode_key in extra_config:
                self._mp_transfer_mode = cfg[ExtraConfigDefault.mp_transfer_mode.name]
            else:
                self._mp_transfer_mode = None
            set_ipc_policy(
                isolated_ipc=cfg[ExtraConfigDefault.isolated_ipc.name],
                use_vmm_api=cfg[ExtraConfigDefault.use_vmm_api.name],
            )
        else:
            self._mp_transfer_mode = None
        self.req_client = RequestClientFactory.create(
            server_url,
            api_key=_connector_request_api_key(extra_config),
        )
        self._mq_timeout = mq_timeout
        self._server_url = server_url
        self._required_chunk_alignment = required_chunk_alignment
        self._client_minimum_chunk_size = client_minimum_chunk_size

        # Instance id for GPU worker. uuid4-derived (OS entropy) rather
        # than os.getpid() to avoid collision in containerized deployments.
        # Masked to 63 bits to stay signed-int64-safe for any msgpack peer.
        self.instance_id: int = uuid.uuid4().int & ((1 << 63) - 1)
        logger.info(
            "LMCache MP worker adapter created with instance_id=%d",
            self.instance_id,
        )

        # Registered kv caches from vLLM
        self.kv_caches: dict[str, torch.Tensor] = {}
        self._layout_hints: "LayoutHints | None" = None
        self.engine_group_infos: list[EngineGroupInfo] = []
        # Transport context for transfer operations.
        self.transfer_ctx: TransferContext | None = None
        # Publishing a freshly registered context and shutdown() both take
        # this lock: shutdown marks itself started under it, and a context is
        # published only if shutdown has not started, so shutdown always sees
        # the context it must unregister and close.
        self._transfer_ctx_lock = threading.Lock()
        self._shutdown_started = False
        # Serializes unregister_kv_caches(), restore_kv_caches() and heartbeat
        # re-registration, so a recovery cycle cannot register memory the
        # engine is about to release.
        self._registration_lock = threading.Lock()
        # True from unregister_kv_caches() until restore_kv_caches(): the
        # engine may have released the KV caches' memory meanwhile.
        self._kv_caches_released = False

        # Request futures
        self.store_futures: dict[str, MessagingFuture[StoreResult]] = {}
        # Stores that read blocks the scheduler pinned, by ``op.pin_id``,
        # until they end; then the pin ids until pop_ended_pins reports them.
        self._pinned_store_futures: dict[int, MessagingFuture[StoreResult]] = {}
        self._ended_pins: list[int] = []
        # request_id -> (future, block_ids)
        self.retrieve_futures: dict[
            str, tuple[MessagingFuture[RetrieveResult], list[int]]
        ] = {}
        # The IPC handle is not enough by itself; CUDA needs the exporting
        # event object to stay alive until the consumer is done with it.
        self.store_events: dict[str, _IpcEvent] = {}
        self.retrieve_events: dict[str, _IpcEvent] = {}

        # Alternative error reports, drained together by either public getter.
        self.error_block_ids: set[int] = set()
        self._failed_request_ids: set[str] = set()

        # Retrieve request ids dropped by the unhealthy early-return of
        # submit_retrieve_request. get_finished must still report each id
        # exactly once, or async loads hang in WAITING_FOR_REMOTE_KVS.
        self._dropped_retrieves: set[str] = set()

        # The store requests that have finished execution in LMCache
        self.finished_stores: set[str] = set()
        # The finished request ids that are passed via vLLM and also
        # have corresponding store requests submitted to LMCache before
        self.previously_finished: set[str] = set()
        # Request IDs already returned as finished_sending to the scheduler.
        # Prevents re-reporting the same ID after drain clears tracking sets.
        self._returned_finished: set[str] = set()

        # Monotonic registration epoch and per-RPC lease fence for degraded-mode
        # GPU block UAF safety.
        self._epoch_lock = threading.Lock()
        self._registration_epoch: int = 0
        self._transfer_lease_s: float = _DEFAULT_TRANSFER_LEASE_S
        self._store_leases: dict[str, int] = {}
        self._retrieve_leases: dict[str, int] = {}
        self._pinned_store_leases: dict[int, int] = {}
        self._pending_degraded_stores: dict[str, _PendingDegradedStore] = {}
        self._pending_degraded_retrieves: dict[str, _PendingDegradedRetrieve] = {}
        self._pending_degraded_pins: dict[int, _PendingDegradedPin] = {}

        self.model_name = model_name
        self.parallel_strategy = parallel_strategy

        # Read chunk size from lmcache
        try:
            lmcache_tokens_per_chunk = get_lmcache_chunk_size(
                self.req_client,
                timeout=self._mq_timeout,
                required_chunk_alignment=required_chunk_alignment,
                client_minimum_chunk_size=client_minimum_chunk_size,
            )
        except TimeoutError:
            self.req_client.close()
            _raise_server_unreachable(server_url, self._mq_timeout)
        self.lmcache_tokens_per_chunk = lmcache_tokens_per_chunk
        if lmcache_tokens_per_chunk % vllm_block_size != 0:
            raise ValueError(
                f"LMCache chunk size {lmcache_tokens_per_chunk} must be a "
                f"multiple of {vllm_block_size} (the vLLM block size scaled by "
                f"decode_context_parallel_size). Set --chunk-size to a multiple "
                f"of {vllm_block_size}."
            )
        self.vllm_block_size = vllm_block_size
        self.blocks_in_chunk = lmcache_tokens_per_chunk // vllm_block_size
        self.lmcache_tokens_per_chunk = lmcache_tokens_per_chunk

        # Experimental intermediate tensor transfer
        self.experimental: set[str] = get_experimental(
            self.req_client, timeout=self._mq_timeout
        )
        self.dispatcher: "Dispatcher | None" = None

        # Health state (shared with heartbeat thread)
        self._health_event = threading.Event()
        self._health_event.set()

        # The connector starts heartbeat after startup-ready registration.
        # Old vLLM and direct adapter users retain lazy start on first transfer.
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat: HeartbeatThread | None = None
        self._heartbeat_lock = threading.Lock()
        if 3 * heartbeat_interval > _SERVER_REAP_TIMEOUT_FLOOR_SECONDS:
            logger.warning(
                "lmcache.mp.heartbeat_interval is %.1fs, so 3 x "
                "heartbeat_interval (%.1fs) exceeds the MP server's "
                "default worker reap timeout floor (%.1fs). Raise the "
                "server's worker reap timeout to at least 3 x the "
                "heartbeat interval, or the server may reap this "
                "worker between heartbeats.",
                heartbeat_interval,
                3 * heartbeat_interval,
                _SERVER_REAP_TIMEOUT_FLOOR_SECONDS,
            )

        # request telemetry, used for prefill-decode disagg
        # TODO: pass down the configuration via vLLM connector config
        # instead of env var
        self.request_telemetry = RequestTelemetryFactory.create(
            telemetry_type=os.getenv("LMCACHE_REQUEST_TELEMETRY_TYPE", "noop"),
            config={
                "endpoint": os.getenv(
                    "LMCACHE_REQUEST_TELEMETRY_ENDPOINT",
                    "http://localhost:5768/api/v1/telemetry",
                ),
            },
        )

        self.lazy_offload = (
            extra_config.get("lmcache.mp.lazy_offload", False)
            if extra_config
            else False
        )

        # Completed store requests to report via build_connector_worker_meta
        self._completed_store_requests: dict[str, int] = {}
        # Requests whose store did not succeed on this rank (failed result,
        # or dropped while unhealthy). Reported alongside the completion
        # receipts so the scheduler can break their stored-prefix chains.
        self._failed_store_requests: set[str] = set()

    @property
    def is_healthy(self) -> bool:
        """Whether the LMCache server is healthy.

        Reflects the most recent heartbeat result. KV cache
        re-registration on the unhealthy->healthy transition is handled
        by the heartbeat thread itself via ``register_recover_callback``,
        so this property only reads the shared event.
        """
        return self._health_event.is_set()

    @property
    def world_size(self) -> int:
        """Get the kv world size."""
        return self.parallel_strategy.kv_world_size

    @property
    def worker_id(self) -> int:
        """Get the kv worker id."""
        return self.parallel_strategy.kv_worker_id

    @property
    def is_kv_writer(self) -> bool:
        """Whether this rank is the keyed rank of a registered group."""
        return is_kv_writer(self.engine_group_infos, self.worker_id)

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        layout_hints: "LayoutHints | None" = None,
    ) -> None:
        """
        Register the kv caches with LMCache server.

        Args:
            kv_caches: A dict of kv caches to register. The keys are the
                layer names and the values are the corresponding tensors.
            engine_group_infos: LMCache-owned engine KV cache group metadata.
            layout_hints: Engine layout hints forwarded to the server; built
                here from the ambient vLLM config when not provided.

        Raises:
            ConnectionError: if the server does not respond within
                mq_timeout.
            ValueError: if the LMCache chunk size is not a multiple of an
                engine group's ``tokens_per_block`` (chunk boundaries would
                not align with that group's paged-chunk boundaries).
        """
        logger.info("Registering kv caches")
        for info in engine_group_infos:
            if (
                info.tokens_per_block > 0
                and self.lmcache_tokens_per_chunk % info.tokens_per_block
            ):
                raise ValueError(
                    f"LMCache chunk size {self.lmcache_tokens_per_chunk} must be a "
                    f"multiple of engine group {info.engine_group_id} "
                    f"tokens_per_block {info.tokens_per_block}"
                )
        self.kv_caches = kv_caches
        self.engine_group_infos = list(engine_group_infos)
        # Reused when heartbeat recovery re-registers.
        self._layout_hints = (
            layout_hints if layout_hints is not None else vllm_layout_hints()
        )
        self._send_register_kv_caches_request(kv_caches)

    def start_heartbeat(self) -> None:
        """Start heartbeat once after ready registration, without waiting for I/O."""
        self._ensure_heartbeat_started()

    def unregister_kv_caches(self) -> None:
        """Drop the server's registration of the KV caches so the engine can
        release their memory.

        Waits until the server is done with the KV caches for every submitted
        store and retrieve, then unregisters them and closes the transfer
        context. Until :meth:`restore_kv_caches`, heartbeat recovery does not
        register them again and submitting a store or retrieve raises
        ``RuntimeError``. A no-op before :meth:`register_kv_caches` and when
        already unregistered.

        Note:
            The server's imports keep the KV caches' memory alive, so the
            engine frees nothing by releasing it while they are registered.
            An unregistration the server does not acknowledge within
            ``mq_timeout`` is logged, not raised.
        """
        with self._registration_lock:
            if self._kv_caches_released or not self.kv_caches:
                return
            self._wait_for_inflight_transfers()
            with self._transfer_ctx_lock:
                transfer_ctx = self.transfer_ctx
                self.transfer_ctx = None
            self._kv_caches_released = True
            if transfer_ctx is None:
                return
            logger.info("Unregistering KV caches so the engine can release them")
            try:
                future = transfer_ctx.unregister()
                if future is not None:
                    future.result(timeout=self._mq_timeout)
            except REQUEST_FAILURES:
                logger.exception("Unregistering KV caches failed")
            transfer_ctx.close()

    def restore_kv_caches(self) -> None:
        """Register the KV caches again after the engine re-backs their memory.

        Redoes :meth:`unregister_kv_caches`. The caches are wrapped anew, so
        the server imports the memory that backs them now, even when it
        changed at the same addresses. While the server is unhealthy the
        caches are left for heartbeat recovery to register once it answers.
        A no-op unless the caches are unregistered.

        Raises:
            ConnectionError: if the server does not respond within
                mq_timeout. The caches stay unregistered, so calling this
                again retries.
        """
        with self._registration_lock:
            if not self._kv_caches_released:
                return
            if not self.is_healthy:
                logger.warning(
                    "LMCache server is unhealthy. KV caches will be registered "
                    "when it recovers"
                )
                self._kv_caches_released = False
                return
            logger.info("Registering KV caches again after the engine re-backed them")
            if self._send_register_kv_caches_request(self.kv_caches):
                self._kv_caches_released = False

    def _block_ids_per_group(self, op: LoadStoreOp) -> list[list[int]]:
        return expand_engine_block_ids(self.engine_group_infos, op.block_ids)

    def _load_error_block_ids(self, op: LoadStoreOp) -> list[int]:
        block_ids = op.flat_block_ids
        if len(op.block_ids) > 1 and not isinstance(op.block_ids[0], int):
            return block_ids
        return block_ids[op.skip_first_n_tokens // self.vllm_block_size :]

    def _create_transfer_context(self, kv_caches: dict) -> TransferContext:
        """Build the worker-side transfer context; subclasses swap transports."""
        return create_transfer_context(
            kv_caches,
            instance_id=self.instance_id,
            req_client=self.req_client,
            mode=self._mp_transfer_mode,
            fd_channel_path=fd_channel_path_for_url(self._server_url),
            worker_set_id=self._worker_set_id,
        )

    def _send_register_kv_caches_request(
        self,
        kv_caches: dict[str, torch.Tensor],
    ) -> bool:
        """Submit a REGISTER_KV_CACHE request and wait for the response.

        Shared by the public ``register_kv_caches`` entry point and the
        heartbeat recovery path (``_reregister_kv_caches_callback``).

        Args:
            kv_caches: The KV cache dict to register.

        Returns:
            ``True`` once the new context is published; ``False`` if
            shutdown started while it was registering, in which case it is
            unregistered and closed here instead.

        Raises:
            ConnectionError: if the server does not respond within
                mq_timeout.
        """
        self.kv_caches = kv_caches
        transfer_ctx = self._create_transfer_context(kv_caches)
        layout_hints = self._layout_hints
        self._ensure_fence_state()
        with self._epoch_lock:
            self._registration_epoch += 1
            epoch = self._registration_epoch
        try:
            # Register before publishing: a context becomes visible to the
            # transfer paths only once its transport exists, so a store
            # arriving mid-recovery keeps using the context it replaces
            # instead of meeting a half-built one.
            with rpc_context(
                reg_epoch=epoch,
                timeout_s=float(self._mq_timeout),
                wait_for_ready=True,
            ):
                transfer_ctx.register(
                    kv_caches,
                    self.model_name,
                    self.world_size,
                    self.blocks_in_chunk,
                    self._mq_timeout,
                    layout_hints=layout_hints,
                    engine_group_infos=self.engine_group_infos,
                    engine_type=EngineType.VLLM,
                    lmcache_chunk_tokens=self.lmcache_tokens_per_chunk,
                )
        except TimeoutError:
            # Never published, so there is nothing to roll back: close the
            # context that failed to register (it holds an SHM mapping but no
            # transfers) and leave the working one current.
            try:
                transfer_ctx.close()
            except Exception:
                logger.exception("Failed to close unregistered transfer context")
            raise ConnectionError(
                "LMCache server did not respond to "
                "register_kv_caches within "
                f"{self._mq_timeout}s. Is the server running?"
            ) from None
        with self._transfer_ctx_lock:
            published = not self._shutdown_started
            if published:
                old_ctx = self.transfer_ctx
                self.transfer_ctx = transfer_ctx
        if not published:
            # Shutdown started while this context was registering (e.g. a
            # recovery cycle that outlived shutdown's heartbeat join). It
            # has taken, or will take, the current context, so this one is
            # never published and is released here instead.
            logger.info("Shutdown started during registration; discarding")
            try:
                future = transfer_ctx.unregister()
                if future is not None:
                    future.result(timeout=self._mq_timeout)
            except Exception:
                logger.warning("Failed to unregister discarded transfer context")
            try:
                transfer_ctx.close()
            except Exception:
                logger.exception("Failed to close discarded transfer context")
            return False
        if old_ctx is not None:
            # Release the displaced context deterministically instead of at
            # GC time: its close() drains in-flight transfers before
            # unpinning/unmapping the old SHM pool, so a store racing the
            # re-registration can never dereference an unmapped view.
            try:
                old_ctx.close()
            except Exception:
                logger.exception("Failed to close displaced transfer context")
        return True

    def _ensure_heartbeat_started(self) -> None:
        """Start once, after readiness or on direct adapter users' first I/O.

        Registration-aware probes recover lost KV state before restoring health.
        """
        if self._heartbeat is not None:
            return
        with self._heartbeat_lock:
            if self._heartbeat is not None:
                return
            heartbeat = HeartbeatThread(
                req_client=self.req_client,
                health_event=self._health_event,
                interval=self._heartbeat_interval,
                instance_id=self.instance_id,
            )
            heartbeat.register_recover_callback(self._reregister_kv_caches_callback)
            heartbeat.register_probe_callback(self._probe_registration)
            if hasattr(heartbeat, "register_unhealthy_callback"):
                heartbeat.register_unhealthy_callback(self._on_unhealthy_transition)
            heartbeat.start()
            self._heartbeat = heartbeat

    def _ensure_fence_state(self) -> None:
        """Lazily initialize epoch/lease fence fields for __new__ test doubles."""
        if not hasattr(self, "_epoch_lock"):
            self._epoch_lock = threading.Lock()
        if not hasattr(self, "_registration_epoch"):
            self._registration_epoch = 0
        if not hasattr(self, "_transfer_lease_s"):
            self._transfer_lease_s = _DEFAULT_TRANSFER_LEASE_S
        if not hasattr(self, "_store_leases"):
            self._store_leases = {}
        if not hasattr(self, "_retrieve_leases"):
            self._retrieve_leases = {}
        if not hasattr(self, "_pinned_store_leases"):
            self._pinned_store_leases = {}
        if not hasattr(self, "_pending_degraded_stores"):
            self._pending_degraded_stores = {}
        if not hasattr(self, "_pending_degraded_retrieves"):
            self._pending_degraded_retrieves = {}
        if not hasattr(self, "_pending_degraded_pins"):
            self._pending_degraded_pins = {}

    def _on_unhealthy_transition(self) -> None:
        """Advance epoch and cancel in-flight RPCs on transition to degraded mode."""
        self._ensure_fence_state()
        with self._epoch_lock:
            if self._registration_epoch > 0:
                self._registration_epoch += 1
        for _ in range(3):
            try:
                store_futs = list(self.store_futures.values())
                retrieve_futs = [fut for fut, _ in list(self.retrieve_futures.values())]
                pin_futs = list(getattr(self, "_pinned_store_futures", {}).values())
                break
            except RuntimeError:
                continue
        else:
            return
        for fut in (*store_futs, *retrieve_futs, *pin_futs):
            cancel = getattr(fut, "cancel", None)
            if callable(cancel):
                cancel()

    def _probe_registration(self) -> bool | None:
        """Probe primary KV state, except while the engine has released it."""
        with self._registration_lock:
            context = None if self._kv_caches_released else self.transfer_ctx
        if context is None:
            return (
                True
                if send_ping(
                    self.req_client, self._heartbeat_interval, self.instance_id
                )
                else None
            )
        registration_type = (
            "register_kv_cache_engine_driven_context"
            if isinstance(context, EngineDrivenTransferContext)
            else "register_kv_cache"
        )
        deadline = time.monotonic() + self._heartbeat_interval
        self._ensure_fence_state()
        with self._epoch_lock:
            epoch = self._registration_epoch
        try:
            with rpc_context(
                reg_epoch=epoch,
                timeout_s=float(self._heartbeat_interval),
                wait_for_ready=False,
            ):
                probe = self.req_client.ping_registered(
                    self.instance_id, registration_type
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            return probe.result(timeout=remaining)
        except REQUEST_FAILURES:
            logger.debug("Worker registration probe failed", exc_info=True)

        if time.monotonic() >= deadline:
            return None
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            with rpc_context(timeout_s=remaining, wait_for_ready=False):
                capabilities = self.req_client.get_experimental()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            features = capabilities.result(timeout=remaining)
        except REQUEST_FAILURES:
            logger.debug("Worker heartbeat capability check failed", exc_info=True)
            return None
        if "ping_registered" in features:
            return None
        remaining = deadline - time.monotonic()
        if remaining > 0 and send_ping(self.req_client, remaining, self.instance_id):
            return True
        return None

    def _heartbeat_stop_requested(self) -> bool:
        """Whether a created heartbeat thread has a stop requested.

        Returns:
            ``True`` only if a heartbeat exists and its stop was requested.
        """
        heartbeat = self._heartbeat
        return heartbeat is not None and heartbeat.stop_requested

    def _reregister_kv_caches_callback(self) -> bool:
        """Re-register KV caches after an outage or missing-registration probe.

        Runs on the heartbeat thread before the health event is set.

        Returns:
            ``True`` if nothing needs re-registering or registration
            succeeds; ``False`` on failure or a requested heartbeat stop
            (event stays cleared; retried on the next successful PING).
        """
        # Skip all recovery RPCs if shutdown already requested a stop.
        if self._heartbeat_stop_requested():
            logger.info("Heartbeat stop requested; skipping server recovery")
            return False

        if not _verify_recovered_chunk_size(
            self.req_client,
            self.lmcache_tokens_per_chunk,
            self._mq_timeout,
            self._required_chunk_alignment,
            self._client_minimum_chunk_size,
            self._server_url,
        ):
            return False

        if not self.kv_caches:
            # Nothing was registered yet (server flapped before the
            # very first register_kv_caches). Treat as success so the
            # health event can be set.
            return True

        with self._registration_lock:
            # Unregistered caches may have no memory behind them.
            # restore_kv_caches() registers them once the engine re-backs it.
            if not self._kv_caches_released:
                try:
                    if not self._send_register_kv_caches_request(self.kv_caches):
                        return False
                except ConnectionError:
                    logger.exception(
                        "Failed to re-register KV caches after server recovery; "
                        "will retry on next heartbeat"
                    )
                    return False
                except Exception:
                    logger.exception(
                        "Unexpected error during KV cache re-registration; "
                        "will retry on next heartbeat"
                    )
                    return False
                logger.warning(
                    "Finished re-registering KV caches after server recovery"
                )

        if self.dispatcher is not None:
            if not self.dispatcher.reregister():
                logger.warning(
                    "Failed to re-register dispatcher after server recovery; "
                    "will retry on next heartbeat"
                )
                return False

        return True

    def create_recorded_event(self) -> _IpcEvent | None:
        """Create the ordering event required by the active transfer context.

        Returns:
            A recorded event for contexts that need stream ordering, or
            ``None`` for synchronous engine-driven transfer or while the
            adapter is unhealthy and requests will be dropped.

        Raises:
            RuntimeError: If called before ``register_kv_caches()`` or while
                the KV caches are unregistered.
        """
        if not self.is_healthy:
            return None
        return self._require_transfer_ctx(
            "creating transfer events"
        ).create_recorded_event()

    @_lmcache_nvtx_annotate
    def submit_store_request(
        self,
        request_id: str,
        op: LoadStoreOp,
        event: _IpcEvent | None,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
    ):
        """
        Submit a KV cache store request to LMCache

        In lazy offload mode every call produces exactly one completion
        receipt from this rank: a call that creates no store future (a
        non-writer rank, or a drop while the server is unhealthy) reports
        completion immediately, because the scheduler unpins the request's
        blocks only after collecting one receipt per worker rank. Likewise, a
        store with ``op.pin_id`` ends exactly once in :meth:`pop_ended_pins`.

        Args:
            request_id: The ID of the request
            op: The LoadStoreOp describing the store operation.
            event: The device event recorded after the current model inference
                step, or ``None`` for synchronous engine-driven transfer.
            cache_salt: Per-user isolation salt.
            request_configs: Optional LMCache request configs to include in
                the IPC key.

        Raises:
            RuntimeError: If the store reaches the server while the KV caches
                are unregistered or before they are registered.
        """
        self._ensure_heartbeat_started()

        if not self.is_kv_writer:
            # Every group this rank holds is written by another of its
            # server's TP ranks; the server would reserve nothing for this STORE.
            if self.lazy_offload:
                self._completed_store_requests[request_id] = 1
            if op.pin_id is not None:
                self._ended_pins.append(op.pin_id)
            return

        if not self.is_healthy:
            if op.pin_id is not None:
                self._ended_pins.append(op.pin_id)
            if self.lazy_offload:
                logger.warning(
                    "Dropping store for request %s while the server is "
                    "unhealthy; reporting it as completed so its blocks "
                    "are unpinned",
                    request_id,
                )
                self._completed_store_requests[request_id] = 1
                self._failed_store_requests.add(request_id)
            return

        key = self._create_key(
            op.token_bytes,
            op.start,
            op.end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        )
        transfer_ctx = self._require_transfer_ctx("submitting store requests")
        self._ensure_fence_state()
        with self._epoch_lock:
            epoch = self._registration_epoch
        lease_until_ns = (
            time.monotonic_ns() + int(self._transfer_lease_s * 1_000_000_000)
            if epoch > 0
            else 0
        )
        with rpc_context(
            reg_epoch=epoch,
            lease_until_ns=lease_until_ns,
            timeout_s=self._transfer_lease_s,
            wait_for_ready=False,
        ):
            future = transfer_ctx.submit_store(
                request_id,
                key,
                self.kv_caches,
                self._block_ids_per_group(op),
                event,
                self.blocks_in_chunk,
            )
        self.store_futures[request_id] = future
        if lease_until_ns > 0:
            self._store_leases[request_id] = lease_until_ns
        if event is not None:
            self.store_events[request_id] = event
        if op.pin_id is not None:
            self._pinned_store_futures[op.pin_id] = future
            if lease_until_ns > 0:
                self._pinned_store_leases[op.pin_id] = lease_until_ns

    def pop_ended_pins(self) -> list[int]:
        """Return the pins whose store ended on this rank since the last call.

        A store ends as in :meth:`get_finished`: when its future is done,
        successful or failed, or at once when this rank sends nothing (it
        writes no group, or the server is unhealthy). Once the server is
        unhealthy, running stores with an active monotonic lease are cancelled
        and fenced until their lease expires or the server confirms completion.
        Each pin is returned once.

        Returns:
            The ``op.pin_id`` of each ended store submitted with one.
        """
        self._ensure_fence_state()
        now_ns = time.monotonic_ns()
        if not self.is_healthy:
            for pin_id, future in list(self._pinned_store_futures.items()):
                self._pinned_store_futures.pop(pin_id, None)
                lease_until_ns = self._pinned_store_leases.pop(pin_id, 0)
                already_settled = _future_completed_on_server(future)
                cancelled_fn = getattr(future, "cancelled", None)
                locally_cancelled = callable(cancelled_fn) and cancelled_fn() is True
                if not already_settled and not locally_cancelled:
                    cancel = getattr(future, "cancel", None)
                    if callable(cancel) and cancel() is True:
                        locally_cancelled = True
                self._pending_degraded_pins[pin_id] = _PendingDegradedPin(
                    future=future,
                    lease_until_ns=0 if already_settled else lease_until_ns,
                    locally_cancelled=locally_cancelled,
                )
        else:
            for pin_id, future in list(self._pinned_store_futures.items()):
                try:
                    ended = future.query()
                except REQUEST_FAILURES:
                    ended = True
                if ended:
                    del self._pinned_store_futures[pin_id]
                    self._pinned_store_leases.pop(pin_id, None)
                    self._ended_pins.append(pin_id)

        for pin_id, pending_pin in list(self._pending_degraded_pins.items()):
            lease_expired = (
                pending_pin.lease_until_ns <= 0 or now_ns >= pending_pin.lease_until_ns
            )
            settled = not pending_pin.locally_cancelled and _future_completed_on_server(
                pending_pin.future
            )
            if lease_expired or settled:
                self._pending_degraded_pins.pop(pin_id, None)
                self._ended_pins.append(pin_id)

        ended_pins, self._ended_pins = self._ended_pins, []
        return ended_pins

    @_lmcache_nvtx_annotate
    def submit_retrieve_request(
        self,
        request_id: str,
        op: LoadStoreOp,
        event: _IpcEvent | None,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
    ) -> None:
        """
        Submit a KV cache retrieve request to LMCache

        When the server is unhealthy the request is not submitted: blocks
        and request IDs are flagged for vLLM recovery, and ``get_finished``
        still reports the dropped receive exactly once.

        Args:
            request_id: The ID of the request
            op: The LoadStoreOp describing the retrieve operation.
            event: The device event recorded after the current model inference
                step, or ``None`` for synchronous engine-driven transfer.
            cache_salt: Per-user isolation salt.
            request_configs: Optional LMCache request configs to include in
                the IPC key.

        Raises:
            RuntimeError: If the retrieve reaches the server while the KV
                caches are unregistered or before they are registered.
        """
        self._ensure_heartbeat_started()

        if not self.is_healthy:
            self.error_block_ids.update(self._load_error_block_ids(op))
            self._failed_request_ids.add(request_id)
            self._dropped_retrieves.add(request_id)
            return

        key = self._create_key(
            op.token_bytes,
            op.start,
            op.end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        )
        transfer_ctx = self._require_transfer_ctx("submitting retrieve requests")
        self._ensure_fence_state()
        with self._epoch_lock:
            epoch = self._registration_epoch
        lease_until_ns = (
            time.monotonic_ns() + int(self._transfer_lease_s * 1_000_000_000)
            if epoch > 0
            else 0
        )
        with rpc_context(
            reg_epoch=epoch,
            lease_until_ns=lease_until_ns,
            timeout_s=self._transfer_lease_s,
            wait_for_ready=False,
        ):
            future = transfer_ctx.submit_retrieve(
                request_id,
                key,
                self.kv_caches,
                self._block_ids_per_group(op),
                event,
                self.blocks_in_chunk,
                skip_first_n_tokens=op.skip_first_n_tokens,
            )
        self.retrieve_futures[request_id] = (future, self._load_error_block_ids(op))
        if lease_until_ns > 0:
            self._retrieve_leases[request_id] = lease_until_ns
        if event is not None:
            self.retrieve_events[request_id] = event

    @_lmcache_nvtx_annotate
    def batched_submit_store_requests(
        self,
        request_ids: list[str],
        ops: list[LoadStoreOp],
        event: _IpcEvent | None,
        cache_salts: list[str] | None = None,
        request_configs_list: list[dict[str, Any] | None] | None = None,
    ):
        """
        Submit a batched store request to LMCache

        Args:
            request_ids: The IDs of the requests
            ops: The LoadStoreOps describing the store operations. Should have
                the same length as request_ids
            event: The device event recorded after the current model inference
                step, or ``None`` for synchronous engine-driven transfer.
            cache_salts: Per-user isolation salts, one per request. If None,
                all requests use cache_salt="". The list length should be the same as
                request_ids.
            request_configs_list: Optional LMCache request configs, one per
                request.
        """
        if cache_salts is None:
            cache_salts = [""] * len(request_ids)
        if request_configs_list is None:
            request_configs_list = [None] * len(request_ids)
        if not (
            len(request_ids)
            == len(ops)
            == len(cache_salts)
            == len(request_configs_list)
        ):
            raise ValueError(
                "request_ids, ops, cache_salts, and request_configs_list "
                "must have the same length"
            )
        for request_id, op, salt, request_configs in zip(
            request_ids, ops, cache_salts, request_configs_list, strict=True
        ):
            self.submit_store_request(
                request_id,
                op,
                event,
                cache_salt=salt,
                request_configs=request_configs,
            )

    @_lmcache_nvtx_annotate
    def batched_submit_retrieve_requests(
        self,
        request_ids: list[str],
        ops: list[LoadStoreOp],
        event: _IpcEvent | None,
        cache_salts: list[str] | None = None,
        request_configs_list: list[dict[str, Any] | None] | None = None,
    ):
        """
        Submit a batched retrieve request to LMCache

        Args:
            request_ids: The IDs of the requests
            ops: The LoadStoreOps describing the retrieve operations. Should have
                the same length as request_ids
            event: The device event recorded after the current model inference
                step, or ``None`` for synchronous engine-driven transfer.
            cache_salts: Per-user isolation salts, one per request. If None,
                all requests use cache_salt="". The list length should be same as
                request_ids.
            request_configs_list: Optional LMCache request configs, one per
                request.
        """
        if cache_salts is None:
            cache_salts = [""] * len(request_ids)
        if request_configs_list is None:
            request_configs_list = [None] * len(request_ids)
        if not (
            len(request_ids)
            == len(ops)
            == len(cache_salts)
            == len(request_configs_list)
        ):
            raise ValueError(
                "request_ids, ops, cache_salts, and request_configs_list "
                "must have the same length"
            )
        for request_id, op, salt, request_configs in zip(
            request_ids, ops, cache_salts, request_configs_list, strict=True
        ):
            self.submit_retrieve_request(
                request_id,
                op,
                event,
                cache_salt=salt,
                request_configs=request_configs,
            )

    def _move_inflight_to_pending_degraded(self) -> None:
        """Cancel active futures and stage them behind their monotonic leases."""
        self._ensure_fence_state()
        for request_id, s_future in list(self.store_futures.items()):
            self.store_futures.pop(request_id, None)
            event = self.store_events.pop(request_id, None)
            lease_until_ns = self._store_leases.pop(request_id, 0)
            already_settled = _future_completed_on_server(s_future)
            cancelled_fn = getattr(s_future, "cancelled", None)
            locally_cancelled = callable(cancelled_fn) and cancelled_fn() is True
            if not already_settled and not locally_cancelled:
                cancel = getattr(s_future, "cancel", None)
                if callable(cancel) and cancel() is True:
                    locally_cancelled = True
            self._pending_degraded_stores[request_id] = _PendingDegradedStore(
                future=s_future,
                lease_until_ns=0 if already_settled else lease_until_ns,
                event=event,
                locally_cancelled=locally_cancelled,
            )

        for request_id, (r_future, r_block_ids) in list(self.retrieve_futures.items()):
            self.retrieve_futures.pop(request_id, None)
            event = self.retrieve_events.pop(request_id, None)
            lease_until_ns = self._retrieve_leases.pop(request_id, 0)
            already_settled = _future_completed_on_server(r_future)
            cancelled_fn = getattr(r_future, "cancelled", None)
            locally_cancelled = callable(cancelled_fn) and cancelled_fn() is True
            if not already_settled and not locally_cancelled:
                cancel = getattr(r_future, "cancel", None)
                if callable(cancel) and cancel() is True:
                    locally_cancelled = True
            self._pending_degraded_retrieves[request_id] = _PendingDegradedRetrieve(
                future=r_future,
                block_ids=r_block_ids,
                lease_until_ns=0 if already_settled else lease_until_ns,
                event=event,
                locally_cancelled=locally_cancelled,
            )

    def _drain_pending_degraded(self) -> tuple[set[str], set[str]]:
        """Release degraded transfers whose lease expired or server settled.

        Non-blocking: transfers whose monotonic lease has not yet expired and
        whose server completion is unconfirmed remain fenced in
        ``_pending_degraded_stores`` / ``_pending_degraded_retrieves`` until a
        later poll observes expiry or server settlement.
        """
        self._ensure_fence_state()
        now_ns = time.monotonic_ns()
        released_stores: set[str] = set()
        released_retrieves: set[str] = set()

        for request_id, pending_s in list(self._pending_degraded_stores.items()):
            lease_expired = (
                pending_s.lease_until_ns <= 0 or now_ns >= pending_s.lease_until_ns
            )
            settled = not pending_s.locally_cancelled and _future_completed_on_server(
                pending_s.future
            )
            if lease_expired or settled:
                self._pending_degraded_stores.pop(request_id, None)
                released_stores.add(request_id)

        for request_id, pending_r in list(self._pending_degraded_retrieves.items()):
            lease_expired = (
                pending_r.lease_until_ns <= 0 or now_ns >= pending_r.lease_until_ns
            )
            settled = not pending_r.locally_cancelled and _future_completed_on_server(
                pending_r.future
            )
            if lease_expired or settled:
                self._pending_degraded_retrieves.pop(request_id, None)
                released_retrieves.add(request_id)
                self.error_block_ids.update(pending_r.block_ids)
                self._failed_request_ids.add(request_id)

        return released_stores, released_retrieves

    def _process_finished_stores(
        self,
        finished_req_ids_from_lmcache: set[str],
        finished_req_ids_from_engine: set[str],
    ) -> set[str]:
        """Merge LMCache-side and engine-side finished store info."""
        self._ensure_fence_state()
        self.finished_stores.update(finished_req_ids_from_lmcache)
        ret_stores = set()
        for req_id in finished_req_ids_from_engine:
            if req_id in self._returned_finished:
                continue
            if (
                req_id in self.finished_stores
                or req_id in self.store_futures
                or req_id in self._pending_degraded_stores
            ):
                self.previously_finished.add(req_id)
            else:
                ret_stores.add(req_id)
        ret_stores.update(self._update_and_get_finished_store())
        self._returned_finished.update(ret_stores)
        return ret_stores

    @_lmcache_nvtx_annotate
    def get_finished(
        self, finished_req_ids_from_engine: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Check and get the finished store and retrieve requests.

        Args:
            finished_req_ids_from_engine: the set of request ids that are
                reported as finished from the vLLM engine side.

        Returns:
            A tuple of two sets:
            - The first set contains the finished store request ids. The returned
                store request ids MUST be seen before in the
                `finished_req_ids_from_engine`.
            - The second set contains the finished retrieve request ids,
                including retrieves dropped at submit time while unhealthy
                (reported exactly once; blocks already in error_block_ids).

        Notes:
            When enabling async scheduling in vLLM, the same request ID may appear
            multiple times in `finished_req_ids_from_engine`. The adapter should
            take care of deduplicating the request IDs and only return the request
            IDs that have not been returned before.
        """
        if self.dispatcher is not None:
            dispatch(
                self.dispatcher,
                "reclaim",
                finished_req_ids=finished_req_ids_from_engine,
            )

        # If unhealthy, cancel in-flight RPCs and enforce the non-blocking
        # monotonic lease fence before releasing GPU blocks back to vLLM.
        if not self.is_healthy:
            self._move_inflight_to_pending_degraded()
            finished_stores, finished_retrieves = self._drain_pending_degraded()

            # Retrieves dropped at submit time still must be reported,
            # exactly once, or async loads hang in WAITING_FOR_REMOTE_KVS.
            # Swap-drain (not update-then-clear): a concurrent
            # submit_retrieve_request add lands in the old set (reported now)
            # or the fresh set (reported next call), never lost.
            dropped = self._dropped_retrieves
            self._dropped_retrieves = set()
            finished_retrieves.update(dropped)

            ret_stores = self._process_finished_stores(
                finished_stores, finished_req_ids_from_engine
            )
            # A request may have a pending retrieve AND appear in
            # finished_req_ids_from_engine (it ran without loading KV after
            # the server died).  The scheduler processes finished_recving
            # first and deletes the request, so we must not also report it
            # in finished_sending.
            ret_stores -= finished_retrieves
            return ret_stores, finished_retrieves

        degraded_stores, degraded_retrieves = self._drain_pending_degraded()
        finished_stores = set()
        finished_retrieves = set()
        for request_id, s_future in self.store_futures.items():
            done, s_result = _poll_transfer(request_id, s_future)
            if not done:
                continue

            finished_stores.add(request_id)

            if not s_result:
                logger.error(
                    "Something went wrong when processing the "
                    "store request for request_id=%s",
                    request_id,
                )

        for request_id, (r_future, r_block_ids) in self.retrieve_futures.items():
            done, r_result = _poll_transfer(request_id, r_future)
            if not done:
                continue

            finished_retrieves.add(request_id)

            if not r_result:
                self.error_block_ids.update(r_block_ids)
                self._failed_request_ids.add(request_id)
                logger.error(
                    "Something went wrong when processing the "
                    "retrieve request for request_id=%s, result=%s",
                    request_id,
                    r_result,
                )

        # Remove the finished requests from the tracking dicts
        for request_id in finished_stores:
            self.store_futures.pop(request_id, None)
            self.store_events.pop(request_id, None)
            self._store_leases.pop(request_id, None)
        for request_id in finished_retrieves:
            self.retrieve_futures.pop(request_id, None)
            self.retrieve_events.pop(request_id, None)
            self._retrieve_leases.pop(request_id, None)

        finished_stores.update(degraded_stores - self.store_futures.keys())
        finished_retrieves.update(degraded_retrieves)

        # Retrieves dropped while unhealthy still must be reported,
        # exactly once, or async loads hang in WAITING_FOR_REMOTE_KVS.
        # Swap-drain so a concurrent submit_retrieve_request add is never lost.
        dropped = self._dropped_retrieves
        self._dropped_retrieves = set()
        finished_retrieves.update(dropped)

        # Update the internal states
        ret_stores = self._process_finished_stores(
            finished_stores, finished_req_ids_from_engine
        )
        ret_stores -= degraded_retrieves

        # the invocation of `get_finished` means that
        # these requests' KV caches are already fully stored.
        # or the requests normally ends without any store.
        if ret_stores:
            self.request_telemetry.on_request_store_finished(
                request_ids_set=ret_stores,
                model_name=self.model_name,
                world_size=self.world_size,
                kv_rank=self.worker_id,
            )

        return ret_stores, finished_retrieves

    # TODO(chunxiaozheng): There are some duplicated codes
    #  with `get_finished`, optimize it later.
    @_lmcache_nvtx_annotate
    def get_finished_with_lazy_offload(
        self,
    ) -> tuple[set[str] | None, set[str] | None]:
        """
        Check and get the finished store and retrieve requests in lazy offload mode.

        Returns:
            A tuple of two sets:
            - The first set contains the finished store request ids.
                In lazy offload mode, return None directly.
            - The second set contains the finished retrieve request ids,
                including retrieves dropped at submit time while unhealthy
                (reported exactly once; blocks already in error_block_ids).
        """
        if not self.lazy_offload:
            raise ValueError(
                "get_finished_with_lazy_offload is only available in lazy offload mode"
            )

        if self.dispatcher is not None:
            dispatch(self.dispatcher, "reclaim")

        # If unhealthy, cancel in-flight RPCs and enforce the non-blocking
        # monotonic lease fence before releasing GPU blocks back to vLLM.
        if not self.is_healthy:
            self._move_inflight_to_pending_degraded()
            finished_stores, finished_retrieves = self._drain_pending_degraded()

            # Retrieves dropped at submit time still must be reported,
            # exactly once, or async loads hang in WAITING_FOR_REMOTE_KVS.
            # Swap-drain (not update-then-clear): a concurrent
            # submit_retrieve_request add lands in the old set (reported now)
            # or the fresh set (reported next call), never lost.
            dropped = self._dropped_retrieves
            self._dropped_retrieves = set()
            finished_retrieves.update(dropped)

            for req_id in finished_stores:
                self._completed_store_requests[req_id] = 1
                # The drained future's outcome is unknown; the data cannot
                # be assumed stored.
                self._failed_store_requests.add(req_id)
            return None, finished_retrieves

        degraded_stores, degraded_retrieves = self._drain_pending_degraded()
        for req_id in degraded_stores:
            self._completed_store_requests[req_id] = 1
            self._failed_store_requests.add(req_id)

        finished_stores = set()
        finished_retrieves = set()
        for request_id, s_future in self.store_futures.items():
            done, s_result = _poll_transfer(request_id, s_future)
            if not done:
                continue

            finished_stores.add(request_id)

            if not s_result:
                logger.error(
                    "Something went wrong when processing the "
                    "store request for request_id=%s",
                    request_id,
                )
                self._failed_store_requests.add(request_id)

        for request_id, (r_future, r_block_ids) in self.retrieve_futures.items():
            done, r_result = _poll_transfer(request_id, r_future)
            if not done:
                continue

            finished_retrieves.add(request_id)

            if not r_result:
                self.error_block_ids.update(r_block_ids)
                self._failed_request_ids.add(request_id)
                logger.error(
                    "Something went wrong when processing the "
                    "retrieve request for request_id=%s, result=%s",
                    request_id,
                    r_result,
                )

        # Remove the finished requests from the tracking dicts
        for request_id in finished_stores:
            self.store_futures.pop(request_id, None)
            self.store_events.pop(request_id, None)
            self._store_leases.pop(request_id, None)
        for request_id in finished_retrieves:
            self.retrieve_futures.pop(request_id, None)
            self.retrieve_events.pop(request_id, None)
            self._retrieve_leases.pop(request_id, None)

        finished_retrieves.update(degraded_retrieves)

        # Retrieves dropped while unhealthy still must be reported,
        # exactly once, or async loads hang in WAITING_FOR_REMOTE_KVS. No
        # finished_sending dedup is needed (unlike the unhealthy branch): a
        # dropped retrieve's request is parked in WAITING_FOR_REMOTE_KVS until
        # this report, so it cannot also be engine-finished in the same call.
        # Swap-drain so a concurrent submit_retrieve_request add is never lost.
        dropped = self._dropped_retrieves
        self._dropped_retrieves = set()
        finished_retrieves.update(dropped)

        # the invocation of `get_finished` means that
        # these requests' KV caches are already fully stored.
        # or the requests normally ends without any store.
        if finished_stores:
            self.request_telemetry.on_request_store_finished(
                request_ids_set=finished_stores,
                model_name=self.model_name,
                world_size=self.world_size,
                kv_rank=self.worker_id,
            )

        for req_id in finished_stores:
            self._completed_store_requests[req_id] = 1
        return None, finished_retrieves

    def get_completed_store_requests(self) -> dict[str, int] | None:
        """Return completed store requests since the last call."""
        if not self._completed_store_requests:
            return None
        completed_store_requests = self._completed_store_requests
        self._completed_store_requests = {}
        return completed_store_requests

    def get_failed_store_requests(self) -> set[str] | None:
        """Return the requests whose store failed since the last call.

        A failed store still produces its completion receipt (via
        :meth:`get_completed_store_requests`); this set is the additional
        integrity signal telling the scheduler to break the requests'
        stored-prefix chains.

        Returns:
            The request ids that failed, or None when none did. The set is
            cleared by the call, so each failure is reported once.
        """
        if not self._failed_store_requests:
            return None
        failed_store_requests = self._failed_store_requests
        self._failed_store_requests = set()
        return failed_store_requests

    def num_blocks_per_chunk(self) -> int:
        """
        Returns:
            The number of vllm blocks in a LMCache data chunk
        """
        return self.blocks_in_chunk

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Drain failed receive blocks for single-group or legacy recovery.

        Returns:
            Failed block IDs since the last drain. Also discards the equivalent
            request-ID report; call only one of the two error getters per poll.
        """
        errors = self.error_block_ids.copy()
        self.error_block_ids.clear()
        self._failed_request_ids.clear()
        return errors

    def get_failed_request_ids(self) -> set[str]:
        """Drain failed receives for request-level recovery after polling.

        Returns:
            Failed request IDs, also reported as completed receives by
            ``get_finished`` or ``get_finished_with_lazy_offload``. Discards
            the equivalent block-ID report, which multi-group vLLM rejects.
        """
        errors = self._failed_request_ids
        self._failed_request_ids = set()
        self.error_block_ids.clear()
        return errors

    def handle_preemptions(self, need_flush_before_forward: bool) -> None:
        """Handle worker-side preemption hints from connector metadata.

        When ``need_flush_before_forward`` is true, synchronize deferred
        engine-driven gather work before the next forward pass can overwrite
        paged KV blocks.

        Args:
            need_flush_before_forward: When True, flush in-flight gather
                operations on the transfer context. When False, this is a no-op.
        """
        if not need_flush_before_forward:
            return
        # Preempted requests restart from scratch, so drop their query tables.
        if self.dispatcher is not None:
            dispatch(self.dispatcher, "handle_preemptions")
        transfer_ctx = self.transfer_ctx
        if not self.is_healthy or transfer_ctx is None:
            return
        transfer_ctx.flush_inflight_stores()
        # Force device sync here, compare to preemption, perf panelty is trivial
        torch_dev.synchronize()

    def shutdown(self) -> None:
        """
        Shutdown the LMCache MP worker adapter.

        Stops the heartbeat (if started) before UNREGISTER: no new ping
        on the closing request client, and a straggler in-flight cycle cannot
        re-register or flip the health event after unregistration.
        """
        with self._transfer_ctx_lock:
            self._shutdown_started = True
        with self._heartbeat_lock:
            if self._heartbeat is not None:
                self._heartbeat.stop()

        if self.transfer_ctx is not None:
            logger.info("Unregistering kv caches")
            try:
                future = self.transfer_ctx.unregister()
                if future is not None:
                    future.result(timeout=self._mq_timeout)
            except REQUEST_FAILURES as exc:
                logger.warning(
                    "Unregistering from the LMCache server failed: %s. "
                    "Proceeding with shutdown.",
                    exc,
                )

        if self.dispatcher is not None:
            dispatch(self.dispatcher, "shutdown")

        if self.transfer_ctx is not None:
            self.transfer_ctx.close()
            self.transfer_ctx = None

        self.req_client.close()
        self.request_telemetry.close()

    # Helper functions
    def _require_transfer_ctx(self, action: str) -> TransferContext:
        """Return the published transfer context.

        Args:
            action: What the caller is about to do, for the error message.

        Returns:
            The transfer context of the current registration.

        Raises:
            RuntimeError: If the KV caches are unregistered or were never
                registered.
        """
        transfer_ctx = self.transfer_ctx
        if transfer_ctx is not None:
            return transfer_ctx
        if self._kv_caches_released:
            raise RuntimeError(
                f"KV caches are unregistered. Call restore_kv_caches() before {action}."
            )
        raise RuntimeError(
            f"KV caches are not registered. Call register_kv_caches() before {action}."
        )

    def _wait_for_inflight_transfers(self) -> None:
        """Wait until the server is done with the KV caches for every
        submitted store and retrieve, up to ``mq_timeout`` in total.

        Note:
            The futures stay tracked, so ``get_finished`` still reports every
            request. A failed transfer counts as done. One still running at
            the deadline is logged.
        """
        self._ensure_fence_state()
        futures = [
            *self.store_futures.values(),
            *(future for future, _block_ids in self.retrieve_futures.values()),
        ]
        deadline = time.monotonic() + self._mq_timeout
        for future in futures:
            try:
                done = future.wait(timeout=max(0.0, deadline - time.monotonic()))
            except REQUEST_FAILURES:
                # Not logged here: polling the request in get_finished reports
                # the failure once.
                continue
            if not done:
                logger.warning(
                    "A transfer was still in flight after %.1fs. The server "
                    "may still touch the KV caches",
                    self._mq_timeout,
                )
                return
        pending_leases = [
            lease_ns
            for lease_ns in (
                *(e.lease_until_ns for e in self._pending_degraded_stores.values()),
                *(e.lease_until_ns for e in self._pending_degraded_retrieves.values()),
                *(e.lease_until_ns for e in self._pending_degraded_pins.values()),
            )
            if lease_ns > 0
        ]
        if pending_leases:
            max_lease_ns = max(pending_leases)
            remaining_lease_s = (max_lease_ns - time.monotonic_ns()) / 1_000_000_000
            budget_s = max(0.0, deadline - time.monotonic())
            if remaining_lease_s > 0:
                time.sleep(min(remaining_lease_s, budget_s))

    def _update_and_get_finished_store(
        self,
    ) -> set[str]:
        """Converge the internal states about finished stores
        and returns the 'safe finished store request ids' back
        """
        self._ensure_fence_state()
        safe_finished_s = (
            self.finished_stores.intersection(self.previously_finished)
            - self._pending_degraded_stores.keys()
        )
        self.finished_stores.difference_update(safe_finished_s)
        self.previously_finished.difference_update(safe_finished_s)

        return safe_finished_s

    def _create_key(
        self,
        token_bytes: bytes,
        start: int,
        end: int,
        request_id: str,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
    ) -> IPCCacheServerKey:
        """Convert packed token IDs to an IPC cache engine key.

        Args:
            token_bytes: The packed token IDs.
            start: Start token index.
            end: End token index.
            request_id: The request ID.
            cache_salt: Per-user isolation salt.
            request_configs: Optional LMCache request configs to include in
                the IPC key.

        Returns:
            IPCCacheServerKey: The constructed key.
        """
        return IPCCacheServerKey(
            model_name=self.model_name,
            world_size=self.world_size,
            worker_id=self.worker_id,
            token_bytes=token_bytes,
            start=start,
            end=end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        )

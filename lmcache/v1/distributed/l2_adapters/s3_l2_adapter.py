# SPDX-License-Identifier: Apache-2.0
"""
S3 L2 adapter using the AWS CRT Python bindings.

Wraps the same awscrt.s3 client used by the non-MP ``S3Connector`` but
exposes the poll-driven ``L2AdapterInterface`` contract instead of the
async/await ``RemoteConnector`` one.

Pattern follows ``FSL2Adapter`` (asyncio loop on a daemon thread + 3
eventfds) and adds refcount-based locking + capacity tracking for
eviction, modelled on ``NativeConnectorL2Adapter``.
"""

# Future
from __future__ import annotations

# Standard
from collections import defaultdict
from typing import TYPE_CHECKING, Optional
from urllib.parse import quote as url_quote
from urllib.parse import urlencode
import asyncio
import ctypes
import threading
import time
import uuid
import xml.etree.ElementTree as ET

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.memory_management import MemoryObj

# Third Party
from awscrt import auth, io, s3
from awscrt.http import HttpHeaders, HttpRequest
from awscrt.io import ClientTlsContext, TlsConnectionOptions, TlsContextOptions

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    KeyEntry,
    KeyListPage,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.key_codec import decode_storage_key, encode_storage_key
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers (lifted from s3_connector.py / native_connector_l2_adapter.py)
# ---------------------------------------------------------------------------


def _string_to_object_key(name: str) -> ObjectKey:
    """Recover an ObjectKey from its L2 storage name."""
    return decode_storage_key(name)


# Shared-bucket lookup leases live under this prefix so they cannot
# collide with encoded ObjectKey names, which never start with ``.``.
_SHARED_LOCK_PREFIX = ".lmcache-lock/"
# Lookup-to-load is normally short. The TTL only matters when a holder
# crashes without unlocking; eviction treats an expired lease as absent.
_SHARED_LOCK_TTL_S = 300.0


def _shared_lock_prefix_for(key_str: str) -> str:
    """Return the listing prefix for every holder lease of ``key_str``."""
    return f"{_SHARED_LOCK_PREFIX}{key_str}/"


def _shared_lock_object_name(key_str: str, holder_id: str) -> str:
    """Return this holder's lease object name for ``key_str``."""
    return f"{_shared_lock_prefix_for(key_str)}{holder_id}"


def _parse_lock_expiry(body: bytes) -> float | None:
    """Parse a lease body written as an ASCII unix timestamp.

    Args:
        body: Raw lease object bytes.

    Returns:
        The expiry timestamp, or ``None`` when the body is not a timestamp.
    """
    try:
        return float(body.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError):
        return None


def _strip_xml_namespace(root: ET.Element) -> None:
    """Drop the default XML namespace so unprefixed finds work."""
    for elem in root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]


def _parse_list_object_names_xml(
    body: bytes,
) -> tuple[list[str], Optional[str]]:
    """Parse a ListObjectsV2 XML response into raw object names.

    Args:
        body: Response body bytes.

    Returns:
        ``(names, next_token)``. ``next_token`` is ``None`` when the
        listing is not truncated.

    Raises:
        ValueError: the response body is not valid XML.
    """
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError(f"malformed ListObjectsV2 XML: {exc}") from None

    _strip_xml_namespace(root)
    names: list[str] = []
    for contents in root.findall("Contents"):
        key_elem = contents.find("Key")
        if key_elem is None or key_elem.text is None:
            continue
        names.append(key_elem.text)

    next_token_elem = root.find("NextContinuationToken")
    next_token = (
        next_token_elem.text
        if next_token_elem is not None and next_token_elem.text
        else None
    )
    return names, next_token


def _parse_list_response_xml(
    body: bytes,
) -> tuple[list[tuple[ObjectKey, int]], Optional[str]]:
    """Parse a ListObjectsV2 XML response into ``(entries, next_token)``.

    Entries this adapter can't parse (foreign objects in the bucket)
    are skipped silently. ``next_token`` is ``None`` when the listing
    is not truncated.

    Raises:
        ValueError: the response body is not valid XML.
    """
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError(f"malformed ListObjectsV2 XML: {exc}") from None

    # Strip the default XML namespace so ``findall("Contents")`` works.
    # The tree is local to this function — do not cache or return it.
    _strip_xml_namespace(root)

    entries: list[tuple[ObjectKey, int]] = []
    for contents in root.findall("Contents"):
        key_elem = contents.find("Key")
        size_elem = contents.find("Size")
        if key_elem is None or key_elem.text is None:
            continue
        if key_elem.text.startswith(_SHARED_LOCK_PREFIX):
            continue
        try:
            obj_key = _string_to_object_key(key_elem.text)
        except ValueError as exc:
            logger.debug(
                "Skipping unparsable S3 object %r in listing: %s", key_elem.text, exc
            )
            continue
        size = 0
        if size_elem is not None and size_elem.text is not None:
            try:
                size = int(size_elem.text)
            except ValueError:
                pass
        entries.append((obj_key, size))

    next_token_elem = root.find("NextContinuationToken")
    next_token = (
        next_token_elem.text
        if next_token_elem is not None and next_token_elem.text
        else None
    )
    return entries, next_token


def _object_key_to_string(key: ObjectKey) -> str:
    """Return the shared L2 storage key."""
    return encode_storage_key(key)


def _format_safe_path(key_str: str) -> str:
    """URL-encode the object name to form a safe HTTP path."""
    return "/" + url_quote(key_str)


def _make_credentials_provider(
    config: "S3L2AdapterConfig",
) -> auth.AwsCredentialsProvider:
    """Build an awscrt credentials provider for the S3 L2 adapter.

    Resolution:

    1. Static keys from ``config.aws_access_key_id`` /
       ``config.aws_secret_access_key`` when both are set.
    2. Otherwise, delegate to ``boto3``. ``botocore``'s default chain
       covers env vars, shared profile, container credentials
       (``AWS_CONTAINER_CREDENTIALS_FULL_URI`` /
       ``AWS_CONTAINER_CREDENTIALS_RELATIVE_URI``), web-identity
       (``AWS_WEB_IDENTITY_TOKEN_FILE`` / ``AWS_ROLE_ARN``), and IMDS
       uniformly, including HTTPS endpoints that the awscrt Python
       binding's default chain cannot reach. The resolved
       ``RefreshableCredentials`` are republished to awscrt via
       ``new_delegate``; every sign call invokes
       ``get_frozen_credentials()`` so rotating short-lived OIDC
       credentials refresh before expiry.

    Args:
        config: S3 L2 adapter configuration.

    Returns:
        An ``AwsCredentialsProvider`` ready to attach to ``S3Request``.

    Raises:
        ImportError: ``boto3`` is required but not installed.
        RuntimeError: ``boto3`` returned no resolvable credentials.
    """
    if config.aws_access_key_id and config.aws_secret_access_key:
        logger.info("S3L2Adapter using explicit AWS credentials")
        return auth.AwsCredentialsProvider.new_static(
            config.aws_access_key_id,
            config.aws_secret_access_key,
        )

    logger.info("S3L2Adapter resolving AWS credentials via boto3 delegate")
    try:
        # Third Party
        import boto3
    except ImportError as e:
        raise ImportError(
            "S3L2Adapter requires boto3 to resolve credentials when "
            "aws_access_key_id / aws_secret_access_key are not set. "
            "Install boto3 or provide static credentials in the adapter "
            "config."
        ) from e

    boto_creds = boto3.Session().get_credentials()
    if boto_creds is None:
        raise RuntimeError("S3L2Adapter: boto3 found no credentials in the environment")

    def fetch() -> auth.AwsCredentials:
        frozen = boto_creds.get_frozen_credentials()
        return auth.AwsCredentials(
            frozen.access_key,
            frozen.secret_key,
            frozen.token,
        )

    return auth.AwsCredentialsProvider.new_delegate(fetch)


class MemoryViewStream:
    """Zero-copy stream adapter over a ``memoryview``-like object."""

    def __init__(self, mv):
        self.mv = memoryview(mv).cast("B")
        self.offset = 0

    def read(self, size=None):
        if size is None:
            size = len(self.mv) - self.offset
        if size < 0:
            size = 0
        end = min(self.offset + size, len(self.mv))
        result = self.mv[self.offset : end]
        self.offset = end
        return result

    def seek(self, offset, whence=0):
        if whence == 0:
            self.offset = offset
        elif whence == 1:
            self.offset += offset
        elif whence == 2:
            self.offset = len(self.mv) + offset
        return self.offset

    def tell(self):
        return self.offset

    def __len__(self):
        return len(self.mv)


def _is_connection_error(error_msg: str) -> bool:
    return (
        "CONNECTION_REFUSED" in error_msg
        or "SOCKET" in error_msg
        or "DNS" in error_msg
        or "TIMEOUT" in error_msg
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class S3L2AdapterConfig(L2AdapterConfigBase):
    """Config for the S3 L2 adapter.

    Fields:
    - s3_endpoint (str, required): bucket URL using **virtual-hosted**
      style; accepts either ``"s3://<bucket>.<host>"`` or the bare
      ``"<bucket>.<host>"`` form. The bucket name must be part of the
      host because requests are signed and routed against this Host
      header (path-style addressing is not supported).
    - s3_region (str, required): AWS region used for SigV4.
    - s3_num_io_threads (int): CRT IO threads.
    - s3_prefer_http2 (bool): ALPN negotiate to HTTP/2.
    - s3_enable_s3express (bool): enable S3 Express signing.
    - disable_tls (bool): bypass TLS on the bucket data plane (for
      S3-compatible HTTP endpoints). Does not affect the credentials
      resolver, which may still issue HTTPS calls.
    - aws_access_key_id / aws_secret_access_key (str): optional static
      credentials. When unset, credentials are resolved through boto3
      (env vars, profile, container, web-identity, IMDS).
    - max_capacity_gb (float): aggregate capacity used by
      ``get_usage()``; ``0`` disables aggregate eviction
      (``usage_fraction == -1.0``).
    - shared (bool, default false): when true, ``lookup_and_lock``
      publishes a bucket lease so another server's ``delete`` cannot
      remove a key this adapter still holds locked.
    """

    def __init__(
        self,
        s3_endpoint: str,
        s3_region: str,
        s3_num_io_threads: int = 64,
        s3_prefer_http2: bool = True,
        s3_enable_s3express: bool = False,
        disable_tls: bool = False,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        max_capacity_gb: float = 0.0,
    ):
        self.s3_endpoint = s3_endpoint
        self.s3_region = s3_region
        self.s3_num_io_threads = s3_num_io_threads
        self.s3_prefer_http2 = s3_prefer_http2
        self.s3_enable_s3express = s3_enable_s3express
        self.disable_tls = disable_tls
        self.aws_access_key_id = aws_access_key_id
        self.aws_secret_access_key = aws_secret_access_key
        self.max_capacity_gb = max_capacity_gb

    @classmethod
    def from_dict(cls, d: dict) -> "S3L2AdapterConfig":
        endpoint = d.get("s3_endpoint")
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError("s3_endpoint must be a non-empty string")
        region = d.get("s3_region")
        if not isinstance(region, str) or not region:
            raise ValueError("s3_region must be a non-empty string")

        def _int(key, default):
            v = d.get(key, default)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"{key} must be a positive integer")
            return v

        def _bool(key, default):
            v = d.get(key, default)
            if not isinstance(v, bool):
                raise ValueError(f"{key} must be a boolean")
            return v

        def _opt_str(key):
            v = d.get(key, None)
            if v is None:
                return None
            if not isinstance(v, str):
                raise ValueError(f"{key} must be a string")
            return v

        max_cap = d.get("max_capacity_gb", 0.0)
        if not isinstance(max_cap, (int, float)) or isinstance(max_cap, bool):
            raise ValueError("max_capacity_gb must be a number")

        cfg = cls(
            s3_endpoint=endpoint,
            s3_region=region,
            s3_num_io_threads=_int("s3_num_io_threads", 64),
            s3_prefer_http2=_bool("s3_prefer_http2", True),
            s3_enable_s3express=_bool("s3_enable_s3express", False),
            disable_tls=_bool("disable_tls", False),
            aws_access_key_id=_opt_str("aws_access_key_id"),
            aws_secret_access_key=_opt_str("aws_secret_access_key"),
            max_capacity_gb=float(max_cap),
        )
        cfg.eviction_config = cls._parse_eviction_config(d)
        return cfg

    @classmethod
    def help(cls) -> str:
        return (
            "S3 L2 adapter config fields:\n"
            "- s3_endpoint (str, required): virtual-hosted bucket URL "
            "('s3://<bucket>.<host>' or '<bucket>.<host>')\n"
            "- s3_region (str, required): AWS region for SigV4\n"
            "- s3_num_io_threads (int): CRT IO threads (default 64)\n"
            "- s3_prefer_http2 (bool): try HTTP/2 via ALPN (default true)\n"
            "- s3_enable_s3express (bool): S3 Express signing (default false)\n"
            "- disable_tls (bool): bypass TLS on the bucket data plane\n"
            "- aws_access_key_id / aws_secret_access_key (str): static creds; "
            "when unset, boto3 resolves credentials\n"
            "- max_capacity_gb (float): capacity for get_usage (0 = disabled)\n"
            "- eviction (dict): optional, see L2AdapterConfigBase"
        )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class S3L2Adapter(L2AdapterInterface):
    """S3-backed L2 adapter.

    Concurrency model: one asyncio event loop on a dedicated daemon
    thread. Each ``submit_*`` schedules a coroutine via
    ``run_coroutine_threadsafe``; that coroutine launches parallel
    ``s3.S3Request`` handles, awaits them with ``asyncio.gather``, and
    signals the corresponding eventfd when done.

    Locking: client-side refcount in ``_locked_keys``. ``delete()``
    skips any key whose refcount is > 0 — prevents evicting a key that
    a concurrent load is about to read. When ``config.shared`` is true,
    a successful lookup also writes a per-holder lease object under
    ``.lmcache-lock/`` so ``delete()`` on another adapter sharing the
    bucket skips the key until every lease is released or expires.

    Circuit breaker: after ``max_connection_failures`` consecutive
    connection-class errors, ``connection_disabled`` is set; all
    subsequent submits short-circuit and record failure without
    touching S3.

    Load sizes: a key counts as loaded only when the object delivered
    exactly ``obj.get_size()`` bytes. A GET body that would run past the
    destination is refused before the copy, and a shorter object is a
    miss, as in the valkey and fs adapters. The object on S3 is left
    alone; the adapter only forgets its cached size for that key.
    """

    max_connection_failures = 3

    def __init__(self, config: S3L2AdapterConfig):
        super().__init__(max_capacity_bytes=int(config.max_capacity_gb * (1024**3)))
        self._config = config

        endpoint = config.s3_endpoint
        if endpoint.startswith("s3://"):
            endpoint = endpoint[len("s3://") :]
        self._endpoint = endpoint
        self._region = config.s3_region
        self._enable_s3express = config.s3_enable_s3express

        # awscrt client setup (mirrors s3_connector.py:103-153)
        event_loop_group = io.EventLoopGroup(config.s3_num_io_threads)
        host_resolver = io.DefaultHostResolver(event_loop_group)
        client_bootstrap = io.ClientBootstrap(event_loop_group, host_resolver)

        self._credentials_provider = _make_credentials_provider(config)

        tls_opts = None
        if config.s3_prefer_http2:
            tls_ctx = ClientTlsContext(TlsContextOptions())
            tls_opts = TlsConnectionOptions(tls_ctx)
            try:
                tls_opts.set_alpn_list(["h2", "http/1.1"])
            except Exception:
                tls_opts = None

        signing_config = None
        if self._enable_s3express:
            signing_config = auth.AwsSigningConfig(
                algorithm=auth.AwsSigningAlgorithm.V4_S3EXPRESS,
                region=self._region,
                service="s3",
                credentials_provider=self._credentials_provider,
            )

        tls_mode = (
            s3.S3RequestTlsMode.DISABLED
            if config.disable_tls
            else s3.S3RequestTlsMode.ENABLED
        )
        logger.info("Initializing S3 client for S3L2Adapter")
        self._s3_client = s3.S3Client(
            bootstrap=client_bootstrap,
            region=self._region,
            enable_s3express=self._enable_s3express,
            tls_connection_options=tls_opts,
            tls_mode=tls_mode,
            signing_config=signing_config,
        )

        # 3 distinct cross-platform notifiers for the L2 interface.
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        self._next_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookup_tasks: dict[L2TaskId, Bitmap] = {}
        self._completed_load_tasks: dict[L2TaskId, Bitmap] = {}

        # Refcounted locks (like NativeConnectorL2Adapter).
        self._locked_keys: dict[ObjectKey, int] = defaultdict(int)
        # Unique per adapter instance so two servers sharing a bucket
        # write distinct lease objects for the same key.
        self._lock_holder_id = uuid.uuid4().hex
        self._shared_locks = bool(config.shared)

        # Per-key size map — retained so ``delete`` can recover each
        # key's stored size and pass it to ``_notify_keys_deleted``.
        # Aggregate byte accounting lives in the base class via
        # ``_notify_keys_stored``/``_notify_keys_deleted``; we do not
        # maintain a parallel total here.
        self._key_sizes: dict[ObjectKey, int] = {}

        # Cached HEAD-verified object sizes (keyed by S3 object name).
        self._object_size_cache: dict[str, int] = {}

        # Circuit breaker state.
        self._connection_failures = 0
        self._connection_disabled = False

        self._lock = threading.Lock()

        # Background asyncio event loop.
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._run_event_loop,
            daemon=True,
            name="s3-l2-adapter-loop",
        )
        self._loop_thread.start()

        self._closed = False

        logger.info(
            "Initialized S3L2Adapter (endpoint=%s region=%s "
            "http2=%s s3express=%s tls=%s max_capacity_gb=%.2f)",
            self._endpoint,
            self._region,
            config.s3_prefer_http2,
            self._enable_s3express,
            not config.disable_tls,
            config.max_capacity_gb,
        )

    # ------------------------------------------------------------------
    # Event Fd Interface
    # ------------------------------------------------------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # ------------------------------------------------------------------
    # Store Interface
    # ------------------------------------------------------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            if self._connection_disabled:
                self._completed_store_tasks[task_id] = L2StoreResult(False, 0)
                disabled = True
            else:
                disabled = False

        if disabled:
            self._store_efd.notify()
            return task_id

        asyncio.run_coroutine_threadsafe(
            self._execute_store(list(keys), list(objects), task_id),
            self._loop,
        )
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            completed = self._completed_store_tasks
            self._completed_store_tasks = {}
        return completed

    # ------------------------------------------------------------------
    # Lookup and Lock Interface
    # ------------------------------------------------------------------

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            if self._connection_disabled:
                self._completed_lookup_tasks[task_id] = Bitmap(len(keys))
                disabled = True
            else:
                disabled = False

        if disabled:
            self._lookup_efd.notify()
            return task_id

        asyncio.run_coroutine_threadsafe(
            self._execute_lookup(list(keys), task_id),
            self._loop,
        )
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Optional[Bitmap]:
        with self._lock:
            return self._completed_lookup_tasks.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        released: list[ObjectKey] = []
        with self._lock:
            for key in keys:
                if key not in self._locked_keys:
                    continue
                if self._locked_keys[key] <= 1:
                    del self._locked_keys[key]
                    released.append(key)
                else:
                    self._locked_keys[key] -= 1
        if self._shared_locks and released and not self._closed:
            asyncio.run_coroutine_threadsafe(
                self._release_shared_locks(released),
                self._loop,
            )

    # ------------------------------------------------------------------
    # Load Interface
    # ------------------------------------------------------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            if self._connection_disabled:
                self._completed_load_tasks[task_id] = Bitmap(len(keys))
                disabled = True
            else:
                disabled = False

        if disabled:
            self._load_efd.notify()
            return task_id

        asyncio.run_coroutine_threadsafe(
            self._execute_load(list(keys), list(objects), task_id),
            self._loop,
        )
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Optional[Bitmap]:
        with self._lock:
            return self._completed_load_tasks.pop(task_id, None)

    # ------------------------------------------------------------------
    # Eviction Interface
    # ------------------------------------------------------------------

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete ``keys`` from the bucket, skipping any that are locked.

        A key is skipped when this adapter still holds a local lookup
        lock, and, when ``config.shared`` is true, when any adapter
        sharing the bucket holds a live lookup lease for that key.

        Args:
            keys: Object keys to delete. Unknown keys are ignored.
        """
        if not keys:
            return

        # Filter out locked keys — they're being read right now.
        with self._lock:
            if self._connection_disabled:
                return
            deletable = [k for k in keys if self._locked_keys.get(k, 0) == 0]

        if not deletable:
            return

        if self._shared_locks:
            lock_fut = asyncio.run_coroutine_threadsafe(
                self._drop_remotely_locked_keys(deletable),
                self._loop,
            )
            try:
                deletable = lock_fut.result(timeout=30.0)
            except Exception:
                # If lease state cannot be read, skip the delete rather
                # than risk removing a key another server still holds.
                logger.exception(
                    "S3L2Adapter shared-lock check failed; skipping delete"
                )
                return
            if not deletable:
                return

        fut = asyncio.run_coroutine_threadsafe(
            self._execute_delete(deletable),
            self._loop,
        )
        try:
            deleted_keys, deleted_sizes = fut.result(timeout=30.0)
        except Exception as e:
            logger.warning("S3L2Adapter delete failed: %s", e)
            return

        if deleted_keys:
            self._notify_keys_deleted(deleted_keys, deleted_sizes)

    # ``get_usage()`` is inherited from ``L2AdapterInterface``. The base
    # class maintains the aggregate and per-``cache_salt`` byte totals
    # via ``_notify_keys_stored`` / ``_notify_keys_deleted`` and returns
    # an ``AdapterUsage`` snapshot with ``usage_fraction == -1.0`` when
    # ``max_capacity_gb`` was 0 (unlimited / no eviction signal).

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_l2_keys(
        self,
        model_name: Optional[str] = None,
        page_size: int = 500,
        cursor: Optional[str] = None,
    ) -> KeyListPage:
        """List keys from the S3 bucket via ``ListObjectsV2``.

        Args:
            model_name: if set, restrict listing to objects whose name
                starts with ``<model_name>@``.
            page_size: target entries per page. Clamped to S3's
                ``MaxKeys=1000`` ceiling.
            cursor: opaque continuation token from the previous page.

        Raises:
            ValueError: ``page_size`` non-positive, malformed
                ``cursor``, or malformed S3 response.
            RuntimeError: connection is circuit-broken, or the
                underlying CRT request errored out.
        """
        if page_size <= 0:
            raise ValueError(f"page_size must be positive (got {page_size})")
        # ListObjectsV2's ``MaxKeys`` is capped at 1000 by S3. The
        # adapter clamps so callers asking for more just get the S3
        # max plus a continuation token — they don't need to know
        # about the server-side limit.
        max_keys = min(page_size, 1000)
        # ``model_name`` rides along as a ``prefix=`` query param so S3
        # skips non-matching keys server-side. Keys are stored under
        # their literal name (no path-flattening), so the prefix is
        # just ``<model_name>@``.
        prefix: Optional[str] = None
        if model_name is not None:
            prefix = f"{model_name}@"

        with self._lock:
            if self._connection_disabled:
                raise RuntimeError(
                    "S3 connection disabled (circuit-broken); listing unavailable"
                )

        fut = asyncio.run_coroutine_threadsafe(
            self._execute_list(prefix, max_keys, cursor),
            self._loop,
        )
        entries, next_token = fut.result(timeout=30.0)
        page_entries = tuple(
            KeyEntry(key=k.to_encoded_object_key(), size_bytes=sz) for k, sz in entries
        )
        return KeyListPage(entries=page_entries, next_page_token=next_token)

    # ------------------------------------------------------------------
    # Status / Cleanup
    # ------------------------------------------------------------------

    def report_status(self) -> dict:
        with self._lock:
            failures = self._connection_failures
            disabled = self._connection_disabled
        usage = self.get_usage()
        return {
            "is_healthy": self._loop_thread.is_alive() and not disabled,
            "type": "S3L2Adapter",
            "endpoint": self._endpoint,
            "region": self._region,
            "connection_failures": failures,
            "connection_disabled": disabled,
            "current_size_bytes": usage.total_bytes_used,
            "max_capacity_bytes": usage.total_capacity_bytes,
        }

    def get_memory_tags(self) -> MemoryTags:
        """Return the memory tags of this adapter: remote storage."""
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._shared_locks:
            with self._lock:
                held = list(self._locked_keys)
            if held and self._loop.is_running():
                try:
                    asyncio.run_coroutine_threadsafe(
                        self._release_shared_locks(held),
                        self._loop,
                    ).result(timeout=5)
                except Exception:
                    logger.exception(
                        "S3L2Adapter failed to release shared lookup leases "
                        "during close"
                    )

        async def _stop_tasks():
            tasks = [
                t
                for t in asyncio.all_tasks(self._loop)
                if t is not asyncio.current_task()
            ]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        if self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(_stop_tasks(), self._loop).result(
                    timeout=5
                )
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)

        self._loop_thread.join(timeout=5)
        try:
            self._loop.close()
        except Exception:
            pass

        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

        # Drop awscrt references so their native event loops / host
        # resolver threads / epoll fds can be reaped immediately rather
        # than surviving until this adapter is garbage-collected. Without
        # this, spinning up many adapters in a process (e.g. a test
        # module with per-test fixtures) can pile up FDs and exhaust
        # ``ulimit -n`` on CI runners.
        self._s3_client = None
        self._credentials_provider = None
        logger.info("S3L2Adapter closed")

    # ------------------------------------------------------------------
    # Internal: event loop & S3 request helpers
    # ------------------------------------------------------------------

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _make_request(
        self, method: str, key_str: str, *, body_stream=None, extra_headers=None
    ):
        headers = HttpHeaders()
        headers.add("Host", self._endpoint)
        if extra_headers:
            for k, v in extra_headers:
                headers.add(k, v)
        return HttpRequest(
            method,
            _format_safe_path(key_str),
            headers,
            body_stream=body_stream,
        )

    def _head_request(self, key_str: str):
        req = self._make_request("HEAD", key_str)
        captured = {"len": None, "status": None}

        def on_headers(status_code, headers, **kwargs):
            captured["status"] = status_code
            for name, value in headers:
                if name.lower() == "content-length":
                    try:
                        captured["len"] = int(value)
                    except Exception:
                        pass

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.DEFAULT,
            request=req,
            operation_name="HeadObject",
            on_headers=on_headers,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req, captured

    def _get_request(self, key_str: str, mem_obj: MemoryObj):
        req = self._make_request("GET", key_str)
        data_ptr = mem_obj.data_ptr
        capacity = mem_obj.get_size()
        # Bytes copied into ``mem_obj`` so far. ``_execute_load`` compares
        # the total with the destination size once the transfer is over.
        # The comparison cannot live in ``on_done``: the CRT completes
        # ``finished_future`` (which ``_execute_load`` awaits) before it
        # invokes ``on_done``, so an error raised there arrives too late
        # to change the load result.
        progress = {"received": 0}

        def on_body(chunk, offset, **kwargs):
            n = len(chunk)
            if offset < 0 or offset + n > capacity:
                # Never write outside the caller's buffer. Raising here
                # makes the CRT abort the transfer and surface the error
                # through ``finished_future``, so the key is reported as
                # a miss and nothing past ``capacity`` is touched.
                raise RuntimeError(
                    f"S3 GET for {key_str} returned bytes outside the "
                    f"destination buffer: offset={offset} len={n} "
                    f"capacity={capacity}"
                )
            # Write chunk into the caller-provided MemoryObj buffer.
            ctypes.memmove(data_ptr + offset, chunk, n)
            progress["received"] += n

        def on_done(error=None, status_code=None, **kwargs):
            ok = (status_code in (200, 206)) or (status_code is None and error is None)
            if error or not ok:
                raise RuntimeError(
                    f"S3 GET failed for {key_str}: {error or status_code}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.GET_OBJECT,
            request=req,
            on_body=on_body,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req, progress

    def _put_request(self, key_str: str, mem_obj: MemoryObj):
        stream = MemoryViewStream(mem_obj.byte_array)
        total_len = len(stream)
        req = self._make_request(
            "PUT",
            key_str,
            body_stream=stream,
            extra_headers=[
                ("Content-Length", str(total_len)),
                ("Content-Type", "application/octet-stream"),
            ],
        )
        captured = {"status": None}

        def on_done(error=None, status_code=None, **kwargs):
            captured["status"] = status_code
            if error or status_code not in (200, 201):
                raise RuntimeError(
                    f"S3 PUT failed for {key_str}: {error or status_code}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.PUT_OBJECT,
            request=req,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req

    def _delete_request(self, key_str: str):
        req = self._make_request("DELETE", key_str)
        captured = {"status": None}

        def on_headers(status_code, headers, **kwargs):
            captured["status"] = status_code

        def on_done(error=None, status_code=None, **kwargs):
            captured["status"] = status_code or captured["status"]
            # 204 is standard for DeleteObject, 200 also tolerated.
            if error or captured["status"] not in (200, 204):
                raise RuntimeError(
                    f"S3 DELETE failed for {key_str}: {error or captured['status']}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.DEFAULT,
            request=req,
            operation_name="DeleteObject",
            on_headers=on_headers,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req

    def _put_bytes_request(self, key_str: str, data: bytes):
        """Build a PUT request that uploads a raw byte payload."""
        stream = MemoryViewStream(data)
        req = self._make_request(
            "PUT",
            key_str,
            body_stream=stream,
            extra_headers=[
                ("Content-Length", str(len(stream))),
                ("Content-Type", "application/octet-stream"),
            ],
        )
        captured = {"status": None}

        def on_done(error=None, status_code=None, **kwargs):
            captured["status"] = status_code
            if error or status_code not in (200, 201):
                raise RuntimeError(
                    f"S3 PUT failed for {key_str}: {error or status_code}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.PUT_OBJECT,
            request=req,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req

    def _get_bytes_request(self, key_str: str):
        """Build a GET request that accumulates the object body in memory."""
        req = self._make_request("GET", key_str)
        body = bytearray()
        captured: dict[str, object] = {"status": None, "body": body}

        def on_headers(status_code, headers, **kwargs):
            captured["status"] = status_code

        def on_body(chunk, offset, **kwargs):
            body.extend(chunk)

        def on_done(error=None, status_code=None, **kwargs):
            captured["status"] = status_code or captured["status"]
            if error or captured["status"] not in (200, 206):
                raise RuntimeError(
                    f"S3 GET failed for {key_str}: {error or captured['status']}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.GET_OBJECT,
            request=req,
            on_body=on_body,
            on_headers=on_headers,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req, captured

    def _list_request(
        self,
        prefix: Optional[str],
        max_keys: int,
        continuation_token: Optional[str],
    ):
        """Build a ListObjectsV2 request.

        Returns ``(s3_req, body_chunks, captured)``. The caller awaits
        ``s3_req.finished_future`` and assembles the XML from
        ``body_chunks``.
        """
        params: list[tuple[str, str]] = [
            ("list-type", "2"),
            ("max-keys", str(max_keys)),
        ]
        if prefix:
            params.append(("prefix", prefix))
        if continuation_token:
            params.append(("continuation-token", continuation_token))
        # urlencode handles percent-escaping of values (continuation
        # tokens are typically base64 with ``+``/``/``/``=`` chars).
        path = "/?" + urlencode(params, quote_via=url_quote)

        headers = HttpHeaders()
        headers.add("Host", self._endpoint)
        req = HttpRequest("GET", path, headers)

        body_chunks: list[bytes] = []
        captured: dict[str, Optional[int]] = {"status": None}

        def on_body(chunk, offset, **kwargs):
            body_chunks.append(bytes(chunk))

        def on_headers(status_code, headers, **kwargs):
            captured["status"] = status_code

        def on_done(error=None, status_code=None, **kwargs):
            captured["status"] = status_code or captured["status"]
            if error or captured["status"] != 200:
                raise RuntimeError(
                    f"S3 ListObjectsV2 failed: {error or captured['status']}"
                )

        s3_req = s3.S3Request(
            client=self._s3_client,
            type=s3.S3RequestType.DEFAULT,
            request=req,
            operation_name="ListObjectsV2",
            on_body=on_body,
            on_headers=on_headers,
            on_done=on_done,
            credential_provider=self._credentials_provider,
            region=self._region,
        )
        return s3_req, body_chunks, captured

    def _record_connection_outcome(self, error_msg: Optional[str]) -> None:
        """Update the circuit breaker under the lock."""
        with self._lock:
            if error_msg is None:
                if self._connection_failures > 0:
                    logger.info("S3L2Adapter connection recovered")
                self._connection_failures = 0
                return
            if not _is_connection_error(error_msg):
                return
            self._connection_failures += 1
            logger.error(
                "S3L2Adapter connection error (%d/%d): %s",
                self._connection_failures,
                self.max_connection_failures,
                error_msg,
            )
            if self._connection_failures >= self.max_connection_failures:
                self._connection_disabled = True
                logger.error(
                    "S3L2Adapter disabled after %d consecutive connection failures",
                    self.max_connection_failures,
                )

    # ------------------------------------------------------------------
    # Internal: coroutines
    # ------------------------------------------------------------------

    async def _execute_store(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        futures: list[Optional[asyncio.Future]] = []
        indexed: list[tuple[int, ObjectKey, MemoryObj, Optional[str]]] = []
        for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            try:
                key_str = _object_key_to_string(key)
                s3_req = self._put_request(key_str, obj)
                futures.append(asyncio.wrap_future(s3_req.finished_future))
                indexed.append((i, key, obj, key_str))
            except Exception:
                logger.exception("S3L2Adapter failed to launch PUT")
                indexed.append((i, key, obj, None))
                futures.append(None)

        # Await all non-None futures.
        results: list = []
        real_futures = [f for f in futures if f is not None]
        real_results = await asyncio.gather(*real_futures, return_exceptions=True)
        real_iter = iter(real_results)
        for f in futures:
            if f is None:
                results.append(RuntimeError("failed to launch S3 PUT"))
            else:
                results.append(next(real_iter))

        success = True
        # Track net-new keys for accounting notification. Same chunk_hash
        # re-stored is identical content (content-addressed), so skipping
        # re-notify here prevents the base class from double-counting
        # bytes for the same object.
        newly_stored_keys: list[ObjectKey] = []
        newly_stored_sizes: list[int] = []
        last_error: Optional[str] = None
        for indexed_entry, result in zip(indexed, results, strict=True):
            i, key, obj, opt_key_str = indexed_entry
            if isinstance(result, Exception):
                success = False
                last_error = str(result)
                continue
            # Use logical size (``get_size``) to match the number of
            # bytes actually PUT to S3 via ``obj.byte_array`` — which
            # excludes any alignment padding in the underlying buffer.
            # ``get_physical_size`` would inflate ``total_bytes_used``
            # relative to the on-wire payload and cause premature
            # aggregate-watermark eviction. Matches the convention used
            # by ``native_connector_l2_adapter`` and ``mock_l2_adapter``.
            size = obj.get_size()
            with self._lock:
                is_new = key not in self._key_sizes
                self._key_sizes[key] = size
                if opt_key_str is not None:
                    self._object_size_cache[opt_key_str] = size
            if is_new:
                newly_stored_keys.append(key)
                newly_stored_sizes.append(size)

        self._record_connection_outcome(last_error if not success else None)

        bytes_transferred = sum(newly_stored_sizes)
        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(
                success, bytes_transferred
            )

        if newly_stored_keys:
            self._notify_keys_stored(newly_stored_keys, newly_stored_sizes)
        self._store_efd.notify()

    async def _execute_lookup(
        self,
        keys: list[ObjectKey],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        futures: list = []
        captured_list: list = []
        key_strings: list[str] = []
        cache_hits: list[Optional[int]] = []

        with self._lock:
            for key in keys:
                key_str = _object_key_to_string(key)
                key_strings.append(key_str)
                # Shared buckets cannot trust a local size cache: another
                # server may have deleted the object since the last HEAD.
                if self._shared_locks:
                    cache_hits.append(None)
                else:
                    cache_hits.append(self._object_size_cache.get(key_str))

        for idx, (key_str, cached_size) in enumerate(
            zip(key_strings, cache_hits, strict=True)
        ):
            if cached_size is not None:
                futures.append(None)
                captured_list.append({"status": 200, "len": cached_size})
                continue
            try:
                s3_req, captured = self._head_request(key_str)
                futures.append(asyncio.wrap_future(s3_req.finished_future))
                captured_list.append(captured)
            except Exception:
                logger.exception("S3L2Adapter failed to launch HEAD")
                futures.append(None)
                captured_list.append({"status": None, "len": None})

        real_futures = [f for f in futures if f is not None]
        real_results = await asyncio.gather(*real_futures, return_exceptions=True)
        real_iter = iter(real_results)
        combined: list = []
        for f in futures:
            if f is None:
                combined.append(None)  # cached or failed-to-launch
            else:
                combined.append(next(real_iter))

        last_error: Optional[str] = None
        any_success = False

        for i, (key, key_str, captured, result) in enumerate(
            zip(keys, key_strings, captured_list, combined, strict=True)
        ):
            status = captured.get("status")
            length = captured.get("len")
            if isinstance(result, Exception):
                # Non-200 surfaces as finished_future exception.
                # 404 is an expected not-found.
                if status == 404:
                    continue
                last_error = str(result)
                continue
            # result is None (cached) or None (success returned by future).
            if status == 200 and length is not None and length > 0:
                if self._shared_locks:
                    locked = await self._acquire_shared_lock(key_str)
                    if not locked:
                        continue
                bitmap.set(i)
                any_success = True
                with self._lock:
                    self._object_size_cache[key_str] = length
                    self._locked_keys[key] += 1

        if any_success:
            self._record_connection_outcome(None)
        elif last_error is not None:
            self._record_connection_outcome(last_error)

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
        self._lookup_efd.notify()

        accessed = [keys[i] for i in range(len(keys)) if bitmap.test(i)]
        if accessed:
            self._notify_keys_accessed(accessed)

    async def _execute_load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        futures = []
        # (index, key string, expected byte count, GET progress) per GET.
        launched: list[tuple[int, str, int, dict]] = []

        for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            try:
                key_str = _object_key_to_string(key)
                expected = obj.get_size()
                with self._lock:
                    cached_size = self._object_size_cache.get(key_str)
                if cached_size is not None and cached_size != expected:
                    # The object on S3 is not the size this load expects:
                    # written under another layout or serde, or truncated.
                    # Reading it would fill the destination with the wrong
                    # bytes, so report a miss and forget the cached size so
                    # that a later lookup asks S3 again.
                    logger.warning(
                        "S3L2Adapter: object %s is %d bytes on S3 but the "
                        "load expects %d; treating it as a miss",
                        key_str,
                        cached_size,
                        expected,
                    )
                    with self._lock:
                        self._object_size_cache.pop(key_str, None)
                    continue
                s3_req, progress = self._get_request(key_str, obj)
                futures.append(asyncio.wrap_future(s3_req.finished_future))
                launched.append((i, key_str, expected, progress))
            except Exception:
                logger.exception("S3L2Adapter failed to launch GET")

        results = await asyncio.gather(*futures, return_exceptions=True)
        last_error: Optional[str] = None
        any_success = False

        for (idx, key_str, expected, progress), result in zip(
            launched, results, strict=True
        ):
            if isinstance(result, Exception):
                last_error = str(result)
                # Whatever failed, the cached size is no longer trustworthy
                # (the object may have grown or vanished): forget it so the
                # next lookup asks S3 instead of launching the same GET.
                with self._lock:
                    self._object_size_cache.pop(key_str, None)
                continue
            received = progress["received"]
            if received != expected:
                # The transfer completed but delivered fewer bytes than the
                # destination holds (more is rejected in ``on_body``). The
                # buffer is only partly written, so this is a miss, as in
                # the valkey adapter, not a hit with a stale tail.
                logger.warning(
                    "S3L2Adapter: GET for %s delivered %d bytes, expected %d; "
                    "treating it as a miss",
                    key_str,
                    received,
                    expected,
                )
                with self._lock:
                    self._object_size_cache.pop(key_str, None)
                continue
            bitmap.set(idx)
            any_success = True

        if any_success:
            self._record_connection_outcome(None)
        elif last_error is not None:
            self._record_connection_outcome(last_error)

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
        self._load_efd.notify()

    async def _execute_list(
        self,
        prefix: Optional[str],
        max_keys: int,
        continuation_token: Optional[str],
    ) -> tuple[list[tuple[ObjectKey, int]], Optional[str]]:
        """Issue one ``ListObjectsV2`` call and parse the response."""
        s3_req, body_chunks, _captured = self._list_request(
            prefix, max_keys, continuation_token
        )
        await asyncio.wrap_future(s3_req.finished_future)
        return _parse_list_response_xml(b"".join(body_chunks))

    async def _execute_delete(
        self, keys: list[ObjectKey]
    ) -> tuple[list[ObjectKey], list[int]]:
        """Run DELETE for each key and drop its size-tracking entry.

        Returns parallel lists of successfully deleted keys and their
        stored sizes, suitable for passing straight to
        ``_notify_keys_deleted``. Keys whose size we never learned
        (delete of an unknown key) are reported with size ``0`` so
        listener fanout still fires while base-class byte accounting
        stays balanced.
        """
        futures = []
        indexed = []
        for key in keys:
            try:
                key_str = _object_key_to_string(key)
                s3_req = self._delete_request(key_str)
                futures.append(asyncio.wrap_future(s3_req.finished_future))
                indexed.append((key, key_str))
            except Exception:
                logger.exception("S3L2Adapter failed to launch DELETE")

        results = await asyncio.gather(*futures, return_exceptions=True)
        deleted_keys: list[ObjectKey] = []
        deleted_sizes: list[int] = []
        for (key, key_str), result in zip(indexed, results, strict=True):
            if isinstance(result, Exception):
                logger.warning("S3L2Adapter DELETE failed for %s: %s", key_str, result)
                continue
            with self._lock:
                sz = self._key_sizes.pop(key, None)
                self._object_size_cache.pop(key_str, None)
            deleted_keys.append(key)
            deleted_sizes.append(sz if sz is not None else 0)
        return deleted_keys, deleted_sizes

    async def _put_bytes(self, key_str: str, data: bytes) -> None:
        """Upload ``data`` to ``key_str``."""
        s3_req = self._put_bytes_request(key_str, data)
        await asyncio.wrap_future(s3_req.finished_future)

    async def _get_bytes(self, key_str: str) -> bytes | None:
        """Download ``key_str``.

        Returns:
            The object body, or ``None`` when the object does not exist.
        """
        s3_req, captured = self._get_bytes_request(key_str)
        try:
            await asyncio.wrap_future(s3_req.finished_future)
        except Exception:
            if captured.get("status") == 404:
                return None
            raise
        body = captured["body"]
        if not isinstance(body, (bytes, bytearray)):
            raise RuntimeError(f"S3 GET for {key_str} returned a non-bytes body")
        return bytes(body)

    async def _delete_with_retry(self, key_str: str, attempts: int = 3) -> None:
        """Delete ``key_str``, retrying transient failures.

        Unlock is fire-and-forget, so this helper owns retry. A lease
        that still cannot be deleted expires via ``_SHARED_LOCK_TTL_S``.
        """
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                s3_req = self._delete_request(key_str)
                await asyncio.wrap_future(s3_req.finished_future)
                return
            except Exception as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.05 * (attempt + 1))
        logger.warning(
            "S3L2Adapter failed to delete %s after %d attempts: %s",
            key_str,
            attempts,
            last_error,
        )

    async def _list_object_names(self, prefix: str) -> list[str]:
        """Return every object name under ``prefix``, following continuation."""
        names: list[str] = []
        token: Optional[str] = None
        while True:
            s3_req, body_chunks, _captured = self._list_request(prefix, 1000, token)
            await asyncio.wrap_future(s3_req.finished_future)
            page, token = _parse_list_object_names_xml(b"".join(body_chunks))
            names.extend(page)
            if token is None:
                return names

    async def _head_exists(self, key_str: str) -> tuple[bool, int | None]:
        """HEAD ``key_str``.

        Returns:
            ``(True, size)`` on HTTP 200 with a positive Content-Length,
            otherwise ``(False, None)``.
        """
        s3_req, captured = self._head_request(key_str)
        try:
            await asyncio.wrap_future(s3_req.finished_future)
        except Exception:
            if captured.get("status") == 404:
                return False, None
            raise
        length = captured.get("len")
        if captured.get("status") == 200 and isinstance(length, int) and length > 0:
            return True, length
        return False, None

    async def _acquire_shared_lock(self, key_str: str) -> bool:
        """Publish this holder's lease, then confirm the data object remains.

        The lease is written before the confirming HEAD so a concurrent
        ``delete`` that lists leases after this PUT will skip the key.
        If the data object disappeared, the lease is released and the
        lookup reports a miss.

        Args:
            key_str: Encoded data-object name.

        Returns:
            True when the data object is still present after the lease
            was published.
        """
        lock_name = _shared_lock_object_name(key_str, self._lock_holder_id)
        expiry = f"{time.time() + _SHARED_LOCK_TTL_S:.6f}".encode("ascii")
        try:
            await self._put_bytes(lock_name, expiry)
        except Exception:
            logger.exception("S3L2Adapter failed to publish lookup lease")
            return False

        try:
            exists, _length = await self._head_exists(key_str)
        except Exception:
            logger.exception("S3L2Adapter failed to confirm object after lease")
            await self._delete_with_retry(lock_name)
            return False

        if exists:
            return True
        await self._delete_with_retry(lock_name)
        return False

    async def _release_shared_locks(self, keys: list[ObjectKey]) -> None:
        """Delete this holder's lease objects for ``keys``."""
        for key in keys:
            key_str = _object_key_to_string(key)
            lock_name = _shared_lock_object_name(key_str, self._lock_holder_id)
            await self._delete_with_retry(lock_name)

    async def _key_has_live_shared_lock(self, key: ObjectKey) -> bool:
        """Return True when any unexpired holder lease exists for ``key``.

        Expired or unreadable leases are deleted so a crashed holder
        cannot pin the key forever. A lease whose body cannot be parsed
        is treated as live.
        """
        key_str = _object_key_to_string(key)
        prefix = _shared_lock_prefix_for(key_str)
        names = await self._list_object_names(prefix)
        now = time.time()
        live = False
        for name in names:
            body = await self._get_bytes(name)
            if body is None:
                continue
            expiry = _parse_lock_expiry(body)
            if expiry is None or expiry > now:
                live = True
                continue
            await self._delete_with_retry(name)
        return live

    async def _drop_remotely_locked_keys(
        self, keys: list[ObjectKey]
    ) -> list[ObjectKey]:
        """Return the subset of ``keys`` that have no live shared lease."""
        deletable: list[ObjectKey] = []
        for key in keys:
            if await self._key_has_live_shared_lock(key):
                continue
            deletable.append(key)
        return deletable


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


register_l2_adapter_type("s3", S3L2AdapterConfig)


def _create_s3_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> L2AdapterInterface:
    return S3L2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("s3", _create_s3_adapter)

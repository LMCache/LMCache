# SPDX-License-Identifier: Apache-2.0
"""
Azure Blob Storage L2 adapter using the async Azure Blob SDK.

Exposes the poll-driven ``L2AdapterInterface`` contract over
``azure.storage.blob.aio.BlobServiceClient``, running concurrent async I/O
on a dedicated daemon asyncio event loop with 3 distinct event notifiers,
refcount-based locking, capacity accounting, listing, and a circuit breaker.
"""

# Future
from __future__ import annotations

# Standard
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Optional
import asyncio
import ctypes
import os
import threading

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.memory_management import MemoryObj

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

_AZURE_LIST_MAX_RESULTS = 5000


def _is_not_found_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    error_code = getattr(exc, "error_code", None)
    return status == 404 or error_code in ("BlobNotFound", "ContainerNotFound")


def _is_connection_error(exc: BaseException) -> bool:
    if _is_not_found_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500:
        return False
    msg = str(exc).upper()
    return (
        isinstance(exc, (OSError, ConnectionError))
        or "CONNECTION" in msg
        or "TIMEOUT" in msg
        or "DNS" in msg
        or "CLIENTCONNECTORERROR" in type(exc).__name__.upper()
        or "SERVICEREQUESTERROR" in type(exc).__name__.upper()
    )


def _normalize_prefix(prefix: Optional[str]) -> str:
    if not prefix:
        return ""
    stripped = prefix.strip("/")
    return f"{stripped}/" if stripped else ""


def _build_blob_service_client(
    config: "AzureBlobL2AdapterConfig",
) -> tuple[Any, Any]:
    """Build an async ``BlobServiceClient`` and optional owned credential.

    Priority:
    1. ``config.connection_string`` or ``AZURE_STORAGE_CONNECTION_STRING``
    2. ``config.account_url`` or ``https://<account_name>.<endpoint_suffix>``
       with ``config.sas_token`` / ``AZURE_STORAGE_SAS_TOKEN``,
       ``config.account_key`` / ``AZURE_STORAGE_ACCOUNT_KEY``, or
       ``DefaultAzureCredential`` (AKS Workload Identity / Managed Identity).
    """
    try:
        # Third Party
        from azure.identity.aio import DefaultAzureCredential
        from azure.storage.blob.aio import BlobServiceClient
    except ImportError as exc:
        raise ImportError(
            "AzureBlobL2Adapter requires azure-storage-blob, azure-identity, and "
            "aiohttp. Install with: pip install azure-storage-blob azure-identity "
            "aiohttp"
        ) from exc

    conn_str = config.connection_string or os.environ.get(
        "AZURE_STORAGE_CONNECTION_STRING"
    )
    if conn_str:
        logger.info("AzureBlobL2Adapter using Azure Storage connection string")
        return BlobServiceClient.from_connection_string(conn_str), None

    account_url = config.account_url
    if not account_url:
        account_name = config.account_name or os.environ.get(
            "AZURE_STORAGE_ACCOUNT_NAME"
        )
        if not account_name:
            raise ValueError(
                "AzureBlobL2Adapter requires connection_string, account_url, or "
                "account_name (or AZURE_STORAGE_CONNECTION_STRING / "
                "AZURE_STORAGE_ACCOUNT_NAME)"
            )
        suffix = config.endpoint_suffix or os.environ.get(
            "AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net"
        )
        account_url = f"https://{account_name}.{suffix}"

    sas_token = config.sas_token or os.environ.get("AZURE_STORAGE_SAS_TOKEN")
    account_key = config.account_key or os.environ.get("AZURE_STORAGE_ACCOUNT_KEY")

    owned_credential: Any = None
    if sas_token:
        credential: Any = sas_token.lstrip("?")
    elif account_key:
        credential = account_key
    else:
        logger.info("AzureBlobL2Adapter authenticating with DefaultAzureCredential")
        owned_credential = DefaultAzureCredential()
        credential = owned_credential

    client = BlobServiceClient(account_url=account_url, credential=credential)
    return client, owned_credential


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class AzureBlobL2AdapterConfig(L2AdapterConfigBase):
    """Config for the Azure Blob Storage L2 adapter.

    Fields:
    - container_name (str, required): Azure Blob Storage container name.
    - account_url (str, optional): Full storage account URL (e.g.
      ``"https://myaccount.blob.core.windows.net"`` or Azurite URL).
    - account_name (str, optional): Storage account name (falls back to
      ``AZURE_STORAGE_ACCOUNT_NAME`` when ``account_url`` and
      ``connection_string`` are unset).
    - endpoint_suffix (str): Storage DNS suffix (default
      ``"blob.core.windows.net"``).
    - prefix (str, optional): Optional blob prefix inside the container.
    - connection_string / sas_token / account_key (str, optional): Explicit
      credentials; omit to use ``AZURE_STORAGE_*`` env vars or
      ``DefaultAzureCredential`` (e.g. AKS Workload Identity).
    - max_concurrency (int): Maximum concurrent Azure Blob requests per
      adapter (default ``16``).
    - max_capacity_gb (float): Aggregate capacity used by ``get_usage()``;
      ``0`` disables aggregate eviction (``usage_fraction == -1.0``).
    """

    def __init__(
        self,
        container_name: str,
        account_url: Optional[str] = None,
        account_name: Optional[str] = None,
        endpoint_suffix: str = "blob.core.windows.net",
        prefix: str = "",
        connection_string: Optional[str] = None,
        sas_token: Optional[str] = None,
        account_key: Optional[str] = None,
        max_concurrency: int = 16,
        max_capacity_gb: float = 0.0,
    ):
        self.container_name = container_name
        self.account_url = account_url
        self.account_name = account_name
        self.endpoint_suffix = endpoint_suffix
        self.prefix = _normalize_prefix(prefix)
        self.connection_string = connection_string
        self.sas_token = sas_token
        self.account_key = account_key
        self.max_concurrency = max_concurrency
        self.max_capacity_gb = max_capacity_gb

    @classmethod
    def from_dict(cls, d: dict) -> "AzureBlobL2AdapterConfig":
        container_name = d.get("container_name")
        if not isinstance(container_name, str) or not container_name:
            raise ValueError("container_name must be a non-empty string")

        def _opt_str(key: str) -> Optional[str]:
            v = d.get(key, None)
            if v is None:
                return None
            if not isinstance(v, str):
                raise ValueError(f"{key} must be a string")
            return v

        endpoint_suffix = d.get("endpoint_suffix", "blob.core.windows.net")
        if not isinstance(endpoint_suffix, str) or not endpoint_suffix:
            raise ValueError("endpoint_suffix must be a non-empty string")

        prefix = d.get("prefix", "")
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")

        max_concurrency = d.get("max_concurrency", 16)
        if (
            not isinstance(max_concurrency, int)
            or isinstance(max_concurrency, bool)
            or max_concurrency <= 0
        ):
            raise ValueError("max_concurrency must be a positive integer")

        max_cap = d.get("max_capacity_gb", 0.0)
        if (
            not isinstance(max_cap, (int, float))
            or isinstance(max_cap, bool)
            or max_cap < 0
        ):
            raise ValueError("max_capacity_gb must be a non-negative number")

        cfg = cls(
            container_name=container_name,
            account_url=_opt_str("account_url"),
            account_name=_opt_str("account_name"),
            endpoint_suffix=endpoint_suffix,
            prefix=prefix,
            connection_string=_opt_str("connection_string"),
            sas_token=_opt_str("sas_token"),
            account_key=_opt_str("account_key"),
            max_concurrency=max_concurrency,
            max_capacity_gb=float(max_cap),
        )
        cfg.eviction_config = cls._parse_eviction_config(d)
        return cfg

    @classmethod
    def help(cls) -> str:
        return (
            "Azure Blob Storage L2 adapter config fields:\n"
            "- container_name (str, required): Azure Blob container name\n"
            "- account_url (str, optional): Storage account URL "
            "(e.g. 'https://myaccount.blob.core.windows.net')\n"
            "- account_name (str, optional): Storage account name "
            "(falls back to AZURE_STORAGE_ACCOUNT_NAME)\n"
            "- endpoint_suffix (str): Endpoint suffix "
            "(default 'blob.core.windows.net')\n"
            "- prefix (str, optional): Optional blob prefix inside the container\n"
            "- connection_string / sas_token / account_key (str, optional): Explicit "
            "auth; omit for AZURE_STORAGE_* env vars or DefaultAzureCredential\n"
            "- max_concurrency (int): Max concurrent blob ops (default 16)\n"
            "- max_capacity_gb (float): Capacity for get_usage (0 = disabled)\n"
            "- eviction (dict): optional, see L2AdapterConfigBase"
        )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class AzureBlobL2Adapter(L2AdapterInterface):
    """Azure Blob Storage L2 adapter using async azure-storage-blob.

    Concurrency model mirrors ``S3L2Adapter``: one background asyncio event
    loop on a daemon thread, 3 distinct event notifiers, refcount-locked keys
    to protect in-flight loads from eviction, exact-size load verification,
    and a consecutive-connection-failure circuit breaker.
    """

    max_connection_failures = 3

    def __init__(self, config: AzureBlobL2AdapterConfig):
        super().__init__(max_capacity_bytes=int(config.max_capacity_gb * (1024**3)))
        self._config = config
        self._container_name = config.container_name
        self._prefix = config.prefix

        # 3 distinct event notifiers for the poll-driven L2 interface.
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        self._next_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookup_tasks: dict[L2TaskId, Bitmap] = {}
        self._completed_load_tasks: dict[L2TaskId, Bitmap] = {}

        self._locked_keys: dict[ObjectKey, int] = defaultdict(int)
        self._key_sizes: dict[ObjectKey, int] = {}
        self._object_size_cache: dict[str, int] = {}

        self._connection_failures = 0
        self._connection_disabled = False
        self._lock = threading.Lock()
        self._closed = False

        # Background asyncio event loop (owns the async BlobServiceClient).
        self._loop = asyncio.new_event_loop()
        self._service_client: Any = None
        self._container_client: Any = None
        self._owned_credential: Any = None
        self._semaphore: Optional[asyncio.Semaphore] = None

        self._loop_thread = threading.Thread(
            target=self._run_event_loop,
            daemon=True,
            name="azure-blob-l2-adapter-loop",
        )
        self._loop_thread.start()

        try:
            init_fut = asyncio.run_coroutine_threadsafe(
                self._init_async_clients(), self._loop
            )
            init_fut.result(timeout=30.0)
        except Exception:
            self.close()
            raise

        logger.info(
            "Initialized AzureBlobL2Adapter (container=%s prefix=%r "
            "max_concurrency=%d max_capacity_gb=%.2f)",
            self._container_name,
            self._prefix,
            config.max_concurrency,
            config.max_capacity_gb,
        )

    async def _init_async_clients(self) -> None:
        self._semaphore = asyncio.Semaphore(self._config.max_concurrency)
        self._service_client, self._owned_credential = _build_blob_service_client(
            self._config
        )
        self._container_client = self._service_client.get_container_client(
            self._container_name
        )

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _blob_name(self, key: ObjectKey) -> str:
        return f"{self._prefix}{encode_storage_key(key)}"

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
        with self._lock:
            for key in keys:
                if key not in self._locked_keys:
                    continue
                if self._locked_keys[key] <= 1:
                    del self._locked_keys[key]
                else:
                    self._locked_keys[key] -= 1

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
        if not keys:
            return

        with self._lock:
            if self._connection_disabled:
                return
            deletable = [k for k in keys if self._locked_keys.get(k, 0) == 0]

        if not deletable:
            return

        fut = asyncio.run_coroutine_threadsafe(
            self._execute_delete(deletable),
            self._loop,
        )
        try:
            deleted_keys, deleted_sizes = fut.result(timeout=30.0)
        except Exception as exc:
            logger.warning("AzureBlobL2Adapter delete failed: %s", exc)
            return

        if deleted_keys:
            self._notify_keys_deleted(deleted_keys, deleted_sizes)

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_l2_keys(
        self,
        model_name: Optional[str] = None,
        page_size: int = 500,
        cursor: Optional[str] = None,
    ) -> KeyListPage:
        """List keys stored in the Azure Blob container."""
        if page_size <= 0:
            raise ValueError(f"page_size must be positive (got {page_size})")
        max_results = min(page_size, _AZURE_LIST_MAX_RESULTS)
        name_prefix = self._prefix
        if model_name is not None:
            name_prefix = f"{self._prefix}{model_name}@"

        with self._lock:
            if self._connection_disabled:
                raise RuntimeError(
                    "Azure Blob connection disabled (circuit-broken); "
                    "listing unavailable"
                )

        fut = asyncio.run_coroutine_threadsafe(
            self._execute_list(name_prefix or None, max_results, cursor),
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
            "type": "AzureBlobL2Adapter",
            "container_name": self._container_name,
            "prefix": self._prefix,
            "connection_failures": failures,
            "connection_disabled": disabled,
            "current_size_bytes": usage.total_bytes_used,
            "max_capacity_bytes": usage.total_capacity_bytes,
        }

    def get_memory_tags(self) -> MemoryTags:
        """Return memory tags: remote storage."""
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        async def _shutdown():
            tasks = [
                t
                for t in asyncio.all_tasks(self._loop)
                if t is not asyncio.current_task()
            ]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if self._service_client is not None:
                try:
                    await self._service_client.close()
                except Exception:
                    pass
            if self._owned_credential is not None:
                try:
                    await self._owned_credential.close()
                except Exception:
                    pass

        if self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(_shutdown(), self._loop).result(
                    timeout=5
                )
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._loop_thread.is_alive():
            self._loop_thread.join(timeout=5)
        try:
            self._loop.close()
        except Exception:
            pass

        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()
        self._service_client = None
        self._container_client = None
        self._owned_credential = None
        logger.info("AzureBlobL2Adapter closed")

    # ------------------------------------------------------------------
    # Internal: circuit breaker & async workers
    # ------------------------------------------------------------------

    def _record_connection_outcome(self, exc: Optional[BaseException]) -> None:
        with self._lock:
            if exc is None:
                if self._connection_failures > 0:
                    logger.info("AzureBlobL2Adapter connection recovered")
                self._connection_failures = 0
                return
            if not _is_connection_error(exc):
                return
            self._connection_failures += 1
            logger.error(
                "AzureBlobL2Adapter connection error (%d/%d): %s",
                self._connection_failures,
                self.max_connection_failures,
                exc,
            )
            if self._connection_failures >= self.max_connection_failures:
                self._connection_disabled = True
                logger.error(
                    "AzureBlobL2Adapter disabled after %d consecutive "
                    "connection failures",
                    self.max_connection_failures,
                )

    async def _put_one(self, blob_name: str, obj: MemoryObj) -> int:
        assert self._semaphore is not None
        async with self._semaphore:
            blob_client = self._container_client.get_blob_client(blob_name)
            # azure-storage-blob does not accept raw memoryview objects
            # directly as bytes payloads; convert the logical slice to bytes.
            payload = bytes(memoryview(obj.byte_array).cast("B"))
            await blob_client.upload_blob(
                payload,
                length=len(payload),
                overwrite=True,
            )
            return obj.get_size()

    async def _execute_store(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        blob_names = [self._blob_name(k) for k in keys]
        results = await asyncio.gather(
            *(
                self._put_one(name, obj)
                for name, obj in zip(blob_names, objects, strict=True)
            ),
            return_exceptions=True,
        )

        success = True
        newly_stored_keys: list[ObjectKey] = []
        newly_stored_sizes: list[int] = []
        last_exc: Optional[BaseException] = None

        for key, blob_name, result in zip(keys, blob_names, results, strict=True):
            if isinstance(result, BaseException):
                success = False
                last_exc = result
                logger.warning(
                    "AzureBlobL2Adapter PUT failed for %s: %s", blob_name, result
                )
                continue
            size = int(result)
            with self._lock:
                is_new = key not in self._key_sizes
                self._key_sizes[key] = size
                self._object_size_cache[blob_name] = size
            if is_new:
                newly_stored_keys.append(key)
                newly_stored_sizes.append(size)

        self._record_connection_outcome(last_exc if not success else None)

        bytes_transferred = sum(newly_stored_sizes)
        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(
                success, bytes_transferred
            )

        if newly_stored_keys:
            self._notify_keys_stored(newly_stored_keys, newly_stored_sizes)
        self._store_efd.notify()

    async def _head_one(self, blob_name: str) -> Optional[int]:
        assert self._semaphore is not None
        async with self._semaphore:
            blob_client = self._container_client.get_blob_client(blob_name)
            try:
                props = await blob_client.get_blob_properties()
            except Exception as exc:
                if _is_not_found_error(exc):
                    return None
                raise
            size = getattr(props, "size", None)
            return int(size) if isinstance(size, int) else None

    async def _execute_lookup(
        self,
        keys: list[ObjectKey],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        blob_names = [self._blob_name(k) for k in keys]
        cached_sizes: list[Optional[int]] = []
        with self._lock:
            for name in blob_names:
                cached_sizes.append(self._object_size_cache.get(name))

        coros = []
        uncached_indices: list[int] = []
        for i, (name, cached) in enumerate(zip(blob_names, cached_sizes, strict=True)):
            if cached is None:
                coros.append(self._head_one(name))
                uncached_indices.append(i)

        head_results = await asyncio.gather(*coros, return_exceptions=True)
        resolved: dict[int, Any] = dict(
            zip(uncached_indices, head_results, strict=True)
        )

        last_exc: Optional[BaseException] = None
        any_success = False

        for i, (key, blob_name, cached) in enumerate(
            zip(keys, blob_names, cached_sizes, strict=True)
        ):
            if cached is not None:
                length: Optional[int] = cached
            else:
                res = resolved[i]
                if isinstance(res, BaseException):
                    last_exc = res
                    continue
                length = res

            if length is not None and length > 0:
                bitmap.set(i)
                any_success = True
                with self._lock:
                    self._object_size_cache[blob_name] = length
                    self._locked_keys[key] += 1

        if any_success:
            self._record_connection_outcome(None)
        elif last_exc is not None:
            self._record_connection_outcome(last_exc)

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
        self._lookup_efd.notify()

        accessed = [keys[i] for i in range(len(keys)) if bitmap.test(i)]
        if accessed:
            self._notify_keys_accessed(accessed)

    async def _get_one(self, blob_name: str, mem_obj: MemoryObj) -> int:
        assert self._semaphore is not None
        capacity = mem_obj.get_size()
        data_ptr = mem_obj.data_ptr
        async with self._semaphore:
            blob_client = self._container_client.get_blob_client(blob_name)
            downloader = await blob_client.download_blob()
            offset = 0
            async for chunk in downloader.chunks():
                n = len(chunk)
                if offset + n > capacity:
                    raise RuntimeError(
                        f"Azure Blob GET for {blob_name} exceeded destination "
                        f"buffer capacity ({offset + n} > {capacity})"
                    )
                if n > 0:
                    ctypes.memmove(data_ptr + offset, chunk, n)
                    offset += n
            return offset

    async def _execute_load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        coros = []
        launched: list[tuple[int, str, int]] = []

        for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            blob_name = self._blob_name(key)
            expected = obj.get_size()
            with self._lock:
                cached_size = self._object_size_cache.get(blob_name)
            if cached_size is not None and cached_size != expected:
                logger.warning(
                    "AzureBlobL2Adapter: blob %s is %d bytes but load expects %d; "
                    "treating as a miss",
                    blob_name,
                    cached_size,
                    expected,
                )
                with self._lock:
                    self._object_size_cache.pop(blob_name, None)
                continue
            coros.append(self._get_one(blob_name, obj))
            launched.append((i, blob_name, expected))

        results = await asyncio.gather(*coros, return_exceptions=True)
        last_exc: Optional[BaseException] = None
        any_success = False

        for (idx, blob_name, expected), result in zip(launched, results, strict=True):
            if isinstance(result, BaseException):
                if not _is_not_found_error(result):
                    last_exc = result
                with self._lock:
                    self._object_size_cache.pop(blob_name, None)
                continue
            received = int(result)
            if received != expected:
                logger.warning(
                    "AzureBlobL2Adapter: GET for %s delivered %d bytes, expected %d; "
                    "treating as a miss",
                    blob_name,
                    received,
                    expected,
                )
                with self._lock:
                    self._object_size_cache.pop(blob_name, None)
                continue
            bitmap.set(idx)
            any_success = True

        if any_success:
            self._record_connection_outcome(None)
        elif last_exc is not None:
            self._record_connection_outcome(last_exc)

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
        self._load_efd.notify()

    async def _execute_list(
        self,
        name_prefix: Optional[str],
        max_results: int,
        continuation_token: Optional[str],
    ) -> tuple[list[tuple[ObjectKey, int]], Optional[str]]:
        pager = self._container_client.list_blobs(
            name_starts_with=name_prefix,
            results_per_page=max_results,
        ).by_page(continuation_token=continuation_token)

        entries: list[tuple[ObjectKey, int]] = []
        next_token: Optional[str] = None
        prefix_len = len(self._prefix)

        async for page in pager:
            async for blob in page:
                raw_name = blob.name
                key_name = (
                    raw_name[prefix_len:]
                    if prefix_len and raw_name.startswith(self._prefix)
                    else raw_name
                )
                try:
                    obj_key = decode_storage_key(key_name)
                except ValueError as exc:
                    logger.debug(
                        "Skipping unparsable Azure blob %r in listing: %s",
                        raw_name,
                        exc,
                    )
                    continue
                size = int(getattr(blob, "size", 0) or 0)
                entries.append((obj_key, size))
            next_token = getattr(pager, "continuation_token", None) or None
            break

        return entries, next_token

    async def _delete_one(self, blob_name: str) -> None:
        assert self._semaphore is not None
        async with self._semaphore:
            blob_client = self._container_client.get_blob_client(blob_name)
            try:
                await blob_client.delete_blob()
            except Exception as exc:
                if _is_not_found_error(exc):
                    return
                raise

    async def _execute_delete(
        self, keys: list[ObjectKey]
    ) -> tuple[list[ObjectKey], list[int]]:
        blob_names = [self._blob_name(k) for k in keys]
        results = await asyncio.gather(
            *(self._delete_one(name) for name in blob_names),
            return_exceptions=True,
        )
        deleted_keys: list[ObjectKey] = []
        deleted_sizes: list[int] = []
        for key, blob_name, result in zip(keys, blob_names, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning(
                    "AzureBlobL2Adapter DELETE failed for %s: %s", blob_name, result
                )
                continue
            with self._lock:
                sz = self._key_sizes.pop(key, None)
                self._object_size_cache.pop(blob_name, None)
            deleted_keys.append(key)
            deleted_sizes.append(sz if sz is not None else 0)
        return deleted_keys, deleted_sizes


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


register_l2_adapter_type("azure_blob", AzureBlobL2AdapterConfig)


def _create_azure_blob_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> L2AdapterInterface:
    return AzureBlobL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("azure_blob", _create_azure_blob_adapter)

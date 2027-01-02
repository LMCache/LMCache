# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM KV Cache Connector adapter for LMCache (multi-process mode).

Implements ``LMCacheMPKvConnectorScheduler`` and
``LMCacheMPKvConnectorWorker`` — the two classes TRT-LLM's
``kv_connector_config`` requires — backed by a standalone LMCache server
reached through the configured request transport. Provides process isolation
and shared caching across
multiple TRT-LLM instances on the same node.

The KV pool tensor is shared with the server via :class:`RawCudaIPCWrapper`
because TRT-LLM's pool is allocated outside PyTorch's caching allocator
(``at::for_blob`` over ``cudaMalloc``), which makes
``UntypedStorage._share_cuda_()`` raise. The wrapper bypasses that path.
"""

# Standard
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, cast
import os
import time

# Third Party
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorScheduler,
    KvCacheConnectorWorker,
    SchedulerOutput,
)
from tensorrt_llm.bindings.internal.batch_manager import LlmRequest
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
from lmcache.v1.common.kv_format.types import LayoutHints
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.event_ipc import (
    EventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.devices.cuda.ipc_wrapper import RawCudaIPCWrapper
from lmcache.v1.transport.request_client import RequestClient

logger = init_logger(__name__)

DEFAULT_SERVER_URL = "grpc://localhost:5555"
DEFAULT_MQ_TIMEOUT: float = 300.0


def _get_server_url(llm_args: "TorchLlmArgs") -> str:
    """Resolve the server URL: connector-config field > env var > default."""
    cfg = llm_args.kv_connector_config
    if cfg is not None and cfg.server_url is not None:
        return cfg.server_url
    return os.environ.get("LMCACHE_SERVER_URL", DEFAULT_SERVER_URL)


def _resolve_chunk_size(
    req_client: RequestClient, timeout: float, block_size: int
) -> int:
    """Round the server minimum up to the TensorRT-LLM block size.

    Args:
        req_client: MP request client used to read the server minimum.
        timeout: Maximum seconds to wait for the response.
        block_size: TensorRT-LLM paged block size in tokens.

    Returns:
        The aligned effective chunk size.
    """
    server_minimum = req_client.get_chunk_size().result(timeout=timeout)
    return ((server_minimum + block_size - 1) // block_size) * block_size


@dataclass
class _BlockSpec:
    tokens: List[int]
    block_ids: List[int]
    # Token range sent to the server.
    # For loads, `end` is the cached-token boundary returned by lookup.
    # For stores, [start, end) is the chunk-aligned range whose KV is computed.
    start: int = 0
    end: Optional[int] = None
    # Tokens at the start of the range that TensorRT-LLM already holds.
    skip_first_n_tokens: int = 0


@dataclass
class _PrefillSave:
    tokens: List[int]
    # Block IDs from the prompt's first token, grown as TensorRT-LLM reports
    # more of them on later context chunks.
    block_ids: List[int]
    # Prompt tokens stored so far (chunk-aligned).
    saved_end: int = 0


@dataclass
class LMCacheMPConnectorMetadata:
    loads: dict = field(default_factory=dict)
    saves: dict = field(default_factory=dict)


class LMCacheMPKvConnectorScheduler(KvCacheConnectorScheduler):
    """TRT-LLM scheduler that routes lookup requests to an LMCache MP server."""

    def __init__(self, llm_args: TorchLlmArgs) -> None:
        super().__init__(llm_args)
        self._block_size: int = self._llm_args.kv_cache_config.tokens_per_block
        # request_id -> (all_tokens, num_matched, num_computed, cached).
        self._pending: dict = {}
        # request_id -> _PrefillSave, for a prompt whose chunk-aligned end
        # has not been stored yet (chunked prefill computes it over steps).
        self._prefill_saves: dict[int, _PrefillSave] = {}

        self._req_client: RequestClient = RequestClientFactory.create(
            _get_server_url(self._llm_args),
        )
        self._mq_timeout = float(
            os.environ.get("LMCACHE_MQ_TIMEOUT", DEFAULT_MQ_TIMEOUT)
        )

        self._chunk_size = _resolve_chunk_size(
            self._req_client, self._mq_timeout, self._block_size
        )
        logger.info(
            "LMCache MP scheduler: connected to server at %s (chunk_size=%d)",
            _get_server_url(self._llm_args),
            self._chunk_size,
        )

        # Third Party
        import tensorrt_llm

        self._rank = tensorrt_llm.mpi_rank()
        tp_size = llm_args.tensor_parallel_size
        pp_size = llm_args.pipeline_parallel_size
        self._world_size = tp_size * pp_size
        self._model_name = str(getattr(llm_args, "model", "unknown_model"))

    def _create_key(
        self,
        token_ids: List[int],
        start: int,
        end: int,
        request_id: int,
        request_configs: Optional[dict[str, int]] = None,
    ) -> IPCCacheServerKey:
        return IPCCacheServerKey.from_token_ids(
            model_name=self._model_name,
            world_size=self._world_size,
            worker_id=None,
            token_ids=token_ids,
            start=start,
            end=end,
            request_id=str(request_id),
            request_configs=request_configs,
        )

    def get_num_new_matched_tokens(
        self,
        request: LlmRequest,
        num_computed_tokens: int,
    ) -> Tuple[int, bool]:
        """Return how many additional tokens the LMCache server can provide.

        Submits a ``LOOKUP`` to the server and queries
        ``QUERY_PREFETCH_STATUS`` by ``request_id`` to read the result.
        ``LOOKUP`` returns ``None`` on the server protocol — the prefetch
        is tracked server-side keyed by ``request_id``.
        """
        t0 = time.perf_counter()

        if num_computed_tokens % self._block_size != 0:
            self._pending[request.request_id] = ([], 0, 0, 0)
            return 0, False

        all_tokens = list(request.get_tokens(0))

        max_block_aligned = (len(all_tokens) // self._block_size) * self._block_size
        if num_computed_tokens >= max_block_aligned:
            self._pending[request.request_id] = (all_tokens, 0, 0, 0)
            return 0, False

        aligned_end = (len(all_tokens) // self._chunk_size) * self._chunk_size
        key = self._create_key(
            all_tokens,
            start=0,
            end=aligned_end,
            request_id=request.request_id,
            # TensorRT-LLM's prefix-cache hit, for the server's KV load policy.
            request_configs={
                "lmcache.hint.engine_computed_tokens": num_computed_tokens
            },
        ).no_worker_id_version()

        t1 = time.perf_counter()

        try:
            self._req_client.lookup(key, 1).result(timeout=self._mq_timeout)
            status = self._req_client.query_prefetch_status(
                str(request.request_id)
            ).result(timeout=self._mq_timeout)
            cached_tokens = status.restorable_hit_tokens or 0
        except Exception as e:
            logger.warning("LMCache MP scheduler: lookup failed: %s", e)
            self._pending[request.request_id] = (all_tokens, 0, 0, 0)
            return 0, False

        t2 = time.perf_counter()

        new_matched = max(0, cached_tokens - num_computed_tokens)
        new_matched = (new_matched // self._block_size) * self._block_size

        # ``LOOKUP`` acquires read locks on chunks in [0, cached_tokens).
        # TRT-LLM already has [0, num_computed_tokens), so those chunks
        # will never be retrieved — release their locks (chunk-aligned)
        # to avoid holding them until TTL expiry.
        overlap_end = min(cached_tokens, num_computed_tokens)
        overlap_end = (overlap_end // self._chunk_size) * self._chunk_size
        if overlap_end > 0:
            free_key = self._create_key(
                all_tokens,
                start=0,
                end=overlap_end,
                request_id=request.request_id,
            ).no_worker_id_version()
            try:
                self._req_client.free_lookup_locks(free_key, 1)
            except Exception as e:
                logger.warning("LMCache MP scheduler: free_lookup_locks failed: %s", e)

        self._pending[request.request_id] = (
            all_tokens,
            new_matched,
            num_computed_tokens,
            cached_tokens,
        )

        logger.debug(
            "LMCache MP scheduler: req %d lookup=%.3fms total=%.3fms "
            "trt_matched=%d lmcache_cached=%d new_matched=%d",
            request.request_id,
            (t2 - t1) * 1000,
            (time.perf_counter() - t0) * 1000,
            num_computed_tokens,
            cached_tokens,
            new_matched,
        )
        return new_matched, False

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> LMCacheMPConnectorMetadata:
        """Build per-request load/save specs from pending lookup results."""
        meta = LMCacheMPConnectorMetadata()

        for req in scheduler_output.new_requests:
            # A request is new once per allocation. State from an earlier
            # allocation names blocks that may now belong to another request.
            self._prefill_saves.pop(req.request_id, None)
            if req.request_id not in self._pending:
                continue

            all_tokens, num_matched, num_computed, cached = self._pending[
                req.request_id
            ]
            block_ids: List[int] = list(req.new_block_ids)
            num_computed_blocks = req.computed_position // self._block_size

            if num_matched > 0:
                # The lookup left [start, cached) locked: it released the
                # whole chunks inside TensorRT-LLM's prefix. Retrieve exactly
                # that range so each lock is released once, and skip the
                # tokens TensorRT-LLM already holds in its first chunk.
                start = num_computed // self._chunk_size * self._chunk_size
                first_block = start // self._block_size
                end_block = -(-cached // self._block_size)
                meta.loads[req.request_id] = _BlockSpec(
                    tokens=all_tokens,
                    block_ids=block_ids[first_block:end_block],
                    start=start,
                    end=cached,
                    skip_first_n_tokens=num_computed - start,
                )

            # After this step's forward pass, KV is valid for TensorRT-LLM's
            # prefix, the LMCache load and this step's context chunk. With
            # chunked prefill that is less than the prompt, and the blocks
            # past it are allocated but not written yet.
            computed_end = req.computed_position + num_matched
            computed_end += req.num_scheduled_tokens
            save_start = max(num_computed_blocks, num_matched // self._block_size)
            # Keep the state even if this step completes no block, so that
            # the following steps still store the prompt.
            if len(all_tokens) // self._block_size > save_start:
                save = _PrefillSave(tokens=all_tokens, block_ids=block_ids)
                self._prefill_saves[req.request_id] = save
                self._schedule_save(meta, req.request_id, save, computed_end)

        for req in scheduler_output.cached_requests:
            if req.request_id not in self._prefill_saves:
                continue
            save = self._prefill_saves[req.request_id]
            save.block_ids.extend(req.new_block_ids)
            self._schedule_save(
                meta,
                req.request_id,
                save,
                req.computed_position + req.num_scheduled_tokens,
            )

        self._pending.clear()
        return meta

    def request_finished(self, request: LlmRequest, cache_block_ids: List[int]) -> bool:
        """Notify the server so it can clean up per-request state.

        Saves are synchronous in this adapter, so we never need to defer
        deallocation — return ``False``. We still call ``END_SESSION`` to
        release the server-side token-hash/session state for the request.
        """
        self._prefill_saves.pop(request.request_id, None)
        try:
            self._req_client.end_session(str(request.request_id))
        except Exception as e:
            logger.warning("LMCache MP scheduler: end_session failed: %s", e)
        return False

    def update_state_after_alloc(
        self, request: LlmRequest, block_ids: List[int]
    ) -> None:
        """No-op — block IDs are captured in :meth:`build_connector_meta`."""
        pass

    def request_reset(self, request: LlmRequest) -> None:
        """Drop the prefill state of a request whose allocation was released.

        TensorRT-LLM may give the released blocks to another request before
        this one runs again, so the recorded block IDs are no longer its own.
        """
        self._prefill_saves.pop(request.request_id, None)

    def _schedule_save(
        self,
        meta: LMCacheMPConnectorMetadata,
        request_id: int,
        save: _PrefillSave,
        computed_end: int,
    ) -> None:
        """Store the prompt chunks completed by this step, if any.

        Args:
            meta: Metadata of this step; receives the save.
            request_id: The request whose prompt is being stored.
            save: The request's prefill save state; advanced in place.
            computed_end: Tokens whose KV is valid after this step.
        """
        chunk = self._chunk_size
        prompt_end = len(save.tokens) // chunk * chunk
        reported = len(save.block_ids) * self._block_size
        end = min(computed_end, reported, prompt_end) // chunk * chunk
        if end > save.saved_end:
            meta.saves[request_id] = _BlockSpec(
                tokens=save.tokens,
                block_ids=save.block_ids[
                    save.saved_end // self._block_size : end // self._block_size
                ],
                start=save.saved_end,
                end=end,
            )
            save.saved_end = end
        if save.saved_end >= prompt_end:
            del self._prefill_saves[request_id]


class LMCacheMPKvConnectorWorker(KvCacheConnectorWorker):
    """TRT-LLM worker that routes store/retrieve to an LMCache MP server."""

    def __init__(self, llm_args: TorchLlmArgs) -> None:
        super().__init__(llm_args)
        self._block_size: int = self._llm_args.kv_cache_config.tokens_per_block

        self._req_client: RequestClient = RequestClientFactory.create(
            _get_server_url(self._llm_args),
        )
        self._mq_timeout = float(
            os.environ.get("LMCACHE_MQ_TIMEOUT", DEFAULT_MQ_TIMEOUT)
        )

        self._instance_id = os.getpid()
        self._registered = False
        self._device: torch.device | None = None
        self._event_backend: EventIPCBackend | None = None

        # Third Party
        import tensorrt_llm

        self._rank = tensorrt_llm.mpi_rank()
        tp_size = llm_args.tensor_parallel_size
        pp_size = llm_args.pipeline_parallel_size
        self._world_size = tp_size * pp_size
        self._model_name = str(getattr(llm_args, "model", "unknown_model"))

        self._chunk_size = _resolve_chunk_size(
            self._req_client, self._mq_timeout, self._block_size
        )

    def _create_key(
        self,
        token_ids: List[int],
        request_id: int,
        start: int = 0,
        end: Optional[int] = None,
    ) -> IPCCacheServerKey:
        if end is None:
            end = (len(token_ids) // self._chunk_size) * self._chunk_size
        return IPCCacheServerKey.from_token_ids(
            model_name=self._model_name,
            world_size=self._world_size,
            worker_id=self._rank,
            token_ids=token_ids,
            start=start,
            end=end,
            request_id=str(request_id),
        )

    def register_kv_caches(self, kv_cache_tensor: torch.Tensor) -> None:
        """Register the KV pool with the LMCache server via raw CUDA IPC.

        TRT-LLM provides a 4-D pool tensor
        ``[NB, NL, 2, NH * BS * HS]``. The server reshapes it to 6-D
        ``[NB, NL, 2, NH, BS, HS]`` from the ``layout_hints`` so format
        detection lands on ``NB_NL_TWO_NH_BS_HS``.
        """
        if self._registered:
            logger.info("LMCache MP worker: KV caches already registered")
            return

        # Third Party
        from transformers import AutoConfig

        hf_config = AutoConfig.from_pretrained(self._model_name)
        head_dim = getattr(
            hf_config,
            "head_dim",
            hf_config.hidden_size // hf_config.num_attention_heads,
        )
        num_kv_heads = getattr(
            hf_config, "num_key_value_heads", hf_config.num_attention_heads
        )
        tp_size = self._llm_args.tensor_parallel_size
        num_kv_heads = num_kv_heads // tp_size

        _, _, _, block_size_flat = kv_cache_tensor.shape
        tokens_per_block = block_size_flat // (num_kv_heads * head_dim)

        wrapped = [RawCudaIPCWrapper(kv_cache_tensor)]

        layout_hints: LayoutHints = {
            "kv_layout": "HND",
            "num_kv_heads": num_kv_heads,
            "tokens_per_block": tokens_per_block,
            "head_dim": head_dim,
        }

        event_backend = get_event_ipc_backend(kv_cache_tensor.device)
        event_backend.check_event_support(kv_cache_tensor.device)

        future = self._req_client.register_kv_cache(
            self._instance_id,
            cast(KVCache, wrapped),
            self._model_name,
            self._world_size,
            EngineType.TRTLLM,
            layout_hints,
            [],
            None,
            self._chunk_size,
        )

        try:
            future.result(timeout=self._mq_timeout)
            self._registered = True
            self._device = kv_cache_tensor.device
            self._event_backend = event_backend
            logger.info(
                "LMCache MP worker: registered KV caches "
                "(tensor_shape=%s, NH=%d, BS=%d, HS=%d)",
                list(kv_cache_tensor.shape),
                num_kv_heads,
                tokens_per_block,
                head_dim,
            )
        except TimeoutError:
            logger.error(
                "LMCache MP worker: KV cache registration timed out after %ss",
                self._mq_timeout,
            )

    def start_load_kv(self, stream: torch_dev.Stream) -> None:
        """Send ``RETRIEVE`` requests for each pending load."""
        meta: Optional[LMCacheMPConnectorMetadata] = self._metadata
        if meta is None or not meta.loads:
            return

        t0 = time.perf_counter()
        event = self._create_and_record_event(stream)

        for req_id, spec in meta.loads.items():
            if not spec.tokens or not spec.block_ids:
                continue

            key = self._create_key(spec.tokens, req_id, spec.start, spec.end)
            try:
                raw_future = self._req_client.retrieve(
                    key,
                    self._instance_id,
                    [spec.block_ids],
                    self._export_event(event),
                    spec.skip_first_n_tokens,
                )
                raw_future.retain_reference(event)
                success = raw_future.to_device_future(
                    device=self._device,
                    event_backend=self._event_backend,
                ).result(timeout=self._mq_timeout)
            except Exception as e:
                logger.error(
                    "LMCache MP worker: retrieve failed for req %d: %s",
                    req_id,
                    e,
                )
                raise RuntimeError(
                    f"LMCache MP worker retrieve failed for request {req_id}"
                ) from e

            if not success:
                raise RuntimeError(
                    "LMCache MP worker retrieve returned False for request "
                    f"{req_id}; refusing to use unloaded KV blocks"
                )

        logger.debug(
            "LMCache MP worker: start_load_kv retrieve=%.3fms num_loads=%d",
            (time.perf_counter() - t0) * 1000,
            len(meta.loads),
        )

    def wait_for_layer_load(self, layer_idx: int, stream: torch_dev.Stream) -> None:
        """No-op — server synchronizes via CUDA IPC events."""
        pass

    def save_kv_layer(self, layer_idx: int, stream: torch_dev.Stream) -> None:
        """No-op — saves are batched in :meth:`wait_for_save`."""
        pass

    def wait_for_save(self, stream: torch_dev.Stream) -> None:
        """Send ``STORE`` requests for each pending save."""
        meta: Optional[LMCacheMPConnectorMetadata] = self._metadata
        if meta is None or not meta.saves:
            return

        t0 = time.perf_counter()
        event = self._create_and_record_event(stream)

        for req_id, spec in meta.saves.items():
            if not spec.tokens or not spec.block_ids:
                continue

            key = self._create_key(spec.tokens, req_id, spec.start, spec.end)
            try:
                raw_future = self._req_client.store(
                    key,
                    self._instance_id,
                    [spec.block_ids],
                    self._export_event(event),
                )
                raw_future.retain_reference(event)
                success = raw_future.to_device_future(
                    device=self._device,
                    event_backend=self._event_backend,
                ).result(timeout=self._mq_timeout)
                if not success:
                    logger.warning(
                        "LMCache MP worker: store returned False for req %d",
                        req_id,
                    )
            except Exception as e:
                logger.warning(
                    "LMCache MP worker: store failed for req %d: %s",
                    req_id,
                    e,
                )

        logger.debug(
            "LMCache MP worker: wait_for_save store=%.3fms num_saves=%d",
            (time.perf_counter() - t0) * 1000,
            len(meta.saves),
        )

    def get_finished(
        self,
        finished_gen_req_ids: List[int],
        started_loading_req_ids: List[int],
    ) -> Tuple[List[int], List[int]]:
        """All operations are synchronous — nothing is ever pending."""
        return [], []

    def _create_and_record_event(self, stream: object) -> object:
        """Create and record an event for the registered KV cache device."""
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache MP worker: KV caches must be registered before "
                "submitting transfer requests"
            )
        event = self._event_backend.create_event(self._device)
        self._event_backend.record_event(event, stream)
        return event

    def _export_event(self, event: object) -> bytes:
        """Export ``event`` with the backend selected at registration."""
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache MP worker: KV caches must be registered before "
                "submitting transfer requests"
            )
        return self._event_backend.export_event(event, self._device)

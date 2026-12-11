# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses and CLI-arg parsing for ``lmcache bench engine``."""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import argparse
import json
import os
import urllib.error
import urllib.request

try:
    # Third Party
    from openai import OpenAI
except ModuleNotFoundError as exc:
    if exc.name != "openai":
        raise
    OpenAI = None  # type: ignore[assignment]

# First Party
from lmcache.cli.http import UNAUTHORIZED_HINT, lmcache_auth_headers
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_GB = 1024**3


class WarmupPolicy(str, Enum):
    """Whether the workload runs its warmup phase before the measured run.

    Subclasses ``str`` so the value lands in the JSON summary
    (``bench_summary.json``) as a plain ``"run"`` / ``"skip"`` string.

    Attributes:
        RUN: Run warmup, then discard its stats and start the benchmark.
        SKIP: Go straight to the benchmark, leaving the engine and the KV
            cache in whatever state the run starts in.  The first requests
            then pay any first-request cost and see a cold cache.
    """

    RUN = "run"
    SKIP = "skip"


@dataclass
class EngineBenchConfig:
    """Top-level config produced from CLI args, interactive mode, or saved config.

    Contains only general benchmark parameters. Workload-specific configs
    (e.g., ``LongDocQAConfig``) live in their respective workload modules
    and are resolved by the workload factory.

    ``max_retries`` limits SDK retries per engine request (including warmup)
    and defaults to zero so benchmark traffic is not silently amplified.
    """

    engine_url: str
    model: str
    workload: str
    kv_cache_volume_gb: float
    tokens_per_gb_kvcache: int
    seed: int
    output_dir: str
    export_csv: bool
    export_json: bool
    quiet: bool
    ignore_eos: bool = False
    warmup_policy: WarmupPolicy = WarmupPolicy.RUN
    max_retries: int = 0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if not self.engine_url:
            raise ValueError("engine_url must be non-empty")
        if self.kv_cache_volume_gb <= 0:
            raise ValueError(
                f"kv_cache_volume_gb must be positive, got {self.kv_cache_volume_gb}"
            )
        if self.tokens_per_gb_kvcache <= 0:
            raise ValueError(
                f"tokens_per_gb_kvcache must be positive, "
                f"got {self.tokens_per_gb_kvcache}"
            )


def auto_detect_model(engine_url: str) -> str:
    """Fetch the first model ID from the engine's ``/v1/models`` endpoint.

    Args:
        engine_url: Base URL of the inference engine (e.g.,
            ``http://localhost:8000``).

    Returns:
        The model ID string.

    Raises:
        RuntimeError: If the optional OpenAI dependency is unavailable, the
            engine is unreachable, or the engine returns no models.
    """
    base_url = engine_url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        base_url = f"http://{base_url}"
    if not base_url.endswith("/v1"):
        base_url += "/v1"

    api_key = os.getenv("OPENAI_API_KEY", "sk-dummy")
    logger.debug("Auto-detecting model from %s/models", base_url)

    if OpenAI is None:
        raise RuntimeError(
            "lmcache bench engine requires the optional 'openai' package. "
            "Install it with `pip install openai`."
        )

    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        models = client.models.list()
    except Exception as e:
        raise RuntimeError(f"Failed to fetch models from {base_url}/models: {e}") from e

    if not models.data:
        raise RuntimeError(
            f"No models returned by {base_url}/models; pass --model explicitly."
        )

    model_id = models.data[0].id
    logger.debug("Auto-detected model: %s", model_id)
    return model_id


def _fetch_lmcache_status(
    lmcache_url: str, headers: Mapping[str, str] | None = None
) -> dict:
    """Fetch ``/status`` from the LMCache HTTP server.

    Args:
        lmcache_url: URL of the LMCache HTTP server.
        headers: Request headers, such as the API key's ``Authorization``.

    Returns:
        Parsed JSON response.

    Raises:
        RuntimeError: If the server is unreachable or requires an API key.
    """
    url = lmcache_url.rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    status_url = f"{url}/status"

    logger.debug("Fetching LMCache status from %s", status_url)

    try:
        req = urllib.request.Request(status_url, headers=dict(headers or {}))
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise RuntimeError(
                f"LMCache server at {status_url} returned 401: {UNAUTHORIZED_HINT}"
            ) from e
        raise RuntimeError(
            f"Cannot connect to LMCache server at {status_url}: {e}"
        ) from e
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(
            f"Cannot connect to LMCache server at {status_url}: {e}"
        ) from e


def _find_model_meta(
    gpu_meta: dict,
    model_name: str,
) -> dict:
    """Find the GPU metadata entry matching *model_name*.

    Args:
        gpu_meta: The ``cache_context_meta`` dict from ``/status``.
        model_name: Model name to match.

    Returns:
        The matching GPU metadata dict.

    Raises:
        RuntimeError: If no entry matches *model_name*.
    """
    for meta in gpu_meta.values():
        if meta.get("model_name") == model_name:
            return meta

    available = sorted({m.get("model_name", "?") for m in gpu_meta.values()})
    raise RuntimeError(
        f"Model {model_name!r} not found on LMCache server. "
        f"Available: {', '.join(available)}"
    )


def server_runs_blend_module(
    lmcache_url: str, headers: Mapping[str, str] | None = None
) -> bool:
    """Report whether the LMCache server loaded the blend module.

    Detected by the presence of ``active_cb_lookups`` in ``/status``, which
    only :mod:`lmcache.v1.multiprocess.modules.blend` emits.  Two fields that
    look like they would answer this do not: ``engine_type`` is
    ``self.__class__.__name__`` and reads ``MPCacheServer`` for both engines,
    and nothing in the codebase writes ``cb_gpu_context_meta``.  Tracked
    upstream in #5589; switch to the reported engine once that lands.

    This is a necessary but not sufficient condition for blended reuse -- it
    says the server can blend, not that vLLM is driving it through
    ``CBKVConnector``.  Confirm the end-to-end path by checking which lookup
    counter family moves once traffic has run.

    Args:
        lmcache_url: URL of the LMCache HTTP server.
        headers: Request headers, such as the API key's ``Authorization``.

    Returns:
        True when the server reports the blend module.

    Raises:
        RuntimeError: If the server is unreachable or requires an API key.
    """
    return "active_cb_lookups" in _fetch_lmcache_status(lmcache_url, headers)


def resolve_l1_capacity_gb(
    lmcache_url: str, headers: Mapping[str, str] | None = None
) -> float:
    """Query the LMCache server for the configured host-memory capacity.

    Reads ``storage_manager.l1_manager.memory_total_bytes`` from ``/status``.
    Workloads that size themselves against the cache need the real capacity,
    not a figure the user retyped; a mistyped value silently produces a
    working set that never exceeds L1, and a run that does no L2 I/O at all.

    Args:
        lmcache_url: URL of the LMCache HTTP server.
        headers: Request headers, such as the API key's ``Authorization``.

    Returns:
        Configured L1 capacity in GB.

    Raises:
        RuntimeError: If the server is unreachable or requires an API key,
            or ``/status`` does not report an L1 capacity.
    """
    data = _fetch_lmcache_status(lmcache_url, headers)
    total = (
        data.get("storage_manager", {}).get("l1_manager", {}).get("memory_total_bytes")
    )
    if total is None:
        # Older servers report it directly on storage_manager.
        total = data.get("storage_manager", {}).get("memory_total_bytes")
    if not isinstance(total, (int, float)) or total <= 0:
        raise RuntimeError(
            f"LMCache at {lmcache_url} did not report an L1 capacity "
            f"(storage_manager.l1_manager.memory_total_bytes). Pass an "
            f"explicit pool size instead."
        )
    capacity_gb = float(total) / (1024**3)
    logger.debug("Resolved L1 capacity %.2f GB from %s", capacity_gb, lmcache_url)
    return capacity_gb


def resolve_tokens_per_gb(
    lmcache_url: str, model_name: str, headers: Mapping[str, str] | None = None
) -> int:
    """Query the LMCache server and compute tokens per GB of KV cache.

    Fetches ``/status``, finds the model entry matching
    *model_name*, and computes::

        global_bytes_per_token = cache_size_per_token * world_size
        tokens_per_gb = (1024**3) // global_bytes_per_token

    ``cache_size_per_token`` is rank-local, so it must be multiplied
    by ``world_size`` for tensor-parallel models.

    Args:
        lmcache_url: URL of the LMCache HTTP server.
        model_name: Model name to look up (must match a model served
            by the LMCache server).
        headers: Request headers, such as the API key's ``Authorization``.

    Returns:
        tokens_per_gb_kvcache value.

    Raises:
        RuntimeError: If the server is unreachable or requires an API key,
            the model is not found, or the layout is missing required fields.
    """
    data = _fetch_lmcache_status(lmcache_url, headers)

    gpu_meta = data.get("cache_context_meta", {})
    if not gpu_meta:
        # CB-only deployments (engine_type="blend") populate
        # cb_gpu_context_meta instead of cache_context_meta.
        gpu_meta = data.get("cb_gpu_context_meta", {})
    if not gpu_meta:
        raise RuntimeError(
            "No model info returned by LMCache server; "
            "is the server running with a model loaded?"
        )

    meta = _find_model_meta(gpu_meta, model_name)
    layout = meta.get("kv_cache_layout")
    if not layout:
        raise RuntimeError(f"No kv_cache_layout for model {model_name!r}")

    cache_size_per_token = layout.get("cache_size_per_token")
    if cache_size_per_token is None:
        raise RuntimeError(
            f"cache_size_per_token not available for model "
            f"{model_name!r}; is the LMCache server up to date?"
        )

    world_size = meta.get("world_size", 1)
    global_bytes_per_token = cache_size_per_token * world_size
    tokens_per_gb = _GB // global_bytes_per_token

    logger.info(
        "Resolved from LMCache: model=%s, "
        "cache_size_per_token=%d bytes (rank-local), "
        "world_size=%d -> %d bytes/token (global) -> %d tokens/GB",
        model_name,
        cache_size_per_token,
        world_size,
        global_bytes_per_token,
        tokens_per_gb,
    )
    return tokens_per_gb


def parse_args_to_config(args: argparse.Namespace) -> EngineBenchConfig:
    """Convert parsed CLI arguments into a fully-resolved EngineBenchConfig.

    Handles model auto-detection and tokens-per-GB resolution from the
    LMCache server when ``--lmcache-url`` is provided.

    Args:
        args: Parsed argparse Namespace from the bench engine subcommand.

    Returns:
        A fully-resolved EngineBenchConfig.
    """
    model = args.model if args.model else auto_detect_model(args.engine_url)

    tokens_per_gb = args.tokens_per_gb_kvcache
    if tokens_per_gb is None:
        lmcache_url = getattr(args, "lmcache_url", None)
        if lmcache_url is not None:
            tokens_per_gb = resolve_tokens_per_gb(
                lmcache_url, model, lmcache_auth_headers(args)
            )
        else:
            raise ValueError(
                "--tokens-per-gb-kvcache is required when --lmcache-url is not set"
            )

    return EngineBenchConfig(
        engine_url=args.engine_url,
        model=model,
        workload=args.workload,
        kv_cache_volume_gb=args.kv_cache_volume,
        tokens_per_gb_kvcache=tokens_per_gb,
        seed=args.seed,
        output_dir=args.output_dir,
        export_csv=not args.no_csv,
        export_json=args.json,
        quiet=args.quiet,
        ignore_eos=args.ignore_eos,
        max_retries=getattr(args, "max_retries", None) or 0,
        warmup_policy=(
            WarmupPolicy.SKIP if getattr(args, "no_warmup", False) else WarmupPolicy.RUN
        ),
    )

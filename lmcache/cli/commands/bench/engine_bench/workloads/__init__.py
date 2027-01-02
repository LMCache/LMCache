# SPDX-License-Identifier: Apache-2.0
"""Workload definitions and factory for ``lmcache bench engine``.

Each workload module defines its own config dataclass and workload
class. The ``create_workload`` factory selects the right workload
based on ``EngineBenchConfig.workload``, resolves the workload-specific
config from CLI args, and returns the workload instance.
"""

# Standard
import argparse
import os

# First Party
from lmcache.cli.commands.bench.engine_bench.config import (
    EngineBenchConfig,
    resolve_l1_capacity_gb,
    server_runs_blend_module,
)
from lmcache.cli.commands.bench.engine_bench.progress import ProgressMonitor
from lmcache.cli.commands.bench.engine_bench.request_sender import (
    RequestSender,
)
from lmcache.cli.commands.bench.engine_bench.stats import StatsCollector
from lmcache.cli.commands.bench.engine_bench.workloads.base import BaseWorkload
from lmcache.cli.commands.bench.engine_bench.workloads.kv_tier_pressure import (
    KVTierPressureConfig,
    KVTierPressureWorkload,
)
from lmcache.cli.commands.bench.engine_bench.workloads.long_doc_permutator import (
    LongDocPermutatorConfig,
    LongDocPermutatorWorkload,
)
from lmcache.cli.commands.bench.engine_bench.workloads.long_doc_qa import (
    LongDocQAConfig,
    LongDocQAWorkload,
)
from lmcache.cli.commands.bench.engine_bench.workloads.multi_round_chat import (
    MultiRoundChatConfig,
    MultiRoundChatWorkload,
)
from lmcache.cli.commands.bench.engine_bench.workloads.prefix_suffix_tuner import (
    PrefixSuffixTunerConfig,
    PrefixSuffixTunerWorkload,
)
from lmcache.cli.commands.bench.engine_bench.workloads.rag_qa_quality import (
    DEFAULT_DOC_ALIGN_TOKENS,
    RagQaQualityConfig,
    RagQaQualityWorkload,
    parse_template_kwargs,
)
from lmcache.cli.commands.bench.engine_bench.workloads.random_prefill import (
    RandomPrefillConfig,
    RandomPrefillWorkload,
)
from lmcache.cli.http import lmcache_auth_headers
from lmcache.v1.common.logging import init_logger

__all__ = [
    "DEFAULT_DOC_ALIGN_TOKENS",
    "BaseWorkload",
    "LongDocPermutatorConfig",
    "LongDocPermutatorWorkload",
    "KVTierPressureConfig",
    "KVTierPressureWorkload",
    "LongDocQAConfig",
    "LongDocQAWorkload",
    "MultiRoundChatConfig",
    "MultiRoundChatWorkload",
    "PrefixSuffixTunerConfig",
    "PrefixSuffixTunerWorkload",
    "RagQaQualityConfig",
    "RagQaQualityWorkload",
    "RandomPrefillConfig",
    "RandomPrefillWorkload",
    "create_workload",
    "parse_template_kwargs",
    "validate_max_output_length_supported",
]

logger = init_logger(__name__)

_WORKLOAD_NAMES = (
    "kv-tier-pressure",
    "long-doc-permutator",
    "long-doc-qa",
    "multi-round-chat",
    "prefix-suffix-tuner",
    "rag-qa-quality",
    "random-prefill",
)

# Workloads that expose a user-configurable max output length, each via its own
# flag (``--ldqa-max-output-length`` / ``--mrc-output-length`` /
# ``--ldp-max-output-length`` / ``--ktp-max-output-length``).
_WORKLOADS_WITH_MAX_OUTPUT_LENGTH: frozenset[str] = frozenset(
    {"long-doc-permutator", "long-doc-qa", "kv-tier-pressure", "multi-round-chat"}
)


def validate_max_output_length_supported(workload: str) -> None:
    """Validate that a max output length can be specified for ``workload``.

    Only workloads with a max-output-length parameter
    (``long-doc-permutator``, ``long-doc-qa``, ``kv-tier-pressure``,
    ``multi-round-chat``) support setting it; every other workload fixes its
    generation length internally, so requesting one is rejected.

    Args:
        workload: The selected workload name (``EngineBenchConfig.workload``).

    Raises:
        ValueError: If ``workload`` has no max-output-length parameter.
    """
    if workload in _WORKLOADS_WITH_MAX_OUTPUT_LENGTH:
        return
    supported = ", ".join(sorted(_WORKLOADS_WITH_MAX_OUTPUT_LENGTH))
    raise ValueError(
        f"max output length cannot be specified for the {workload!r} workload: "
        f"it has no max-output-length parameter. Supported workloads: {supported}."
    )


def create_workload(
    config: EngineBenchConfig,
    args: argparse.Namespace,
    request_sender: RequestSender,
    stats_collector: StatsCollector,
    progress_monitor: ProgressMonitor,
) -> BaseWorkload:
    """Resolve workload-specific config and create the workload instance.

    Dispatches on ``config.workload`` to the appropriate workload module,
    resolves the workload-specific config from ``args`` and ``config``,
    and returns the workload instance ready to ``run()``.

    Args:
        config: Fully-resolved general benchmark config.
        args: Raw CLI args namespace (contains workload-specific flags).
        request_sender: Shared request sender instance.
        stats_collector: Shared stats collector instance.
        progress_monitor: Shared progress monitor instance.

    Returns:
        A concrete BaseWorkload instance.

    Raises:
        ValueError: If the workload name is not recognized.
    """
    if config.tokens_per_gb_kvcache is None:
        raise ValueError(f"{config.workload} requires KV capacity")
    if config.workload == "long-doc-permutator":
        ldp_workload_config = LongDocPermutatorConfig.resolve(
            num_contexts=args.ldp_num_contexts,
            context_length=args.ldp_context_length,
            system_prompt_length=args.ldp_system_prompt_length,
            num_permutations=args.ldp_num_permutations,
            vocab_size=8000,
            num_inflight_requests=args.ldp_num_inflight_requests,
            max_output_length=args.ldp_max_output_length,
        )
        return LongDocPermutatorWorkload(
            config=ldp_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
            model_name=config.model,
        )

    if config.workload == "kv-tier-pressure":
        # Query the server for its real L1 capacity so the pool can be sized
        # against the cache rather than against a figure the user retyped.
        # Only needed when no explicit pool size was given.
        lmcache_url = getattr(args, "lmcache_url", None) or ""
        lmcache_headers = lmcache_auth_headers(args) if lmcache_url else {}
        l1_capacity_gb = 0.0
        if not args.ktp_pool_size and lmcache_url:
            try:
                l1_capacity_gb = resolve_l1_capacity_gb(lmcache_url, lmcache_headers)
            except RuntimeError as exc:
                logger.warning("Could not read L1 capacity: %s", exc)
        # A cheap early signal only. The server reporting the blend module
        # does not mean vLLM is driving it through CBKVConnector, and the
        # fields that look authoritative are not: engine_type is the server
        # class name (MPCacheServer for both engines) and nothing writes
        # cb_gpu_context_meta. The real check is which lookup counter family
        # moves during warm-up, which the workload does itself once traffic
        # has run -- so warn here, do not refuse.
        if lmcache_url and args.ktp_docs_per_request > 1:
            try:
                runs_blend = server_runs_blend_module(lmcache_url, lmcache_headers)
            except RuntimeError as exc:
                logger.warning("Could not read the server status: %s", exc)
            else:
                if not runs_blend:
                    logger.warning(
                        "The LMCache server at %s does not report the blend "
                        "module, and --ktp-docs-per-request is %d. Each "
                        "request concatenates a random subset of the pool in "
                        "random order, which a prefix-chained cache cannot "
                        "reuse. The run will stop after warm-up if blended "
                        "reuse is not confirmed; pass "
                        "--ktp-docs-per-request 1 for the non-blend path.",
                        lmcache_url,
                        args.ktp_docs_per_request,
                    )
        ktp_workload_config = KVTierPressureConfig.resolve(
            pool_size=args.ktp_pool_size or 0,
            l1_capacity_gb=l1_capacity_gb,
            tokens_per_gb_kvcache=config.tokens_per_gb_kvcache,
            overflow_factor=args.ktp_overflow_factor,
            docs_per_request=args.ktp_docs_per_request,
            context_length=args.ktp_context_length,
            system_prompt_length=args.ktp_system_prompt_length,
            num_requests=args.ktp_num_requests,
            access_skew=args.ktp_access_skew,
            vocab_size=8000,
            num_inflight_requests=args.ktp_num_inflight_requests,
            max_output_length=args.ktp_max_output_length,
        )
        return KVTierPressureWorkload(
            config=ktp_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
            model_name=config.model,
            lmcache_url=lmcache_url,
            lmcache_headers=lmcache_headers,
        )

    if config.workload == "long-doc-qa":
        ld_workload_config = LongDocQAConfig.resolve(
            kv_cache_volume_gb=config.kv_cache_volume_gb,
            tokens_per_gb_kvcache=config.tokens_per_gb_kvcache,
            document_length=args.ldqa_document_length,
            query_per_document=args.ldqa_query_per_document,
            shuffle_policy=args.ldqa_shuffle_policy,
            num_inflight_requests=args.ldqa_num_inflight_requests,
            max_output_length=args.ldqa_max_output_length,
        )
        return LongDocQAWorkload(
            config=ld_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
        )

    if config.workload == "multi-round-chat":
        mr_workload_config = MultiRoundChatConfig.resolve(
            kv_cache_volume_gb=config.kv_cache_volume_gb,
            tokens_per_gb_kvcache=config.tokens_per_gb_kvcache,
            shared_prompt_length=args.mrc_shared_prompt_length,
            chat_history_length=args.mrc_chat_history_length,
            user_input_length=args.mrc_user_input_length,
            output_length=args.mrc_output_length,
            qps=args.mrc_qps,
            duration=args.mrc_duration,
        )
        return MultiRoundChatWorkload(
            config=mr_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
        )

    if config.workload == "prefix-suffix-tuner":
        psf_workload_config = PrefixSuffixTunerConfig.resolve(
            tokens_per_gb_kvcache=config.tokens_per_gb_kvcache,
            context_length=args.psf_context_length,
            prefix_ratio=args.psf_prefix_ratio,
            thrash=args.psf_thrash,
        )
        return PrefixSuffixTunerWorkload(
            config=psf_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
            model_name=config.model,
        )

    if config.workload == "rag-qa-quality":
        rag_workload_config = RagQaQualityConfig.resolve(
            dataset=args.rag_dataset,
            num_samples=args.rag_num_samples,
            max_output_length=args.rag_max_output_length,
            doc_align_tokens=args.rag_doc_align_tokens,
            template_kwargs=parse_template_kwargs(args.rag_template_kwargs),
            output_path=args.rag_output
            or os.path.join(config.output_dir, "rag_qa_quality.json"),
        )
        return RagQaQualityWorkload(
            config=rag_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            model_name=config.model,
            seed=config.seed,
        )

    if config.workload == "random-prefill":
        rp_workload_config = RandomPrefillConfig.resolve(
            request_length=args.rp_request_length,
            num_requests=args.rp_num_requests,
        )
        return RandomPrefillWorkload(
            config=rp_workload_config,
            request_sender=request_sender,
            stats_collector=stats_collector,
            progress_monitor=progress_monitor,
            seed=config.seed,
        )

    raise ValueError(
        f"Unknown workload {config.workload!r}. Available: {', '.join(_WORKLOAD_NAMES)}"
    )

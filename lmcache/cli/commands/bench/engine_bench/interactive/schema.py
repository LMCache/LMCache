# SPDX-License-Identifier: Apache-2.0
"""Centralized config item definitions for interactive configuration.

Each ``ConfigItem`` declaratively describes one configurable parameter:
its key, display name, description, input type, default, and when it
should be shown.  The ``ALL_ITEMS`` list is the single source of truth
for descriptions, ordering, and defaults.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# First Party
from lmcache.cli.commands.bench.engine_bench.workloads.rag_qa_quality import (
    DEFAULT_DOC_ALIGN_TOKENS,
)

# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

PHASE_REQUIRED = 1
PHASE_GENERAL = 2
PHASE_WORKLOAD = 3


# ---------------------------------------------------------------------------
# ConfigItem
# ---------------------------------------------------------------------------


@dataclass
class ConfigItem:
    """Declarative description of a single configurable parameter.

    Attributes:
        key: State dict key (matches argparse attr name, e.g., ``"engine_url"``).
        display_name: Heading shown in the prompt.
        description: One-sentence explanation shown below the heading.
        input_type: One of ``"text"``, ``"int"``, ``"float"``, ``"bool"``,
            ``"choice"``.
        default: Default value.  ``None`` means required (no default).
        required: If True, this item must have a value before the benchmark
            can start.
        choices: For ``"choice"`` type — list of ``(value, description)`` tuples.
        condition: Callable ``(state_dict) -> bool`` that determines whether
            this item should be shown.  ``None`` means always shown.
        phase: Which interactive phase this item belongs to.
    """

    key: str
    display_name: str
    description: str
    input_type: str  # "text", "int", "float", "bool", "choice"
    default: Any = None
    required: bool = False
    choices: list[tuple[str, str]] = field(default_factory=list)
    condition: Callable[[dict[str, Any]], bool] | None = None
    phase: int = PHASE_GENERAL


# ---------------------------------------------------------------------------
# Condition helpers
# ---------------------------------------------------------------------------


def _has_lmcache(state: dict[str, Any]) -> bool:
    """Show this item only when the user said they have LMCache."""
    return _needs_capacity(state) and bool(state.get("has_lmcache"))


def _no_lmcache_url(state: dict[str, Any]) -> bool:
    """Show this item only when lmcache_url is not set."""
    return _needs_capacity(state) and not state.get("lmcache_url")


def _workload_is(name: str) -> Callable[[dict[str, Any]], bool]:
    """Return a condition that checks the workload value."""

    def check(state: dict[str, Any]) -> bool:
        return state.get("workload") == name

    return check


# ---------------------------------------------------------------------------
# ALL_ITEMS — the centralized registry
# ---------------------------------------------------------------------------


def _needs_capacity(state: dict[str, Any]) -> bool:
    return state.get("workload") not in REPLAY_ITEMS


def _replay_item(
    workload: str,
    key: str,
    description: str,
    kind: str,
    default: object = None,
    *,
    required: bool = False,
) -> ConfigItem:
    return ConfigItem(
        key=key,
        display_name=key.replace("_", " ").capitalize(),
        description=description,
        input_type=kind,
        default=default,
        required=required,
        condition=_workload_is(workload),
        phase=PHASE_REQUIRED if required else PHASE_WORKLOAD,
    )


REPLAY_ITEMS: dict[str, list[ConfigItem]] = {
    "long-doc-replay": [
        _replay_item(
            "long-doc-replay",
            "document_length",
            "Length of each document in tokens.",
            "int",
            20000,
        ),
        _replay_item(
            "long-doc-replay",
            "num_documents",
            "Number of documents to generate for testing.",
            "int",
            8,
        ),
        _replay_item(
            "long-doc-replay",
            "output_len",
            "Maximum number of tokens to generate for each prompt.",
            "int",
            100,
        ),
        _replay_item(
            "long-doc-replay",
            "repeat_count",
            "Number of times to repeat each prompt",
            "int",
            2,
        ),
        _replay_item(
            "long-doc-replay",
            "repeat_mode",
            "Repeat order (random, tile or interleave).",
            "text",
            "random",
        ),
        _replay_item(
            "long-doc-replay",
            "shuffle_seed",
            'Random seed when the repeat mode is "random"',
            "int",
            0,
        ),
        _replay_item(
            "long-doc-replay",
            "max_inflight_requests",
            "Maximum number of concurrent inflight requests",
            "int",
            2,
        ),
        _replay_item(
            "long-doc-replay",
            "sleep_time_after_warmup",
            "Sleep time after warm up iteration",
            "float",
            0.0,
        ),
        _replay_item(
            "long-doc-replay",
            "completions",
            "Use completions API instead of chat completions API",
            "bool",
            False,
        ),
        _replay_item(
            "long-doc-replay", "visualize", "Visualize the results", "bool", False
        ),
        _replay_item(
            "long-doc-replay",
            "hit_miss_ratio",
            "Hit to miss ratio, e.g. 3:1 forces every fourth prompt to miss.",
            "text",
        ),
        _replay_item(
            "long-doc-replay",
            "eos_token_id",
            "Suppress this EOS token to request the full output length.",
            "int",
        ),
        _replay_item(
            "long-doc-replay",
            "json_output",
            "Print benchmark summary as a single JSON line to stdout.",
            "bool",
            False,
        ),
        _replay_item(
            "long-doc-replay",
            "trim_fraction",
            "Fraction trimmed from each tail of successful TTFT samples.",
            "float",
            0.0,
        ),
    ],
    "multi-round-qa": [
        _replay_item(
            "multi-round-qa",
            "num_users",
            "Max number of users in the system concurrently",
            "int",
            required=True,
        ),
        _replay_item(
            "multi-round-qa",
            "shared_system_prompt",
            "Length of the shared system prompt (tokens)",
            "int",
            required=True,
        ),
        _replay_item(
            "multi-round-qa",
            "user_history_prompt",
            "Length of the user-specific history prompt (tokens)",
            "int",
            required=True,
        ),
        _replay_item(
            "multi-round-qa",
            "answer_len",
            "Length of the answer in one round",
            "int",
            required=True,
        ),
        _replay_item(
            "multi-round-qa",
            "num_rounds",
            "Number of rounds in the conversation",
            "int",
            required=True,
        ),
        _replay_item("multi-round-qa", "qps", "Overall QPS", "float", required=True),
        _replay_item(
            "multi-round-qa", "time", "The time to run the simulation in seconds", "int"
        ),
        _replay_item(
            "multi-round-qa",
            "init_user_id",
            "The initial user id to start with",
            "int",
            0,
        ),
        _replay_item(
            "multi-round-qa",
            "request_with_user_id",
            "Compatibility flag. User turns always include x-user-id.",
            "bool",
            False,
        ),
        _replay_item(
            "multi-round-qa",
            "log_interval",
            "The time between two summary loggings in seconds",
            "int",
            30,
        ),
        _replay_item(
            "multi-round-qa",
            "verbose",
            "Whether to enable verbose logging",
            "bool",
            False,
        ),
        _replay_item(
            "multi-round-qa",
            "sharegpt",
            "Whether to use ShareGPT dataset",
            "bool",
            False,
        ),
        _replay_item(
            "multi-round-qa",
            "dry_run",
            "Does not send requests to the endpoint (server)",
            "bool",
            False,
        ),
        _replay_item(
            "multi-round-qa",
            "enforce_strict_concurrent_users",
            "Strictly enforce concurrent users count to match --num-users",
            "bool",
            False,
        ),
        _replay_item(
            "multi-round-qa",
            "disable_ramp_up",
            "Disable the initial ramp-up phase, allowing users to join gradually",
            "bool",
            False,
        ),
    ],
}


ALL_ITEMS: list[ConfigItem] = [
    # ── Phase 1: Required ─────────────────────────────────────────────
    ConfigItem(
        key="engine_url",
        display_name="Engine URL",
        description=(
            "URL of the inference engine. Enter just a port (e.g. 8000) to "
            "use http://localhost:8000. "
            "Set OPENAI_API_KEY env var if authentication is needed."
        ),
        input_type="text",
        default="http://localhost:8000",
        required=True,
        phase=PHASE_REQUIRED,
    ),
    ConfigItem(
        key="workload",
        display_name="Workload",
        description="The type of benchmark workload to run.",
        input_type="choice",
        default=None,
        required=True,
        choices=[
            (
                "kv-tier-pressure",
                "Retrieval over a corpus too large to cache, exercising the "
                "storage tier",
            ),
            (
                "long-doc-permutator",
                "Query the same set of long documents with different orders",
            ),
            ("long-doc-qa", "Repeated Q&A over long documents (tests KV cache reuse)"),
            ("multi-round-chat", "Multi-turn chat with stateful sessions"),
            (
                "prefix-suffix-tuner",
                "Two-pass sequential workload demonstrating tiered KV cache reuse",
            ),
            (
                "rag-qa-quality",
                "Answer quality (F1) on real QA data with individually cached docs",
            ),
            ("long-doc-replay", "Prime documents and replay queries"),
            ("multi-round-qa", "Replay synthetic or ShareGPT conversations"),
            ("random-prefill", "Prefill-only requests fired simultaneously"),
        ],
        phase=PHASE_REQUIRED,
    ),
    ConfigItem(
        key="has_lmcache",
        condition=_needs_capacity,
        display_name="LMCache Server",
        description=(
            "Do you have a running LMCache server? "
            "It can auto-detect KV cache size information."
        ),
        input_type="bool",
        default=True,
        required=False,
        phase=PHASE_REQUIRED,
    ),
    ConfigItem(
        key="lmcache_url",
        display_name="LMCache Server URL",
        description=(
            "URL of the running LMCache HTTP server. Enter just a port "
            "(e.g. 8080) to use http://localhost:8080."
        ),
        input_type="text",
        default="http://localhost:8080",
        required=False,
        condition=_has_lmcache,
        phase=PHASE_REQUIRED,
    ),
    ConfigItem(
        key="tokens_per_gb_kvcache",
        display_name="Tokens per GB KV cache",
        description=(
            "How many tokens fit in 1 GB of KV cache for your model.\n"
            "  If using vLLM, look for these lines in the startup log:\n"
            '    "Available KV cache memory: XX.XX GiB"\n'
            '    "GPU KV cache size: XXX,XXX tokens"\n'
            "  Then compute: tokens_per_gb = "
            "GPU_KV_cache_tokens / Available_KV_cache_GiB"
        ),
        input_type="int",
        default=None,
        required=True,
        condition=_no_lmcache_url,
        phase=PHASE_REQUIRED,
    ),
    # Lives in phase 1 because it has no usable default. The condition keeps
    # it inert for other workloads; ordered after ``workload`` so that choice
    # is made first.
    ConfigItem(
        key="rag_dataset",
        display_name="QA dataset",
        description=(
            "A known dataset name, or a path to a local QA file.\n"
            "  musique   -- MuSiQue answerable dev (20 passages/question)\n"
            "  hotpotqa  -- HotpotQA distractor validation (needs pyarrow)\n"
            "Named datasets download from the HuggingFace Hub on first use."
        ),
        input_type="text",
        default=None,
        required=True,
        condition=_workload_is("rag-qa-quality"),
        phase=PHASE_REQUIRED,
    ),
    # ── Phase 2: General ──────────────────────────────────────────────
    ConfigItem(
        key="model",
        display_name="Model name",
        description=(
            "The model served by the engine. "
            "Leave empty to auto-detect from the engine."
        ),
        input_type="text",
        default="",
        phase=PHASE_GENERAL,
    ),
    ConfigItem(
        key="kv_cache_volume",
        display_name="KV cache volume (GB)",
        description="Target active KV cache size for the benchmark.",
        input_type="float",
        default=100.0,
        phase=PHASE_GENERAL,
    ),
    ConfigItem(
        key="ignore_eos",
        condition=_needs_capacity,
        display_name="Ignore EOS",
        description=(
            "Force generation to run for the full output length by ignoring "
            "the model's EOS token (vLLM extension). Makes decode throughput "
            "reproducible."
        ),
        input_type="bool",
        default=False,
        phase=PHASE_GENERAL,
    ),
    ConfigItem(
        key="no_warmup",
        condition=_needs_capacity,
        display_name="Skip warmup",
        description=(
            "Skip the warmup phase and start measuring immediately. The "
            "first requests then pay the engine's first-request cost and "
            "run against a cold cache."
        ),
        input_type="bool",
        default=False,
        phase=PHASE_GENERAL,
    ),
    # ── Phase 3: kv-tier-pressure ────────────────────────────────────
    ConfigItem(
        key="ktp_pool_size",
        display_name="Document pool size",
        description=(
            "Total documents in the corpus. Sets the working set "
            "(pool size x document length), and therefore whether the "
            "storage tier is reached. Leave empty to size it from the "
            "LMCache server's L1 capacity and the overflow factor."
        ),
        input_type="int",
        default=None,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_overflow_factor",
        display_name="Overflow factor",
        description=(
            "Working set as a multiple of the server's L1 capacity. Used "
            "only when no pool size is given. Above 1.0 forces eviction to "
            "the storage tier."
        ),
        input_type="float",
        default=2.0,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_docs_per_request",
        display_name="Documents per request",
        description="Documents sampled into each request from the pool.",
        input_type="int",
        default=16,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_context_length",
        display_name="Document length (tokens)",
        description="Token length of each document in the pool.",
        input_type="int",
        default=2560,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_system_prompt_length",
        display_name="System prompt length (tokens)",
        description="Token length of the shared system prompt. Use 0 for none.",
        input_type="int",
        default=256,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_num_requests",
        display_name="Measured requests",
        description=(
            "Requests to measure. The warm-up sweep is separate and sized "
            "automatically from the pool."
        ),
        input_type="int",
        default=200,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_access_skew",
        display_name="Access skew",
        description=(
            "Zipf exponent for document popularity. 0 samples uniformly; "
            "larger values concentrate reads on a hot subset."
        ),
        input_type="float",
        default=0.0,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_num_inflight_requests",
        display_name="Max inflight requests",
        description="Maximum concurrent in-flight requests.",
        input_type="int",
        default=8,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ktp_max_output_length",
        display_name="Max output length (tokens)",
        description="Max tokens per request. Use 1 to measure prefill alone.",
        input_type="int",
        default=1,
        condition=_workload_is("kv-tier-pressure"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: long-doc-permutator ─────────────────────────────────
    ConfigItem(
        key="ldp_num_contexts",
        display_name="Number of contexts",
        description="Number of unique context documents to generate.",
        input_type="int",
        default=5,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldp_context_length",
        display_name="Context length (tokens)",
        description="Token length of each context document.",
        input_type="int",
        default=5000,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldp_system_prompt_length",
        display_name="System prompt length (tokens)",
        description="Token length of the shared system prompt. Use 0 for none.",
        input_type="int",
        default=1000,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldp_num_permutations",
        display_name="Number of permutations",
        description="Distinct permutations to send. Capped at N! (N = num_contexts).",
        input_type="int",
        default=10,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldp_num_inflight_requests",
        display_name="Max inflight requests",
        description="Maximum concurrent in-flight requests.",
        input_type="int",
        default=1,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldp_max_output_length",
        display_name="Max output length (tokens)",
        description="Max tokens per request. Use 1 to measure prefill alone.",
        input_type="int",
        default=128,
        condition=_workload_is("long-doc-permutator"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: long-doc-qa ──────────────────────────────────────────
    ConfigItem(
        key="ldqa_document_length",
        display_name="Document length (tokens)",
        description="Token length of each synthetic document.",
        input_type="int",
        default=10000,
        condition=_workload_is("long-doc-qa"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldqa_query_per_document",
        display_name="Queries per document",
        description="Number of questions asked per document.",
        input_type="int",
        default=2,
        condition=_workload_is("long-doc-qa"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldqa_shuffle_policy",
        display_name="Shuffle policy",
        description="How benchmark requests are ordered.",
        input_type="choice",
        default="random",
        choices=[
            ("random", "Shuffle all (doc, query) pairs randomly"),
            ("tile", "Process queries round by round across all documents"),
        ],
        condition=_workload_is("long-doc-qa"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldqa_num_inflight_requests",
        display_name="Max inflight requests",
        description="Maximum concurrent in-flight requests.",
        input_type="int",
        default=3,
        condition=_workload_is("long-doc-qa"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="ldqa_max_output_length",
        display_name="Max output length (tokens)",
        description="Max tokens to generate per benchmark query.",
        input_type="int",
        default=128,
        condition=_workload_is("long-doc-qa"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: multi-round-chat ─────────────────────────────────────
    ConfigItem(
        key="mrc_shared_prompt_length",
        display_name="System prompt length (tokens)",
        description="Token length of the system prompt per session.",
        input_type="int",
        default=2000,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="mrc_chat_history_length",
        display_name="Chat history length (tokens)",
        description="Token length of pre-filled conversation history.",
        input_type="int",
        default=10000,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="mrc_user_input_length",
        display_name="User input length (tokens)",
        description="Tokens per user query in each round.",
        input_type="int",
        default=50,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="mrc_output_length",
        display_name="Output length (tokens)",
        description="Max tokens to generate per response.",
        input_type="int",
        default=200,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="mrc_qps",
        display_name="Queries per second",
        description="Target request dispatch rate.",
        input_type="float",
        default=1.0,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="mrc_duration",
        display_name="Duration (seconds)",
        description="How long the benchmark runs.",
        input_type="float",
        default=60.0,
        condition=_workload_is("multi-round-chat"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: prefix-suffix-tuner ──────────────────────────────────
    ConfigItem(
        key="psf_context_length",
        display_name="Context length (tokens)",
        description="Total tokens per request (prefix + breaker + suffix).",
        input_type="int",
        default=8000,
        condition=_workload_is("prefix-suffix-tuner"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="psf_prefix_ratio",
        display_name="Prefix ratio",
        description=(
            "Fraction of context-length used by the prefix. Must be in "
            "(0.0, 1.0). The remainder (minus a 32-token breaker) is the "
            "shared suffix."
        ),
        input_type="float",
        default=0.8,
        condition=_workload_is("prefix-suffix-tuner"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="psf_thrash",
        display_name="Target tier size (GB)",
        description=(
            "Size in GB of the KV-cache tier to overflow. The prefix pool "
            "is sized to slightly more than this, so every pass-2 request "
            "misses the targeted tier. Use the L0 (HBM) size for vanilla "
            "vLLM, or the L1 (LMCache DRAM) size for tiered baselines."
        ),
        input_type="float",
        default=20.0,
        condition=_workload_is("prefix-suffix-tuner"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: rag-qa-quality ───────────────────────────────────────
    ConfigItem(
        key="rag_num_samples",
        display_name="Number of samples",
        description="Questions to measure, taken in dataset order.",
        input_type="int",
        default=50,
        condition=_workload_is("rag-qa-quality"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="rag_max_output_length",
        display_name="Max output length (tokens)",
        description=(
            "Token budget per answer. Must fit a reasoning model's thinking "
            "block as well as the <final_answer> tags, or samples fail to "
            "parse and drop out of the score."
        ),
        input_type="int",
        default=1024,
        condition=_workload_is("rag-qa-quality"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="rag_doc_align_tokens",
        display_name="Document alignment (tokens)",
        description=(
            "Documents and the system block are padded to a multiple of this, "
            "so each document occupies whole cache chunks.\n"
            "  Set it to the deployment's LMCache chunk size (256 by default);\n"
            "  a mismatch leaves documents off-phase and reuse partial."
        ),
        input_type="int",
        default=DEFAULT_DOC_ALIGN_TOKENS,
        condition=_workload_is("rag-qa-quality"),
        phase=PHASE_WORKLOAD,
    ),
    # ── Phase 3: random-prefill ───────────────────────────────────────
    ConfigItem(
        key="rp_request_length",
        display_name="Request length (tokens)",
        description="Token length of each prefill request.",
        input_type="int",
        default=10000,
        condition=_workload_is("random-prefill"),
        phase=PHASE_WORKLOAD,
    ),
    ConfigItem(
        key="rp_num_requests",
        display_name="Number of requests",
        description="Total prefill requests to fire simultaneously.",
        input_type="int",
        default=50,
        condition=_workload_is("random-prefill"),
        phase=PHASE_WORKLOAD,
    ),
    *REPLAY_ITEMS["long-doc-replay"],
    *REPLAY_ITEMS["multi-round-qa"],
]


def get_items_by_phase(phase: int) -> list[ConfigItem]:
    """Return all items belonging to a given phase."""
    return [item for item in ALL_ITEMS if item.phase == phase]


def get_item(key: str) -> ConfigItem:
    """Look up a ConfigItem by key.  Raises KeyError if not found."""
    for item in ALL_ITEMS:
        if item.key == key:
            return item
    raise KeyError(f"No ConfigItem with key {key!r}")

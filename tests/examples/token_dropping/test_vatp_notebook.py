# SPDX-License-Identifier: Apache-2.0
"""Exercise the VATP notebook's real cells through its SDK editor and workflow."""

# Standard
from collections.abc import Callable, Iterator, Sequence
from types import ModuleType
from typing import Any, cast
import json
import math
import runpy

# Third Party
from transformers import LlamaConfig
import pytest
import torch

# First Party
from lmcache.sdk.context import LMCacheSDKContext, TensorDict
from lmcache.sdk.request import PostCompletion, TokenEvent
from lmcache.v1.common.cache_kind import LMCacheSDKCacheKind
from tests.import_utils import repo_path

NOTEBOOK = repo_path("examples", "token_dropping", "experimental", "vatp_colab.ipynb")
KV = LMCacheSDKCacheKind.KV
QUERY = LMCacheSDKCacheKind.QUERY


def _cell(tag: str) -> str:
    """Read a complete tagged notebook cell, without copying its implementation."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if tag in cell["metadata"].get("tags", [])
    ]
    if not sources:
        raise ValueError(f"notebook {NOTEBOOK} has no cell tagged {tag!r}")
    return "\n".join(sources)


class _NotebookKernel(ModuleType):
    """Typed namespace mirroring globals shared across executed notebook cells."""

    rerotate_k_cache: Callable[..., torch.Tensor]
    score_answers: Callable[[list[str], list[str]], tuple[int, int, list[bool]]]
    drop_tokens_fn: Callable[
        [TensorDict, Sequence[int]], tuple[torch.Tensor, list[int]]
    ]
    config: LlamaConfig
    drop_ratio: float
    window_size: int
    num_sinks: int
    chunk_size: int
    use_value_norm: bool
    ctx: LMCacheSDKContext
    qctx: LMCacheSDKContext
    post_completion: PostCompletion
    clear_idle_l1: Callable[[], None]
    prompts: list[list[int]]
    answers: list[str]
    max_tokens: int
    rounds: int
    warmup: bool
    timeout: float
    run_id: str
    results: list[dict[str, Any]]
    warmup_results: list[dict[str, Any]]


@pytest.fixture
def notebook() -> _NotebookKernel:
    """Prepare the editor as a notebook kernel with real SDK and RoPE helpers."""
    kernel = _NotebookKernel("vatp_notebook")
    helpers = runpy.run_path(str(repo_path("examples", "token_dropping", "utils.py")))
    kernel.rerotate_k_cache = helpers["rerotate_k_cache"]
    kernel.score_answers = helpers["score_answers"]
    exec(compile(_cell("vatp-editor"), str(NOTEBOOK), "exec"), kernel.__dict__)
    kernel.config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
    )
    kernel.drop_ratio = 0.5
    kernel.window_size = 2
    kernel.num_sinks = 1
    kernel.chunk_size = 4
    kernel.use_value_norm = True
    return kernel


def _tensors() -> TensorDict:
    """Provide eight cached rows with one Value outlier and uniform attention."""
    kv = torch.zeros(2, 2, 8, 4)
    kv[1] = 1
    kv[1, :, 3] = 20
    return TensorDict({KV: kv, QUERY: torch.zeros(1, 2, 8, 8)}, 0)


class _Context:
    """In-memory context with the public operations used by request streams."""

    chunk_size = 4

    def __init__(self, kind: LMCacheSDKCacheKind) -> None:
        self.kind = kind
        self.entries: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}

    def windowed_range(self, num_tokens: int) -> tuple[int, int]:
        return 0, num_tokens // self.chunk_size * self.chunk_size

    def lookup(self, tokens: Sequence[int], cache_salt: str = "") -> int:
        return max(
            (
                len(key)
                for salt, key in self.entries
                if salt == cache_salt and tuple(tokens[: len(key)]) == key
            ),
            default=0,
        )

    def retrieve(
        self, tokens: Sequence[int], cache_salt: str = "", start_token_id: int = 0
    ) -> tuple[torch.Tensor, None]:
        length = self.lookup(tokens, cache_salt)
        tensor = self.entries[cache_salt, tuple(tokens[:length])]
        return tensor[:, :, start_token_id:length].clone(), None

    def store(
        self,
        kv: torch.Tensor,
        tokens: Sequence[int],
        cache_salt: str = "",
        recurrent_state: object = None,
    ) -> bool:
        self.entries[cache_salt, tuple(tokens)] = kv.clone()
        return True


class _Engine:
    """Supply prefill caches and record what the real SDK sends for decode."""

    def __init__(self, kv: _Context, q: _Context) -> None:
        self.kv = kv
        self.q = q
        self.decode_prompts: list[list[int]] = []
        self.prefill_salts: list[str] = []

    def __call__(
        self,
        prompt_token_ids: list[int],
        sampling_params: dict[str, Any],
        cache_salt: str,
    ) -> Iterator[TokenEvent]:
        if sampling_params["max_tokens"] == 1:
            self.prefill_salts.append(cache_salt)
            tensors = _tensors()
            self.kv.store(tensors[KV], prompt_token_ids[:8], cache_salt)
            self.q.store(tensors[QUERY], prompt_token_ids[:8], cache_salt)
            yield TokenEvent(500, "The correct answer is ")
        else:
            self.decode_prompts.append(prompt_token_ids.copy())
            yield TokenEvent(501, "(A)")
            yield TokenEvent(502, ".")


def test_notebook_prefill_modify_decode(notebook: _NotebookKernel) -> None:
    """Drive all three methods through real SDK batches and the notebook runner."""
    kv, q = _Context(KV), _Context(QUERY)
    engine = _Engine(kv, q)
    notebook.ctx = cast(LMCacheSDKContext, kv)
    notebook.qctx = cast(LMCacheSDKContext, q)
    notebook.post_completion = engine
    notebook.clear_idle_l1 = lambda: None
    notebook.prompts = [list(range(9))]
    notebook.answers = ["A"]
    notebook.max_tokens = 2
    notebook.rounds = 1
    notebook.warmup = False
    notebook.timeout = 1
    notebook.run_id = "cpu-test"
    exec(compile(_cell("vatp-runner"), str(NOTEBOOK), "exec"), notebook.__dict__)
    exec(compile(_cell("vatp-experiment"), str(NOTEBOOK), "exec"), notebook.__dict__)

    assert engine.decode_prompts == [
        list(range(9)) + [500],
        [0, 1, 6, 7, 8, 500],
        [0, 3, 6, 7, 8, 500],
    ]
    assert [row["correct"] for row in notebook.results] == [1, 1, 1]
    assert [row["context_tokens"] for row in notebook.results] == [10, 6, 6]
    assert all(row["decode_tokens"] == 2 for row in notebook.results)


@pytest.mark.parametrize("value_weighted,expected", [(False, 1), (True, 3)])
def test_value_norm_changes_selection(
    notebook: _NotebookKernel, value_weighted: bool, expected: int
) -> None:
    """Value weighting changes the selected middle token with matched attention."""
    tensors = _tensors()
    originals = {kind: tensor.clone() for kind, tensor in tensors.items()}
    notebook.use_value_norm = value_weighted
    edited, ids = notebook.drop_tokens_fn(tensors, list(range(8)))

    assert ids == [0, expected, 6, 7]
    assert edited.shape == (2, 2, 4, 4)
    assert edited.device.type == "cpu"
    torch.testing.assert_close(edited[1], tensors[KV][1, :, ids])
    for kind in tensors:
        torch.testing.assert_close(tensors[kind], originals[kind])


def test_equal_value_norm_matches_attention_only(notebook: _NotebookKernel) -> None:
    """A constant Value norm leaves the attention-only ordering unchanged."""
    tensors = _tensors()
    tensors[KV][1] = 2
    notebook.use_value_norm = False
    baseline, baseline_ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    notebook.use_value_norm = True
    weighted, weighted_ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    assert weighted_ids == baseline_ids
    torch.testing.assert_close(weighted, baseline)


@pytest.mark.parametrize("query_heads", [2, 4])
def test_gqa_weights_each_head_before_averaging(
    notebook: _NotebookKernel, query_heads: int
) -> None:
    """Anti-correlated attention/Values distinguish mean(S*V) from mean(S)*mean(V)."""
    notebook.config.num_attention_heads = query_heads
    tensors = _tensors()
    tensors[KV][1] = 0
    for layer in range(2):
        tensors[KV][0, layer, 1, 0] = math.log(100)
        tensors[KV][0, layer, 2, 3] = math.log(100)
        tensors[KV][1, layer, 1] = torch.tensor([1.0, 0, 10, 0])
        tensors[KV][1, layer, 2] = torch.tensor([3.0, 0, 3, 0])
    q = torch.zeros(1, 2, 8, query_heads, 2)
    q[..., : query_heads // 2, 0] = math.sqrt(2)
    q[..., query_heads // 2 :, 1] = math.sqrt(2)
    tensors[QUERY] = q.flatten(-2)

    _, ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    assert ids == [0, 2, 6, 7]


def test_causal_query_window(notebook: _NotebookKernel) -> None:
    """A future high-logit key must not suppress the earlier query's vote."""
    notebook.config.num_attention_heads = 1
    notebook.config.num_key_value_heads = 1
    notebook.config.head_dim = 2
    notebook.config.hidden_size = 2
    tensors = TensorDict({KV: torch.zeros(2, 2, 8, 2), QUERY: torch.zeros(2, 8, 2)}, 0)
    tensors[KV][1, :, 1] = 1
    tensors[KV][1, :, 2] = 1
    tensors[KV][0, :, 1, 0] = math.log(100)
    tensors[KV][0, :, 2, 1] = math.log(100)
    tensors[KV][0, :, 7, 0] = 100
    tensors[QUERY][:, 6, 0] = math.sqrt(2)
    tensors[QUERY][:, 7, 1] = math.sqrt(2)
    _, ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    assert ids == [0, 1, 6, 7]


def test_kept_keys_rerotate_to_compacted_positions(notebook: _NotebookKernel) -> None:
    """Check keys against analytic two-dimensional RoPE; Values keep their rows."""
    tensors = _tensors()
    positions = torch.arange(8, dtype=torch.float32)
    old_keys = torch.stack([positions.cos(), positions.sin()], dim=-1).repeat(1, 2)
    tensors[KV][0] = old_keys
    edited, ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    new_positions = torch.arange(4, dtype=torch.float32)
    expected = torch.stack([new_positions.cos(), new_positions.sin()], -1).repeat(1, 2)
    torch.testing.assert_close(edited[0], expected.expand(2, -1, -1))
    torch.testing.assert_close(edited[1], tensors[KV][1, :, ids])


@pytest.mark.parametrize(
    "problem", ["short-query", "segment", "tokens", "heads", "budget"]
)
def test_rejects_unsupported_alignment_or_budget(
    notebook: _NotebookKernel, problem: str
) -> None:
    """Invalid coverage/layout/budgets fail clearly instead of truncating the prefix."""
    tensors = _tensors()
    tokens = list(range(8))
    if problem == "short-query":
        tensors[QUERY] = tensors[QUERY][:, :, -4:]
    elif problem == "segment":
        tensors.segment_start_token_id = 4
    elif problem == "tokens":
        tokens.pop()
    elif problem == "heads":
        notebook.config.num_attention_heads = 3
    else:
        notebook.drop_ratio = 0.9
    with pytest.raises(ValueError):
        notebook.drop_tokens_fn(tensors, tokens)


def test_budget_rounds_down_to_full_chunks(notebook: _NotebookKernel) -> None:
    """The chosen cached length is whole chunks and fits the requested budget."""
    notebook.drop_ratio = 0.3
    edited, ids = notebook.drop_tokens_fn(_tensors(), list(range(8)))
    assert edited.shape[2] == len(ids) == 4
    assert ids[0] == 0 and ids[-2:] == [6, 7]


def test_preserves_low_precision_cache_dtype(notebook: _NotebookKernel) -> None:
    """Scoring runs in FP32 while returning compacted KV in the cache dtype."""
    tensors = _tensors()
    tensors[KV] = tensors[KV].to(torch.float16)
    tensors[QUERY] = tensors[QUERY].to(torch.float16)
    edited, ids = notebook.drop_tokens_fn(tensors, list(range(8)))
    assert edited.dtype == torch.float16
    assert ids == [0, 3, 6, 7]
    torch.testing.assert_close(edited[1], tensors[KV][1, :, ids])


def test_warmup_exclusion_and_round_rotation(notebook: _NotebookKernel) -> None:
    """Warm-up is excluded from results, rounds rotate order, and salts are unique."""
    kv, q = _Context(KV), _Context(QUERY)
    engine = _Engine(kv, q)
    notebook.ctx = cast(LMCacheSDKContext, kv)
    notebook.qctx = cast(LMCacheSDKContext, q)
    clear_calls = 0

    def _clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    notebook.post_completion = engine
    notebook.clear_idle_l1 = _clear
    notebook.prompts = [list(range(9))]
    notebook.answers = ["A"]
    notebook.max_tokens = 2
    notebook.rounds = 2
    notebook.warmup = True
    notebook.timeout = 1
    notebook.run_id = "cpu-rot"
    notebook.use_value_norm = False
    exec(compile(_cell("vatp-runner"), str(NOTEBOOK), "exec"), notebook.__dict__)
    exec(compile(_cell("vatp-experiment"), str(NOTEBOOK), "exec"), notebook.__dict__)

    assert len(notebook.warmup_results) == 2
    assert [row["method"] for row in notebook.results] == [
        "Full KV",
        "Attention-only",
        "VATP",
        "Attention-only",
        "VATP",
        "Full KV",
    ]
    assert len(engine.prefill_salts) == len(set(engine.prefill_salts)) == 8
    assert clear_calls == 8
    assert all(
        (
            row["compacted_prefix_tokens"] == row["cached_prefix_tokens"]
            if row["method"] == "Full KV"
            else row["compacted_prefix_tokens"] < row["cached_prefix_tokens"]
        )
        for row in notebook.results
    )
    assert notebook.use_value_norm is False

# SPDX-License-Identifier: Apache-2.0
"""Cache identity of the vLLM MP connector: the pipeline-parallel layout tag.

Cache keys carry the kv rank and the world size. A TP=2 and a PP=2 engine of
one model both have two ranks whose objects have the same byte size but hold
different layers and heads, so a pipeline-parallel engine adds an
``lmcache.tag.pp_layout`` request-configuration entry, which the server turns
into an identity tag. No GPU needed.

The modules that import vLLM are imported lazily so the k3 unit environment,
which has no vLLM, still collects this file.
"""

# Standard
from types import SimpleNamespace
from typing import Any
import importlib.util

# Third Party
import pytest

# First Party
from lmcache.v1.common.identity import ObjectKeyIdentity
from lmcache.v1.distributed.api import get_request_tags

requires_vllm = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="requires vLLM"
)

_TAG_KEY = "lmcache.tag.pp_layout"
_PARTITION_ENV = "VLLM_PP_LAYER_PARTITION"


def _layout_tag(tp: int, pp: int, num_layers: int = 28) -> str:
    """Resolve the layout tag of an engine serving a ``num_layers`` model."""
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import _pp_layout_tag

    # A real ParallelConfig rejects a world size above the node's GPU count.
    parallel_config = SimpleNamespace(
        tensor_parallel_size=tp, pipeline_parallel_size=pp
    )
    model_config = SimpleNamespace(get_total_num_hidden_layers=lambda: num_layers)
    config = SimpleNamespace(parallel_config=parallel_config, model_config=model_config)
    return _pp_layout_tag(config)  # type: ignore[arg-type]


def _apply(tag: str, configs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Run the connector's tag injection on a minimal tracker stub."""
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

    connector = SimpleNamespace(_pp_layout_tag=tag)
    tracker = SimpleNamespace(request_id="req", request_configs=configs)
    LMCacheMPConnector._apply_pp_layout_tag(connector, tracker)  # type: ignore[arg-type]
    return tracker.request_configs


def _rank0_identity(tp: int, pp: int) -> ObjectKeyIdentity:
    """Identity of one chunk on kv rank 0, as the server derives it."""
    tags = get_request_tags(_apply(_layout_tag(tp, pp), None))
    return ObjectKeyIdentity(
        chunk_hash=b"\x01" * 16,
        kv_rank=0,
        model_name="org/model",
        object_group_id=0,
        tags=tags,
    )


@pytest.fixture(autouse=True)
def _no_layer_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_PARTITION_ENV, raising=False)


@requires_vllm
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_engines_without_pipeline_parallelism_stay_untagged(tp: int):
    """Their existing caches must stay reachable."""
    assert _layout_tag(tp, 1) == ""
    configs = {"lmcache.hint.engine_computed_tokens": 4}
    assert _apply("", configs) == configs
    assert _apply("", None) is None


@requires_vllm
@pytest.mark.parametrize(
    ("split", "other_split"),
    [((2, 1), (1, 2)), ((4, 1), (2, 2)), ((2, 2), (1, 4))],
)
def test_same_world_size_with_another_split_gets_another_identity(
    split: tuple[int, int], other_split: tuple[int, int]
):
    """Rank 0 of each split holds other layers and heads in equal bytes."""
    assert split[0] * split[1] == other_split[0] * other_split[1]
    assert _rank0_identity(*split) != _rank0_identity(*other_split)


@requires_vllm
def test_same_split_gets_the_same_identity():
    assert _rank0_identity(1, 2) == _rank0_identity(1, 2)


@requires_vllm
def test_the_tag_lists_the_layers_of_each_stage(monkeypatch: pytest.MonkeyPatch):
    """It follows vLLM's split, so a new default split gets a new tag."""
    # Third Party
    from vllm.distributed.utils import get_pp_indices

    stages = [get_pp_indices(30, rank, 4) for rank in range(4)]
    assert _layout_tag(1, 4, num_layers=30) == "_".join(
        str(end - start) for start, end in stages
    )

    monkeypatch.setenv(_PARTITION_ENV, "10, 18")
    assert _layout_tag(1, 2) == "10_18"
    monkeypatch.setenv(_PARTITION_ENV, "18,10")
    assert _layout_tag(1, 2) == "18_10"


@requires_vllm
def test_an_explicit_default_partition_shares_the_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    """Spelling out the default split does not change what a rank holds."""
    default = _layout_tag(1, 2)
    monkeypatch.setenv(_PARTITION_ENV, "14,14")
    assert _layout_tag(1, 2) == default == "14_14"


@requires_vllm
def test_the_tag_reaches_the_request_configuration():
    configs = _apply(_layout_tag(1, 2), {"lmcache.hint.engine_computed_tokens": 4})

    assert configs is not None
    assert configs["lmcache.hint.engine_computed_tokens"] == 4
    assert get_request_tags(configs) == {"pp_layout": _layout_tag(1, 2)}


@requires_vllm
def test_a_client_cannot_choose_the_layout():
    """A request may only reach objects laid out the way its engine does."""
    engine_tag = _layout_tag(1, 2)

    assert _apply(engine_tag, {_TAG_KEY: "7_7_7_7"}) == {_TAG_KEY: engine_tag}
    assert _apply("", {_TAG_KEY: "14_14"}) is None

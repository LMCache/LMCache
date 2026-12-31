# SPDX-License-Identifier: Apache-2.0
"""KV cache dtype in the vLLM MP connector's cache identity.

Two live engines can serve one model with different KV cache dtypes. The server
learns the dtype from the last registration, so the identity has to come from
the request: the connector adds ``lmcache.tag.kv_dtype`` next to every other
identity tag. These tests pin which string each engine sends and that the tag
reaches the request configuration. No GPU needed.

The modules that import vLLM are imported lazily so the k3 unit environment,
which has no vLLM, still collects this file.
"""

# Standard
from types import SimpleNamespace
import importlib.util

# Third Party
import pytest

requires_vllm = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="requires vLLM"
)

_TAG_KEY = "lmcache.tag.kv_dtype"


def _config(
    *,
    cache_dtype: object = "auto",
    dtype: object = "torch.bfloat16",
    skip_layers: list[str] | None = None,
    mamba_dtype: object = "auto",
    ssm_dtype: object = "auto",
):
    """Build the vLLM config subset the dtype helper reads."""
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            kv_cache_dtype_skip_layers=skip_layers or [],
            mamba_cache_dtype=mamba_dtype,
            mamba_ssm_cache_dtype=ssm_dtype,
        ),
        model_config=SimpleNamespace(dtype=dtype),
    )


def _dtype_tag(config: SimpleNamespace) -> str:
    """Resolve the tag through the real helper."""
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import _kv_dtype_tag

    return _kv_dtype_tag(config)  # type: ignore[arg-type]


def _apply(tag: str, configs: dict[str, object] | None) -> dict[str, object] | None:
    """Run the connector's tag injection on a minimal tracker stub."""
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

    connector = SimpleNamespace(_kv_dtype_tag=tag)
    tracker = SimpleNamespace(request_id="req", request_configs=configs)
    LMCacheMPConnector._apply_kv_dtype_tag(connector, tracker)  # type: ignore[arg-type]
    return tracker.request_configs


@requires_vllm
def test_auto_uses_the_model_dtype():
    """With ``auto`` the cache is allocated as the model dtype."""
    assert _dtype_tag(_config(dtype="torch.bfloat16")) == "bf16"
    assert _dtype_tag(_config(dtype="torch.float16")) == "f16"


@requires_vllm
def test_an_explicit_cache_dtype_gets_its_identity_code():
    """The per-token-head modes need distinct codes that still fit a name."""
    assert _dtype_tag(_config(cache_dtype="fp8_per_token_head")) == "f8pth"
    assert _dtype_tag(_config(cache_dtype="int8_per_token_head")) == "i8pth"
    assert _dtype_tag(_config(cache_dtype="fp8_e4m3")) == "fp8_e4m3"


@requires_vllm
def test_an_unknown_model_dtype_is_not_dropped():
    """An unknown dtype keeps its name so two engines cannot collide."""
    assert _dtype_tag(_config(dtype="torch.float8_e4m3fn")) == "f8e4m3"
    assert _dtype_tag(_config(dtype="custom_dtype")) == "custom_dtype"


@requires_vllm
def test_mamba_dtypes_fork_the_tag():
    """Hybrid caches carry bytes that cache_dtype does not describe."""
    base = _dtype_tag(_config())
    other_mamba = _dtype_tag(_config(mamba_dtype="float32"))
    other_ssm = _dtype_tag(_config(ssm_dtype="float32"))

    assert other_mamba != base
    assert other_ssm != base
    assert "mamba:f32" in other_mamba
    assert "ssm:f32" in other_ssm


@requires_vllm
def test_auto_mamba_dtype_does_not_change_a_plain_tag():
    """auto is inferred from the model config, which the model name separates."""
    assert _dtype_tag(_config(mamba_dtype="auto", ssm_dtype="auto")) == "bf16"


@requires_vllm
def test_the_tag_reaches_the_request_configuration():
    configs = _apply("bf16", {"lmcache.hint.engine_computed_tokens": 4})
    assert configs == {"lmcache.hint.engine_computed_tokens": 4, _TAG_KEY: "bf16"}


@requires_vllm
def test_an_empty_dtype_leaves_the_request_alone():
    """An engine that cannot report a dtype must not tag objects."""
    assert _apply("", {"a": 1}) == {"a": 1}


@requires_vllm
def test_a_conflicting_caller_tag_is_overridden():
    """The serving engine's dtype wins over one the caller invented."""
    configs = _apply("bf16", {_TAG_KEY: "f8pth"})
    assert configs == {_TAG_KEY: "bf16"}


@requires_vllm
def test_a_matching_caller_tag_is_kept_without_noise():
    configs = _apply("bf16", {_TAG_KEY: "bf16"})
    assert configs == {_TAG_KEY: "bf16"}


@requires_vllm
def test_skipped_layers_change_the_tag():
    """Two engines with the same fp8 dtype but different skips write differently."""
    one = _dtype_tag(_config(cache_dtype="fp8_e4m3", skip_layers=["3"]))
    two = _dtype_tag(_config(cache_dtype="fp8_e4m3", skip_layers=["3", "7"]))

    assert one != two
    assert "skip:" in one and "auto:bf16" in one
    assert "skip:3|" in one
    assert "skip:3,7|" in two


@requires_vllm
def test_skip_layer_order_does_not_change_the_tag():
    """The list is a set, so its order must not fork the cache."""
    assert _dtype_tag(
        _config(cache_dtype="fp8_e4m3", skip_layers=["7", "3"])
    ) == _dtype_tag(_config(cache_dtype="fp8_e4m3", skip_layers=["3", "7"]))


@requires_vllm
def test_skips_with_auto_do_not_change_the_tag():
    """With ``auto`` every layer already uses the model dtype."""
    assert _dtype_tag(_config(skip_layers=["3"])) == "bf16"

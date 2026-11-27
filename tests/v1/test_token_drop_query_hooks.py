# SPDX-License-Identifier: Apache-2.0
"""Attention-forward query capture and hook lifecycle contracts."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterator
from types import MethodType, SimpleNamespace
from typing import cast
from unittest.mock import Mock
import inspect

# Third Party
import pytest
import torch

pytest.importorskip("vllm")
# Third Party
from vllm import version as _vllm_version
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
import vllm as _vllm

# First Party
from lmcache.integration.vllm.experimental.token_drop_adapter import (
    TokenDropQueryHooks,
)


@pytest.fixture
def mock_supported_vllm_version(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mock-only tests run without a pinned vLLM installation.
    monkeypatch.setattr(_vllm_version, "__version__", "0.25.1")


class _RecordingWorker:
    def __init__(self, layer_names: tuple[str, ...] = ("layer0", "layer1")) -> None:
        self.layer_names = layer_names
        self.hooks = TokenDropQueryHooks()
        self.captured_queries_by_layer: dict[str, torch.Tensor] = {}

    def capture_query(self, layer_name: str, query: torch.Tensor) -> None:
        self.captured_queries_by_layer[layer_name] = query.clone()


HookedLayers = tuple[
    _RecordingWorker, dict[str, SimpleNamespace], dict[str, Callable[..., torch.Tensor]]
]


@pytest.fixture
def hooked_layers(mock_supported_vllm_version: None) -> Iterator[HookedLayers]:
    worker = _RecordingWorker()
    layers = {}
    originals = {}
    for offset, name in enumerate(worker.layer_names):

        def forward(
            layer: object,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor | None,
            metadata: object,
            output: torch.Tensor,
            *,
            output_scale: torch.Tensor | None = None,
            offset: int = offset,
        ) -> torch.Tensor:
            assert key is query and value is query
            assert output_scale is None
            output.copy_(query + offset)
            return output

        impl = SimpleNamespace(forward=forward)
        layers[name] = SimpleNamespace(layer_name=name, impl=impl)
        originals[name] = forward

    worker.hooks.install(worker.layer_names, layers, worker.capture_query)
    try:
        yield worker, layers, originals
    finally:
        worker.hooks.remove()


@pytest.mark.parametrize(
    "num_actual_tokens",
    [
        pytest.param(3, id="padded-3-of-4"),
        pytest.param(4, id="unpadded-4-of-4"),
    ],
)
def test_query_capture_excludes_padding_without_changing_forward_output(
    hooked_layers: HookedLayers, num_actual_tokens: int
) -> None:
    worker, layers, _ = hooked_layers
    query = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    metadata = SimpleNamespace(num_actual_tokens=num_actual_tokens)

    for offset, (name, layer) in enumerate(layers.items()):
        output = torch.empty_like(query)
        result = layer.impl.forward(
            layer, query, query, query, None, metadata, output, output_scale=None
        )
        assert result is output
        assert torch.equal(output, query + offset)
        assert torch.equal(
            worker.captured_queries_by_layer[name], query[:num_actual_tokens]
        )


def test_repeated_install_and_step_reinstall_restore_original_forwards(
    hooked_layers: HookedLayers,
) -> None:
    worker, layers, originals = hooked_layers
    installed = {name: layer.impl.forward for name, layer in layers.items()}

    worker.hooks.install(worker.layer_names, layers, worker.capture_query)
    assert all(layer.impl.forward is installed[name] for name, layer in layers.items())

    worker.hooks.remove()
    assert all(layer.impl.forward is originals[name] for name, layer in layers.items())
    worker.hooks.remove()

    # S6 installs hooks again in later forward steps.
    layer = layers["layer0"]
    backend_forward = Mock(wraps=originals["layer0"])
    layer.impl.forward = backend_forward
    worker.hooks.install(worker.layer_names, layers, worker.capture_query)

    query = torch.ones(2, 2, 3)
    output = torch.empty_like(query)
    assert (
        layer.impl.forward(
            layer,
            query,
            query,
            query,
            None,
            SimpleNamespace(num_actual_tokens=1),
            output,
        )
        is output
    )
    backend_forward.assert_called_once()
    assert torch.equal(worker.captured_queries_by_layer["layer0"], query[:1])

    worker.hooks.remove()
    assert layer.impl.forward is backend_forward
    assert layers["layer1"].impl.forward is originals["layer1"]


def test_cleanup_restores_class_defined_forward(
    mock_supported_vllm_version: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _RecordingWorker(("layer0",))

    class Backend:
        def forward(self, *_args: object) -> str:
            return "original"

    impl = Backend()
    assert "forward" not in vars(impl)
    layer = SimpleNamespace(layer_name="layer0", impl=impl)
    worker.hooks.install(worker.layer_names, {"layer0": layer}, worker.capture_query)
    assert "forward" in vars(impl)

    query = torch.ones(2, 2, 3)
    assert (
        impl.forward(
            layer, query, query, query, None, SimpleNamespace(num_actual_tokens=1)
        )
        == "original"
    )
    assert torch.equal(worker.captured_queries_by_layer["layer0"], query[:1])
    worker.hooks.remove()

    assert "forward" not in vars(impl)
    assert impl.forward() == "original"
    monkeypatch.setattr(Backend, "forward", lambda self: "updated")
    assert impl.forward() == "updated"
    worker.hooks.remove()


def test_query_capture_failure_prevents_attention_forward(
    hooked_layers: HookedLayers, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, layers, _ = hooked_layers
    layer = layers["layer0"]
    query = torch.ones(2, 2, 3)
    output = torch.zeros_like(query)

    def fail_capture(*_args: object) -> None:
        raise RuntimeError("query capture failed")

    worker.hooks.remove()
    worker.hooks.install(worker.layer_names, layers, fail_capture)
    with pytest.raises(RuntimeError, match="query capture failed"):
        layer.impl.forward(
            layer,
            query,
            query,
            query,
            None,
            SimpleNamespace(num_actual_tokens=2),
            output,
        )
    assert torch.count_nonzero(output) == 0


def test_missing_attention_layer_fails_before_installing_hooks(
    mock_supported_vllm_version: None,
) -> None:
    worker = _RecordingWorker()
    original_forward = lambda *_args: None
    layer = SimpleNamespace(impl=SimpleNamespace(forward=original_forward))

    with pytest.raises(KeyError, match="layer1"):
        worker.hooks.install(
            worker.layer_names, {"layer0": layer}, worker.capture_query
        )
    assert layer.impl.forward is original_forward
    worker.hooks.install(["layer0"], {"layer0": layer}, worker.capture_query)
    assert layer.impl.forward is not original_forward
    worker.hooks.remove()
    assert layer.impl.forward is original_forward


def test_backend_exception_propagates_and_original_forward_can_be_restored(
    mock_supported_vllm_version: None,
) -> None:
    worker = _RecordingWorker(("layer0",))

    def fail_forward(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("attention failed")

    layer = SimpleNamespace(
        layer_name="layer0", impl=SimpleNamespace(forward=fail_forward)
    )
    query = torch.ones(2, 2, 3)
    worker.hooks.install(worker.layer_names, {"layer0": layer}, worker.capture_query)
    try:
        with pytest.raises(RuntimeError, match="attention failed"):
            layer.impl.forward(
                layer,
                query,
                query,
                query,
                None,
                SimpleNamespace(num_actual_tokens=2),
                torch.empty_like(query),
            )
        assert torch.equal(worker.captured_queries_by_layer["layer0"], query)
    finally:
        worker.hooks.remove()
    assert layer.impl.forward is fail_forward


def test_partial_hook_install_failure_rolls_back_all_changed_forwards(
    mock_supported_vllm_version: None,
) -> None:
    worker = _RecordingWorker()

    def original(*_args: object, **_kwargs: object) -> None:
        return None

    class _RejectNewForward:
        def __init__(self) -> None:
            self.forward = original

        def __setattr__(self, name: str, value: object) -> None:
            if name == "forward" and hasattr(self, "forward") and value is not original:
                raise RuntimeError("injected install failure")
            super().__setattr__(name, value)

    class _ClassForward:
        def forward(self, *_args: object) -> None:
            return None

    first = _ClassForward()
    second = _RejectNewForward()
    layers = {
        "layer0": SimpleNamespace(impl=first),
        "layer1": SimpleNamespace(impl=second),
    }

    with pytest.raises(RuntimeError, match="injected install failure"):
        worker.hooks.install(worker.layer_names, layers, worker.capture_query)
    assert "forward" not in vars(first)
    assert cast(MethodType, first.forward).__func__ is _ClassForward.forward
    assert second.forward is original
    worker.hooks.install(["layer0"], layers, worker.capture_query)
    assert "forward" in vars(first)
    worker.hooks.remove()
    assert "forward" not in vars(first)


def test_unsupported_vllm_version_rejects_hooks_before_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_version = _vllm_version
    monkeypatch.setattr(vllm_version, "__version__", "0.26.0")

    worker = _RecordingWorker(("layer0",))

    def original_forward(*_args: object, **_kwargs: object) -> None:
        return None

    backend = SimpleNamespace(forward=original_forward)
    layer = SimpleNamespace(layer_name="layer0", impl=backend)

    with pytest.raises(RuntimeError, match="requires vLLM 0.25.1"):
        worker.hooks.install(
            worker.layer_names, {"layer0": layer}, worker.capture_query
        )

    assert backend.forward is original_forward


def test_pinned_vllm_flash_attention_profiling_forward_is_preserved() -> None:
    if _vllm.__version__.split("+", 1)[0] != "0.25.1":
        pytest.skip("Native attention contract requires vLLM 0.25.1")

    expected_parameters = (
        "self",
        "layer",
        "query",
        "key",
        "value",
        "kv_cache",
        "attn_metadata",
        "output",
    )
    assert tuple(inspect.signature(FlashAttentionImpl.forward).parameters)[:8] == (
        expected_parameters
    )
    assert "num_actual_tokens" in FlashAttentionMetadata.__annotations__

    # Use the real vLLM backend class and its native metadata=None path,
    # which fills the output without invoking a CUDA attention kernel.
    impl = object.__new__(FlashAttentionImpl)
    impl.vllm_flash_attn_version = 3
    layer = SimpleNamespace(layer_name="layer0", impl=impl)
    worker = _RecordingWorker(("layer0",))
    query = torch.ones(2, 2, 3)
    output = torch.ones_like(query)

    worker.hooks.install(worker.layer_names, {"layer0": layer}, worker.capture_query)
    try:
        result = impl.forward(layer, query, query, query, torch.empty(0), None, output)
        assert result is output
        assert torch.count_nonzero(output) == 0
        assert worker.captured_queries_by_layer == {}
    finally:
        worker.hooks.remove()
    assert "forward" not in vars(impl)


def test_pinned_flash_attention_hook_captures_query_and_forwards_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify capture and native keyword forwarding without a CUDA kernel."""
    if _vllm.__version__.split("+", 1)[0] != "0.25.1":
        pytest.skip("Native attention contract requires vLLM 0.25.1")

    backend_calls = []

    def stub_forward(
        self,
        layer: object,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor | None,
        metadata: object,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        backend_calls.append((metadata, output, output_scale, output_block_scale))
        output.copy_(query + 1)
        return output

    monkeypatch.setattr(FlashAttentionImpl, "forward", stub_forward)
    impl = object.__new__(FlashAttentionImpl)
    layer = SimpleNamespace(layer_name="layer0", impl=impl)
    worker = _RecordingWorker(("layer0",))
    query = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    output = torch.empty_like(query)
    metadata = SimpleNamespace(num_actual_tokens=3)
    output_scale = torch.tensor(1.0)
    output_block_scale = torch.tensor(2.0)

    worker.hooks.install(worker.layer_names, {"layer0": layer}, worker.capture_query)
    try:
        assert (
            impl.forward(
                layer,
                query,
                query,
                query,
                torch.empty(0),
                metadata,
                output=output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
            is output
        )
        assert len(backend_calls) == 1
        actual = backend_calls[0]
        assert all(
            x is y
            for x, y in zip(
                actual,
                (metadata, output, output_scale, output_block_scale),
                strict=True,
            )
        )
        assert torch.equal(worker.captured_queries_by_layer["layer0"], query[:3])
        assert torch.equal(output, query + 1)
    finally:
        worker.hooks.remove()
    assert "forward" not in vars(impl)

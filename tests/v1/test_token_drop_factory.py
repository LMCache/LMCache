# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.experimental import token_drop
from lmcache.integration.vllm.experimental.token_drop import (
    TokenDropAlgorithm,
    TokenDropSpec,
    build_token_drop_algorithm,
)


def test_factory_instantiates_selected_plugin_with_request_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configs: list[dict[str, object]] = []

    def factory(config: dict[str, object]) -> TokenDropAlgorithm:
        configs.append(config)
        return Mock(spec=TokenDropAlgorithm)

    monkeypatch.setattr(
        token_drop,
        "entry_points",
        lambda *, group: [
            SimpleNamespace(name="other", load=lambda: lambda _config: None),
            SimpleNamespace(name="rkv", load=lambda: factory),
        ],
    )
    config: dict[str, object] = {"budget": 128}
    first = build_token_drop_algorithm(TokenDropSpec("rkv", config))
    second = build_token_drop_algorithm(TokenDropSpec("rkv", config))

    assert first is not second
    assert configs == [{"budget": 128}, {"budget": 128}]
    assert all(item is not config for item in configs)


def test_factory_rejects_missing_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(token_drop, "entry_points", lambda *, group: [])
    with pytest.raises(ValueError, match="No token-drop algorithm plugin"):
        build_token_drop_algorithm(TokenDropSpec("rkv", {}))


def test_factory_rejects_duplicate_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = SimpleNamespace(name="rkv", load=lambda: lambda config: object())
    monkeypatch.setattr(token_drop, "entry_points", lambda *, group: [plugin, plugin])
    with pytest.raises(ValueError, match="Multiple token-drop algorithm plugins"):
        build_token_drop_algorithm(TokenDropSpec("rkv", {}))

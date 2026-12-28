# SPDX-License-Identifier: Apache-2.0
"""Tests for InteractiveState."""

# Standard
from unittest import mock
import argparse
import io
import json
import pathlib

# First Party
from lmcache.cli.commands.bench import BenchCommand
from lmcache.cli.commands.bench.engine_bench.command import (
    add_engine_arguments,
    run_engine_bench,
)
from lmcache.cli.commands.bench.engine_bench.interactive import run_interactive
from lmcache.cli.commands.bench.engine_bench.interactive.state import (
    InteractiveState,
)
from lmcache.cli.commands.bench.engine_bench.workloads.rag_qa_quality import (
    parse_template_kwargs,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_engine_cli(argv: list[str]) -> argparse.Namespace:
    """Parse ``lmcache bench engine`` CLI tokens using the real parser."""
    parser = argparse.ArgumentParser()
    add_engine_arguments(parser)
    ns = parser.parse_args(argv)
    ns.bench_target = "engine"
    return ns


def _make_full_state(**overrides: object) -> InteractiveState:
    """Build a state with all required fields set."""
    values: dict[str, object] = {
        "engine_url": "http://localhost:8000",
        "workload": "long-doc-qa",
        "tokens_per_gb_kvcache": 6553,
    }
    values.update(overrides)
    state = InteractiveState()
    for k, v in values.items():
        state.set(k, v)
    return state


def _make_cli_args(**overrides: object) -> argparse.Namespace:
    """Build a Namespace mimicking bench engine CLI output."""
    defaults: dict[str, object] = {
        "engine_url": None,
        "workload": None,
        "model": None,
        "lmcache_url": None,
        "tokens_per_gb_kvcache": None,
        "kv_cache_volume": 100.0,
        "seed": 42,
        "output_dir": ".",
        "no_csv": False,
        "json": False,
        "quiet": False,
        "ldqa_document_length": 10000,
        "ldqa_query_per_document": 2,
        "ldqa_shuffle_policy": "random",
        "ldqa_num_inflight_requests": 3,
        "mrc_shared_prompt_length": 2000,
        "mrc_chat_history_length": 10000,
        "mrc_user_input_length": 50,
        "mrc_output_length": 200,
        "mrc_qps": 1.0,
        "mrc_duration": 60.0,
        "rp_request_length": 10000,
        "rp_num_requests": 50,
        "format": None,
        "output": None,
        "config": None,
        "bench_target": "engine",
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Basic accessors
# ---------------------------------------------------------------------------


class TestBasicAccessors:
    def test_empty_state(self) -> None:
        state = InteractiveState()
        assert not state.is_set("engine_url")
        assert state.get("engine_url") is None
        assert state.get("engine_url", "fallback") == "fallback"

    def test_set_and_get(self) -> None:
        state = InteractiveState()
        state.set("engine_url", "http://localhost:8000")
        assert state.is_set("engine_url")
        assert state.get("engine_url") == "http://localhost:8000"

    def test_values_copy(self) -> None:
        state = _make_full_state()
        vals = state.values
        vals["engine_url"] = "mutated"
        assert state.get("engine_url") == "http://localhost:8000"


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------


class TestReadiness:
    def test_empty_not_ready(self) -> None:
        state = InteractiveState()
        assert not state.is_ready()

    def test_full_state_ready(self) -> None:
        state = _make_full_state()
        assert state.is_ready()

    def test_missing_engine_url(self) -> None:
        state = _make_full_state()
        state._values.pop("engine_url")
        assert not state.is_ready()

    def test_missing_workload(self) -> None:
        state = _make_full_state()
        state._values.pop("workload")
        assert not state.is_ready()

    def test_tokens_per_gb_not_required_when_lmcache_set(self) -> None:
        state = InteractiveState()
        state.set("engine_url", "http://localhost:8000")
        state.set("workload", "long-doc-qa")
        state.set("lmcache_url", "http://localhost:8080")
        # tokens_per_gb_kvcache not set, but lmcache_url is → condition
        # for tokens_per_gb is not met → not required
        assert state.is_ready()


# ---------------------------------------------------------------------------
# Missing required
# ---------------------------------------------------------------------------


class TestMissingRequired:
    def test_all_missing(self) -> None:
        state = InteractiveState()
        missing = state.get_missing_required()
        keys = [item.key for item in missing]
        assert "engine_url" in keys
        assert "workload" in keys

    def test_none_missing(self) -> None:
        state = _make_full_state()
        assert state.get_missing_required() == []

    def test_tokens_per_gb_skipped_with_lmcache(self) -> None:
        state = InteractiveState()
        state.set("engine_url", "http://localhost:8000")
        state.set("workload", "long-doc-qa")
        state.set("lmcache_url", "http://localhost:8080")
        missing = state.get_missing_required()
        keys = [item.key for item in missing]
        assert "tokens_per_gb_kvcache" not in keys


# ---------------------------------------------------------------------------
# Workload items
# ---------------------------------------------------------------------------


class TestWorkloadItems:
    def test_long_doc_qa(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        items = state.get_workload_items()
        keys = [item.key for item in items]
        assert "ldqa_document_length" in keys
        assert "mrc_qps" not in keys
        assert "rp_num_requests" not in keys

    def test_multi_round_chat(self) -> None:
        state = _make_full_state(workload="multi-round-chat")
        items = state.get_workload_items()
        keys = [item.key for item in items]
        assert "mrc_shared_prompt_length" in keys
        assert "ldqa_document_length" not in keys

    def test_random_prefill(self) -> None:
        state = _make_full_state(workload="random-prefill")
        items = state.get_workload_items()
        keys = [item.key for item in items]
        assert "rp_request_length" in keys
        assert "ldqa_document_length" not in keys

    def test_workload_items_all_default_initially(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        assert state.workload_items_all_default()

    def test_workload_items_not_default_after_set(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.set("ldqa_document_length", 5000)
        assert not state.workload_items_all_default()


# ---------------------------------------------------------------------------
# Fill defaults
# ---------------------------------------------------------------------------


class TestFillDefaults:
    def test_fills_kv_cache_volume(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        assert state.get("kv_cache_volume") == 100.0

    def test_fills_workload_defaults(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        assert state.get("ldqa_document_length") == 10000
        assert state.get("ldqa_query_per_document") == 2

    def test_does_not_overwrite_set_values(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.set("ldqa_document_length", 5000)
        state.fill_defaults()
        assert state.get("ldqa_document_length") == 5000


# ---------------------------------------------------------------------------
# from_cli_args
# ---------------------------------------------------------------------------


class TestFromCliArgs:
    def test_picks_up_explicit_values(self) -> None:
        args = _make_cli_args(
            engine_url="http://host:8000",
            workload="long-doc-qa",
            tokens_per_gb_kvcache=6553,
        )
        state = InteractiveState.from_cli_args(args)
        assert state.get("engine_url") == "http://host:8000"
        assert state.get("workload") == "long-doc-qa"
        assert state.get("tokens_per_gb_kvcache") == 6553

    def test_none_values_not_set(self) -> None:
        args = _make_cli_args()  # all defaults
        state = InteractiveState.from_cli_args(args)
        assert not state.is_set("engine_url")
        assert not state.is_set("workload")
        assert not state.is_set("model")

    def test_default_values_not_set(self) -> None:
        # kv_cache_volume defaults to 100.0 — should not be marked as set
        args = _make_cli_args(kv_cache_volume=100.0)
        state = InteractiveState.from_cli_args(args)
        assert not state.is_set("kv_cache_volume")

    def test_non_default_values_set(self) -> None:
        args = _make_cli_args(kv_cache_volume=50.0)
        state = InteractiveState.from_cli_args(args)
        assert state.is_set("kv_cache_volume")
        assert state.get("kv_cache_volume") == 50.0


# ---------------------------------------------------------------------------
# to_namespace
# ---------------------------------------------------------------------------


class TestToNamespace:
    def test_round_trip(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        ns = state.to_namespace()
        assert ns.engine_url == "http://localhost:8000"
        assert ns.workload == "long-doc-qa"
        assert ns.tokens_per_gb_kvcache == 6553
        # Defaults filled
        assert ns.kv_cache_volume == 100.0
        assert ns.ldqa_document_length == 10000
        assert ns.seed == 42

    def test_has_bench_target(self) -> None:
        state = _make_full_state()
        ns = state.to_namespace()
        assert ns.bench_target == "engine"

    def test_has_output_attrs(self) -> None:
        state = _make_full_state()
        ns = state.to_namespace()
        assert hasattr(ns, "output_dir")
        assert hasattr(ns, "no_csv")
        assert hasattr(ns, "quiet")
        assert hasattr(ns, "format")
        assert hasattr(ns, "output")


# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


class TestJsonRoundTrip:
    def test_to_json_and_back(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.set("ldqa_document_length", 5000)
        data = state.to_json()
        # engine_url excluded from export (environment-specific)
        assert "engine_url" not in data
        assert data["ldqa_document_length"] == 5000
        restored = InteractiveState.from_json(data)
        assert restored.get("ldqa_document_length") == 5000

    def test_save_and_load(self, tmp_path: object) -> None:
        # Standard
        import pathlib

        path = str(pathlib.Path(str(tmp_path)) / "test_config.json")
        state = _make_full_state(workload="long-doc-qa")
        state.save_json(path)

        loaded = InteractiveState.load_json(path)
        assert "engine_url" not in loaded.values
        assert loaded.get("workload") == "long-doc-qa"

    def test_json_file_is_valid_json(self, tmp_path: object) -> None:
        # Standard
        import pathlib

        path = str(pathlib.Path(str(tmp_path)) / "test.json")
        state = _make_full_state()
        state.save_json(path)

        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, dict)
        assert "engine_url" not in data
        assert data["workload"] == "long-doc-qa"

    def test_merge_cli_args(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        args = _make_cli_args(
            engine_url="http://override:9000",
        )
        state.merge_cli_args(args)
        assert state.get("engine_url") == "http://override:9000"
        # Original values preserved
        assert state.get("workload") == "long-doc-qa"


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_lines_non_empty(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        lines = state.summary_lines()
        assert len(lines) > 0

    def test_summary_includes_engine_url(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        labels = [label for label, _ in state.summary_lines()]
        assert "Engine URL" in labels

    def test_summary_shows_auto_detect_for_empty_model(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        for label, value in state.summary_lines():
            if label == "Model name":
                assert value == "(auto-detect)"
                break

    def test_summary_excludes_wrong_workload_items(self) -> None:
        state = _make_full_state(workload="long-doc-qa")
        state.fill_defaults()
        labels = [label for label, _ in state.summary_lines()]
        assert "Queries per second" not in labels  # mrc item
        assert "Number of requests" not in labels  # rp item


class TestKVTierPressureConfigRoundTrip:
    """A --config replay must reproduce the workload exactly.

    The flags only survive the round trip because they are declared in the
    interactive schema; without that, ``to_namespace`` omits them and the
    workload factory raises ``AttributeError``.
    """

    VALUES = {
        "ktp_pool_size": 188,
        "ktp_docs_per_request": 4,
        "ktp_context_length": 64,
        "ktp_system_prompt_length": 16,
        "ktp_num_requests": 8,
        "ktp_access_skew": 1.5,
        "ktp_num_inflight_requests": 4,
        "ktp_max_output_length": 1,
    }

    def _state(self) -> InteractiveState:
        state = InteractiveState()
        state.set("engine_url", "http://localhost:8000")
        state.set("workload", "kv-tier-pressure")
        state.set("tokens_per_gb_kvcache", 6000)
        for key, value in self.VALUES.items():
            state.set(key, value)
        return state

    def test_namespace_carries_every_flag(self) -> None:
        namespace = self._state().to_namespace()
        for key, value in self.VALUES.items():
            assert getattr(namespace, key) == value, f"{key} lost"

    def test_json_carries_every_flag(self) -> None:
        exported = self._state().to_json()
        for key, value in self.VALUES.items():
            assert exported.get(key) == value, f"{key} missing from exported config"

    def test_round_trip_through_json(self, tmp_path) -> None:
        path = tmp_path / "cfg.json"
        path.write_text(json.dumps(self._state().to_json()))
        namespace = InteractiveState.load_json(str(path)).to_namespace()
        for key, value in self.VALUES.items():
            assert getattr(namespace, key) == value, f"{key} lost in round trip"

    def test_pool_size_absent_when_not_supplied(self) -> None:
        """The required check relies on this being None, not 0."""
        state = InteractiveState()
        state.set("engine_url", "http://localhost:8000")
        state.set("workload", "kv-tier-pressure")
        state.set("tokens_per_gb_kvcache", 6000)
        assert getattr(state.to_namespace(), "ktp_pool_size", "absent") is None


class TestRagQaQualityConfigReplay:
    """Regression tests for RAG template kwargs and output path on replay."""

    def test_replay_restores_saved_template_kwargs(
        self, tmp_path: pathlib.Path
    ) -> None:
        cfg_path = tmp_path / "rag.json"
        state = InteractiveState()
        state.set("workload", "rag-qa-quality")
        state.set("tokens_per_gb_kvcache", 6000)
        state.set("rag_dataset", "qa.json")
        state.set(
            "rag_template_kwargs",
            ["enable_thinking=false", "reasoning_effort=high"],
        )
        state.save_json(str(cfg_path))

        cli_args = _parse_engine_cli(
            ["--engine-url", "http://localhost:8000", "--config", str(cfg_path)]
        )
        loaded = InteractiveState.load_json(str(cfg_path))
        loaded.merge_cli_args(cli_args)
        ns = loaded.to_namespace()

        assert ns.rag_template_kwargs == [
            "enable_thinking=false",
            "reasoning_effort=high",
        ]
        assert ns.rag_output is None

    def test_cli_overrides_replace_saved_template_kwargs_and_set_output(
        self, tmp_path: pathlib.Path
    ) -> None:
        cfg_path = tmp_path / "rag.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "workload": "rag-qa-quality",
                    "tokens_per_gb_kvcache": 6000,
                    "rag_dataset": "qa.json",
                    "rag_template_kwargs": ["enable_thinking=false"],
                }
            )
        )

        cli_args = _parse_engine_cli(
            [
                "--engine-url",
                "http://localhost:8000",
                "--config",
                str(cfg_path),
                "--rag-template-kwargs",
                "reasoning_effort=high",
                "--rag-output",
                "custom.json",
            ]
        )
        loaded = InteractiveState.load_json(str(cfg_path))
        loaded.merge_cli_args(cli_args)
        ns = loaded.to_namespace()

        assert ns.rag_template_kwargs == ["reasoning_effort=high"]
        assert ns.rag_output == "custom.json"

    def test_old_config_without_rag_fields_rebuilds_with_defaults(self) -> None:
        old_data = {
            "workload": "rag-qa-quality",
            "tokens_per_gb_kvcache": 6000,
            "rag_dataset": "qa.json",
        }
        ns1 = InteractiveState.from_json(old_data).to_namespace()
        assert ns1.rag_template_kwargs == []
        assert ns1.rag_output is None

        # Mutating one rebuilt namespace must not leak into shared defaults.
        ns1.rag_template_kwargs.append("mutated=true")
        ns2 = InteractiveState.from_json(old_data).to_namespace()
        assert ns2.rag_template_kwargs == []

    def test_export_config_persists_template_kwargs_and_keeps_output_per_run(
        self, tmp_path: pathlib.Path
    ) -> None:
        export_path = tmp_path / "exported_rag.json"
        export_args = _parse_engine_cli(
            [
                "--engine-url",
                "http://localhost:8000",
                "--model",
                "test-model",
                "--workload",
                "rag-qa-quality",
                "--tokens-per-gb-kvcache",
                "6000",
                "--rag-dataset",
                "qa.json",
                "--rag-template-kwargs",
                "enable_thinking=false",
                "--rag-output",
                "run1.json",
                "--export-config",
                str(export_path),
            ]
        )
        with mock.patch("sys.stdout", new=io.StringIO()):
            run_engine_bench(BenchCommand(), export_args)

        exported = json.loads(export_path.read_text())
        assert exported["rag_template_kwargs"] == ["enable_thinking=false"]
        assert exported["rag_dataset"] == "qa.json"
        assert "rag_output" not in exported

        # Replay without --rag-output falls back to None (factory default).
        replay_default = _parse_engine_cli(
            ["--engine-url", "http://localhost:8000", "--config", str(export_path)]
        )
        loaded_default = InteractiveState.load_json(str(export_path))
        loaded_default.merge_cli_args(replay_default)
        assert loaded_default.to_namespace().rag_output is None

    def test_switching_from_long_doc_qa_config_to_rag_via_cli_merge(
        self, tmp_path: pathlib.Path
    ) -> None:
        ldqa_path = tmp_path / "ldqa.json"
        export_ldqa = _parse_engine_cli(
            [
                "--engine-url",
                "http://localhost:8000",
                "--model",
                "test-model",
                "--workload",
                "long-doc-qa",
                "--tokens-per-gb-kvcache",
                "6000",
                "--ldqa-max-output-length",
                "256",
                "--export-config",
                str(ldqa_path),
            ]
        )
        with mock.patch("sys.stdout", new=io.StringIO()):
            run_engine_bench(BenchCommand(), export_ldqa)

        replay_cli = _parse_engine_cli(
            [
                "--engine-url",
                "http://localhost:8000",
                "--config",
                str(ldqa_path),
                "--workload",
                "rag-qa-quality",
                "--rag-dataset",
                "qa.json",
                "--rag-template-kwargs",
                "enable_thinking=false",
                "--rag-output",
                "custom.json",
                "--no-csv",
                "--quiet",
            ]
        )
        fake_sender = mock.MagicMock()
        fake_sender.close = mock.AsyncMock()
        fake_workload = mock.MagicMock()
        fake_workload.extra_metric_sections.return_value = []

        with (
            mock.patch("sys.stdout", new=io.StringIO()),
            mock.patch(
                "lmcache.cli.commands.bench.engine_bench.command.RequestSender",
                return_value=fake_sender,
            ) as mock_sender_cls,
            mock.patch(
                "lmcache.cli.commands.bench.engine_bench.workloads.RagQaQualityWorkload",
                return_value=fake_workload,
            ) as mock_rag_cls,
        ):
            run_engine_bench(BenchCommand(), replay_cli)

        assert mock_sender_cls.call_args.kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        resolved_rag_cfg = mock_rag_cls.call_args.kwargs["config"]
        assert resolved_rag_cfg.dataset == "qa.json"
        assert resolved_rag_cfg.template_kwargs == {"enable_thinking": False}
        assert resolved_rag_cfg.output_path == "custom.json"

    def test_interactive_flow_handles_rag_list_and_output_prompts(self) -> None:
        base_args = _parse_engine_cli(
            [
                "--engine-url",
                "http://localhost:8000",
                "--workload",
                "rag-qa-quality",
                "--tokens-per-gb-kvcache",
                "6000",
            ]
        )
        # Case 1: skip workload gate with defaults -> [] and None.
        with (
            mock.patch("sys.stdin.isatty", return_value=False),
            mock.patch("sys.stdout", new=io.StringIO()),
            mock.patch(
                "builtins.input",
                side_effect=[
                    "qa.json",  # rag_dataset
                    "",  # general gate -> use defaults
                    "",  # workload gate -> use defaults
                    "",  # action -> start
                ],
            ),
        ):
            ns_defaults = run_interactive(base_args)
        assert ns_defaults.rag_template_kwargs == []
        assert ns_defaults.rag_output is None

        # Case 2: configure workload items interactively -> list[str], never str.
        with (
            mock.patch("sys.stdin.isatty", return_value=False),
            mock.patch("sys.stdout", new=io.StringIO()),
            mock.patch(
                "builtins.input",
                side_effect=[
                    "qa.json",  # rag_dataset
                    "",  # general gate -> use defaults
                    "2",  # workload gate -> configure
                    "",  # rag_num_samples -> default
                    "",  # rag_max_output_length -> default
                    "",  # rag_doc_align_tokens -> default
                    "enable_thinking=false, reasoning_effort=high",
                    "",  # rag_output -> empty means None
                    "",  # action -> start
                ],
            ),
        ):
            ns_configured = run_interactive(base_args)
        assert ns_configured.rag_template_kwargs == [
            "enable_thinking=false",
            "reasoning_effort=high",
        ]
        assert parse_template_kwargs(ns_configured.rag_template_kwargs) == {
            "enable_thinking": False,
            "reasoning_effort": "high",
        }
        assert ns_configured.rag_output is None

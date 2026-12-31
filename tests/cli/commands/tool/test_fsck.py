# SPDX-License-Identifier: Apache-2.0
"""Tests for ``lmcache fsck``."""

# Standard
import argparse
import json
import os
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.cli.commands.tool.fsck import FsckCommand
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename


def _args(path, **overrides) -> argparse.Namespace:
    values = {
        "path": str(path),
        "tmp_dir": None,
        "json": False,
        "format": None,
        "output": None,
        "quiet": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _run(args: argparse.Namespace) -> int:
    try:
        FsckCommand().execute(args)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _write_key(directory, payload: bytes = b"payload") -> None:
    key = ObjectKey(
        chunk_hash=b"\x01" * 32, model_name="org/model", kv_rank=1, object_group_id=0
    )
    (directory / encode_fs_filename(key)).write_bytes(payload)


def test_clean_directory_exits_zero(tmp_path, capsys):
    _write_key(tmp_path)

    assert _run(_args(tmp_path)) == 0
    assert "No problems found." in capsys.readouterr().out


def test_problems_exit_one_and_list_the_findings(tmp_path, capsys):
    (tmp_path / "README.txt").write_text("foreign")

    assert _run(_args(tmp_path)) == 1
    out = capsys.readouterr().out
    assert "[undecodable_name] README.txt" in out


def test_json_report_is_machine_readable(tmp_path, capsys):
    (tmp_path / "README.txt").write_text("foreign")

    assert _run(_args(tmp_path, json=True)) == 1
    payload = json.loads(capsys.readouterr().out)

    assert payload["clean"] is False
    assert payload["files_scanned"] == 1
    assert payload["findings"][0]["kind"] == "undecodable_name"


def test_format_json_selects_the_json_report(tmp_path, capsys):
    _write_key(tmp_path)

    assert _run(_args(tmp_path, format="json")) == 0
    assert json.loads(capsys.readouterr().out)["clean"] is True


def test_quiet_suppresses_stdout(tmp_path, capsys):
    (tmp_path / "README.txt").write_text("foreign")

    assert _run(_args(tmp_path, quiet=True)) == 1
    assert capsys.readouterr().out == ""


def test_output_file_gets_the_report(tmp_path):
    out_file = tmp_path / "report.txt"
    (tmp_path / "README.txt").write_text("foreign")

    assert _run(_args(tmp_path, output=str(out_file))) == 1
    assert "README.txt" in out_file.read_text()


def test_missing_directory_is_a_usage_error(tmp_path, capsys):
    assert _run(_args(tmp_path / "missing")) == 2
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("tmp_dir", ["/abs", "../up", ".", "missing"])
def test_invalid_tmp_dir_is_a_usage_error(tmp_path, capsys, tmp_dir):
    _write_key(tmp_path)

    assert _run(_args(tmp_path, tmp_dir=tmp_dir)) == 2
    assert "tmp_dir" in capsys.readouterr().err


def test_output_file_survives_a_non_utf8_name(tmp_path, capsys):
    """A non-UTF-8 name must not truncate the report or raise.

    The name arrives surrogate-escaped; writing it strictly would leave a
    zero-byte file and a traceback, while exit 1 would look like "problems
    found" with no report to read.
    """
    bad_name = os.fsdecode(b"\xff\xfe-badname.data")
    (tmp_path / bad_name).write_bytes(b"payload")
    report = tmp_path / "report.txt"

    assert _run(_args(tmp_path, output=report)) == 1

    text = report.read_text(encoding="utf-8")
    assert "undecodable_name" in text
    assert "\\xff" in text
    assert "Traceback" not in capsys.readouterr().err


def test_non_utf8_name_does_not_break_stdout(tmp_path, capsys):
    bad_name = os.fsdecode(b"\xff\xfe-badname.data")
    (tmp_path / bad_name).write_bytes(b"payload")

    assert _run(_args(tmp_path)) == 1
    assert "undecodable_name" in capsys.readouterr().out


def test_output_write_failure_exits_three(tmp_path, capsys):
    (tmp_path / "README.txt").write_text("foreign")

    assert _run(_args(tmp_path, output=tmp_path)) == 3

    captured = capsys.readouterr()
    assert "undecodable_name" in captured.out
    assert "cannot write report" in captured.err


def test_scan_error_exits_three(tmp_path, capsys, monkeypatch):
    # First Party
    from lmcache.v1.distributed.l2_adapters import fs_integrity

    def raise_oserror(*args, **kwargs):
        raise OSError("unreadable directory")

    monkeypatch.setattr(fs_integrity, "scan_fs_directory", raise_oserror)

    assert _run(_args(tmp_path)) == 3
    assert "scan failed" in capsys.readouterr().err


_PROBE = """
import sys

sys.modules["torch"] = None

from lmcache.cli.main import main
main(sys.argv[1:])
"""


def test_command_loads_without_torch():
    """CLI discovery must not pull the decoder runtime into every command."""
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, "tool", "fsck", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    assert "--tmp-dir" in result.stdout

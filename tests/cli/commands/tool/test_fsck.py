# SPDX-License-Identifier: Apache-2.0
"""Tests for ``lmcache fsck``."""

# Standard
from pathlib import Path
import argparse
import json
import os
import stat
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.cli.commands.tool.fsck import FsckCommand
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename
from tests.import_utils import lmcache_subprocess_env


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


def _write_key(directory: Path, payload: bytes = b"payload") -> Path:
    """Write a canonical FS L2 object file into ``directory``.

    Args:
        directory: Target cache directory.
        payload: Raw bytes to store in the object file.

    Returns:
        Path to the created object file.
    """
    key = ObjectKey(
        chunk_hash=b"\x01" * 32, model_name="org/model", kv_rank=1, object_group_id=0
    )
    path = directory / encode_fs_filename(key)
    path.write_bytes(payload)
    return path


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


def test_output_file_gets_the_report(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_file = tmp_path / "report.txt"
    (cache_dir / "README.txt").write_text("foreign")

    assert _run(_args(cache_dir, output=str(out_file))) == 1
    assert "README.txt" in out_file.read_text()


def test_output_in_sibling_prefix_directory_is_allowed(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    payload = b"kv-cache-bytes"
    obj_path = _write_key(cache_dir, payload)
    sibling_dir = tmp_path / "cache_reports"
    sibling_dir.mkdir()
    out_file = sibling_dir / "report.txt"

    assert _run(_args(cache_dir, output=str(out_file))) == 0
    assert "No problems found." in out_file.read_text()
    assert obj_path.read_bytes() == payload


def test_output_rejects_existing_cache_object_and_preserves_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    payload = b"x" * 4096
    obj_path = _write_key(cache_dir, payload)

    assert _run(_args(cache_dir, output=str(obj_path))) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--output" in captured.err
    assert obj_path.read_bytes() == payload


@pytest.mark.parametrize(
    "relative_target",
    [
        "",
        "report.txt",
        "nested/report.txt",
        "../cache/report.txt",
        "sub/../report.txt",
    ],
)
def test_output_rejects_paths_inside_scanned_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], relative_target: str
) -> None:
    cache_dir = tmp_path / "cache"
    (cache_dir / "sub").mkdir(parents=True)
    obj_path = _write_key(cache_dir)
    target = cache_dir / relative_target if relative_target else cache_dir

    assert _run(_args(cache_dir, output=str(target))) == 2
    assert "--output" in capsys.readouterr().err
    assert not (cache_dir / "report.txt").exists()
    assert not (cache_dir / "nested").exists()
    assert obj_path.read_bytes() == b"payload"


def test_output_rejects_symlinks_resolving_inside_scanned_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    payload = b"preserved-kv-object"
    obj_path = _write_key(cache_dir, payload)

    file_alias = tmp_path / "obj_link.data"
    file_alias.symlink_to(obj_path)
    dangling_alias = tmp_path / "new_link.txt"
    dangling_alias.symlink_to(cache_dir / "new_report.txt")
    dir_alias = tmp_path / "cache_link"
    dir_alias.symlink_to(cache_dir)

    for candidate in (file_alias, dangling_alias, dir_alias / "report.txt"):
        assert _run(_args(cache_dir, output=str(candidate))) == 2
        assert "--output" in capsys.readouterr().err

    assert _run(_args(dir_alias, output=str(obj_path))) == 2
    assert "--output" in capsys.readouterr().err
    assert obj_path.read_bytes() == payload
    assert not (cache_dir / "new_report.txt").exists()
    assert not (cache_dir / "report.txt").exists()


def test_output_rejects_symlinked_tmp_dir_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    external_staging = tmp_path / "external_staging"
    external_staging.mkdir()
    staged_file = external_staging / "part.tmp"
    staged_file.write_bytes(b"staging-bytes")
    (cache_dir / "staging").symlink_to(external_staging)

    assert _run(_args(cache_dir, tmp_dir="staging", output=str(staged_file))) == 2
    assert "--output" in capsys.readouterr().err
    assert staged_file.read_bytes() == b"staging-bytes"


def test_output_rejects_case_alias_on_case_insensitive_fs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    upper_alias = tmp_path / "CACHE"
    if not upper_alias.exists() or not os.path.samefile(cache_dir, upper_alias):
        pytest.skip("filesystem is case-sensitive")

    payload = b"case-insensitive-kv"
    obj_path = _write_key(cache_dir, payload)

    assert _run(_args(cache_dir, output=str(upper_alias / obj_path.name))) == 2
    assert "--output" in capsys.readouterr().err
    assert obj_path.read_bytes() == payload

    assert _run(_args(cache_dir, output=str(upper_alias / "report.txt"))) == 2
    assert "--output" in capsys.readouterr().err
    assert not (cache_dir / "report.txt").exists()


def test_output_external_hardlink_does_not_mutate_cache_object(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    payload = b"hardlinked-kv-bytes"
    obj_path = _write_key(cache_dir, payload)
    hardlink = tmp_path / "report_hardlink.txt"
    os.link(obj_path, hardlink)

    assert _run(_args(cache_dir, output=str(hardlink))) == 0
    assert "No problems found." in hardlink.read_text()
    assert obj_path.read_bytes() == payload


def test_output_does_not_collapse_parent_across_invalid_segments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    existing = tmp_path / "existing.txt"
    existing.write_text("keep-me")
    regular_file = tmp_path / "regular_file"
    regular_file.write_text("not-a-dir")
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    for bad_target in (
        tmp_path / "missing" / ".." / "existing.txt",
        regular_file / ".." / "existing.txt",
        loop_a / ".." / "existing.txt",
    ):
        assert _run(_args(cache_dir, output=str(bad_target))) == 3
        assert "cannot write report" in capsys.readouterr().err
        assert existing.read_text() == "keep-me"


def test_output_rejects_trailing_slash_and_dot_on_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    existing = tmp_path / "existing.txt"
    existing.write_text("keep-me")
    missing = tmp_path / "missing.txt"

    for raw_target in (f"{existing}/", f"{existing}/.", f"{missing}/"):
        assert _run(_args(cache_dir, output=raw_target)) == 3
        assert "cannot write report" in capsys.readouterr().err

    assert existing.read_text() == "keep-me"
    assert not missing.exists()


def test_output_respects_directory_search_permission_on_dotdot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses 000 directory permissions")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    existing = tmp_path / "existing.txt"
    existing.write_text("keep-me")
    denied = tmp_path / "denied"
    denied.mkdir()
    denied.chmod(0o000)
    try:
        assert _run(_args(cache_dir, output=f"{denied}/../existing.txt")) == 3
        assert "cannot write report" in capsys.readouterr().err
        assert existing.read_text() == "keep-me"
    finally:
        denied.chmod(0o755)


def test_output_preserves_existing_file_permissions_and_rejects_readonly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    writable = tmp_path / "report_644.txt"
    writable.write_text("old")
    writable.chmod(0o644)
    assert _run(_args(cache_dir, output=str(writable))) == 0
    assert "No problems found." in writable.read_text()
    assert stat.S_IMODE(writable.stat().st_mode) == 0o644

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return

    readonly = tmp_path / "report_444.txt"
    readonly.write_text("do-not-overwrite")
    readonly.chmod(0o444)
    try:
        assert _run(_args(cache_dir, output=str(readonly))) == 3
        assert "cannot write report" in capsys.readouterr().err
        assert readonly.read_text() == "do-not-overwrite"
    finally:
        readonly.chmod(0o644)


def test_output_rejects_missing_nested_paths_after_valid_dotdot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    (cache_dir / "sub").mkdir(parents=True)
    _write_key(cache_dir)

    for inside_target in (
        cache_dir / "sub" / ".." / "nested" / "report.txt",
        cache_dir / ".." / "cache" / "nested" / "report.txt",
    ):
        assert _run(_args(cache_dir, output=str(inside_target))) == 2
        assert "--output" in capsys.readouterr().err

    missing_parent = cache_dir / "missing" / ".." / "report.txt"
    assert _run(_args(cache_dir, output=str(missing_parent))) == 3
    assert "cannot write report" in capsys.readouterr().err
    assert not (cache_dir / "report.txt").exists()


def test_output_dangling_intermediate_symlink_exits_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    ext_alias = tmp_path / "alias"
    ext_alias.symlink_to(cache_dir / "nested")
    in_cache_link = cache_dir / "link"
    in_cache_link.symlink_to(tmp_path / "outside_missing")

    for target in (ext_alias / "report.txt", in_cache_link / "report.txt"):
        assert _run(_args(cache_dir, output=str(target))) == 3
        assert "cannot write report" in capsys.readouterr().err

    assert not (cache_dir / "nested").exists()
    assert not (tmp_path / "outside_missing").exists()


def test_empty_scan_path_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "report.txt"

    assert _run(_args("", output=str(out_file))) == 2
    assert "empty" in capsys.readouterr().err
    assert not out_file.exists()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lmcache.cli.main",
            "tool",
            "fsck",
            "",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=lmcache_subprocess_env(),
        timeout=30,
    )
    assert result.returncode == 2
    assert "empty" in result.stderr
    assert not out_file.exists()


def test_output_rejects_path_exceeding_os_symlink_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)

    existing = tmp_path / "existing.txt"
    existing.write_text("keep-me")

    # Build two symlink chains that individually stay under SYMLOOP_MAX but
    # exceed the OS symlink traversal limit when combined as dir_chain/file_chain.
    prev_dir = Path(".")
    for idx in range(25):
        link = tmp_path / f"dir_link_{idx}"
        link.symlink_to(prev_dir)
        prev_dir = Path(link.name)

    prev_file = Path(existing.name)
    for idx in range(25):
        link = tmp_path / f"file_link_{idx}"
        link.symlink_to(prev_file)
        prev_file = Path(link.name)

    combined = tmp_path / prev_dir / prev_file
    assert _run(_args(cache_dir, output=str(combined))) == 3
    assert "cannot write report" in capsys.readouterr().err
    assert existing.read_text() == "keep-me"


def test_scan_root_os_errors_exit_three_with_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "report.txt"
    too_long = str(tmp_path / ("a" * 5000))

    # Python 3.14's Path.is_dir() converts all OSError instances to False.
    # Mirror that behavior so this test protects Python 3.14 on older runtimes.
    orig_is_dir = Path.is_dir

    def py314_is_dir(self: Path) -> bool:
        try:
            return orig_is_dir(self)
        except OSError:
            return False

    monkeypatch.setattr(Path, "is_dir", py314_is_dir)

    assert _run(_args(too_long, output=str(out_file))) == 3
    assert "scan failed" in capsys.readouterr().err
    assert not out_file.exists()

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return

    denied = tmp_path / "denied_root"
    denied.mkdir()
    denied.chmod(0o000)
    try:
        assert _run(_args(denied / "child", output=str(out_file))) == 3
        assert "scan failed" in capsys.readouterr().err
        assert not out_file.exists()
    finally:
        denied.chmod(0o755)


def test_output_symlink_loop_exits_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _write_key(cache_dir)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    assert _run(_args(cache_dir, output=str(loop_a))) == 3
    assert "cannot write report" in capsys.readouterr().err


def test_cli_output_preserves_cache_object_and_writes_external_report(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    payload = b"y" * 4096
    obj_path = _write_key(cache_dir, payload)
    external_report = tmp_path / "report.txt"
    base_cmd = [
        sys.executable,
        "-m",
        "lmcache.cli.main",
        "tool",
        "fsck",
        str(cache_dir),
        "--quiet",
    ]
    env = lmcache_subprocess_env()

    ok = subprocess.run(
        [*base_cmd, "--output", str(external_report)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert ok.returncode == 0, ok.stderr
    assert "No problems found." in external_report.read_text()
    assert obj_path.read_bytes() == payload

    rejected = subprocess.run(
        [*base_cmd, "--output", str(obj_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert rejected.returncode == 2
    assert "--output" in rejected.stderr
    assert obj_path.read_bytes() == payload


def test_missing_directory_is_a_usage_error(tmp_path, capsys):
    assert _run(_args(tmp_path / "missing")) == 2
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("tmp_dir", ["/abs", "../up", ".", "missing"])
def test_invalid_tmp_dir_is_a_usage_error(tmp_path, capsys, tmp_dir):
    _write_key(tmp_path)

    assert _run(_args(tmp_path, tmp_dir=tmp_dir)) == 2
    assert "tmp_dir" in capsys.readouterr().err


def test_output_file_survives_a_non_utf8_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A non-UTF-8 name must not truncate the report or raise.

    The name arrives surrogate-escaped; writing it strictly would leave a
    zero-byte file and a traceback, while exit 1 would look like "problems
    found" with no report to read.
    """
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    bad_name = os.fsdecode(b"\xff\xfe-badname.data")
    (cache_dir / bad_name).write_bytes(b"payload")
    report = tmp_path / "report.txt"

    assert _run(_args(cache_dir, output=report)) == 1

    text = report.read_text(encoding="utf-8")
    assert "undecodable_name" in text
    assert "\\xff" in text
    assert "Traceback" not in capsys.readouterr().err


def test_non_utf8_name_does_not_break_stdout(tmp_path, capsys):
    bad_name = os.fsdecode(b"\xff\xfe-badname.data")
    (tmp_path / bad_name).write_bytes(b"payload")

    assert _run(_args(tmp_path)) == 1
    assert "undecodable_name" in capsys.readouterr().out


def test_output_write_failure_exits_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    (cache_dir / "README.txt").write_text("foreign")

    assert _run(_args(cache_dir, output=out_dir)) == 3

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

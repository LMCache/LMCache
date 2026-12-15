# SPDX-License-Identifier: Apache-2.0
"""``lmcache trace replay`` is disabled while the StorageManager interface
is being frozen."""

# Third Party
import pytest

# First Party
from lmcache.cli.main import main


def test_replay_refuses_with_one_message(tmp_path, capsys):
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "trace",
                "replay",
                str(tmp_path / "run.lct"),
                "--output-dir",
                str(out_dir),
            ]
        )
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "storage-level trace replay is temporarily disabled" in err
    assert not out_dir.exists()

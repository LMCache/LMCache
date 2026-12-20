# SPDX-License-Identifier: Apache-2.0
"""Exercise CPU recovery workflow steps with a changing run attempt."""

# Standard
from pathlib import Path
import json
import os
import shutil
import subprocess

# Third Party
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load(
    (REPO / ".github/workflows/cpu_device_rerun.yml").read_text(encoding="utf-8")
)


def _fake_gh(tmp_path: Path) -> Path:
    """Return a fake gh executable and its call log."""
    calls = tmp_path / "gh_calls.jsonl"
    script = tmp_path / "gh"
    script.write_text(
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with Path(os.environ['GH_CALLS']).open('a', encoding='utf-8') as log:
    log.write(json.dumps(args) + '\\n')
path = args[-1]
if path == 'repos/LMCache/LMCache/actions/runs/42':
    print(json.dumps({'id': 42, 'name': 'CPU Device Tests',
                      'event': 'pull_request',
                      'run_attempt': int(os.environ['FAKE_ATTEMPT'])}))
elif path == 'repos/LMCache/LMCache/actions/runs/42/attempts/1/jobs?per_page=100':
    print(json.dumps({'jobs': [{'id': 100, 'name': 'CPU device (ubuntu)',
                                'conclusion': 'failure', 'steps': [
                                    {'name': 'Checkout', 'status': 'completed',
                                     'conclusion': 'failure'}]}]}))
elif path == 'repos/LMCache/LMCache/actions/runs/42/jobs?per_page=100':
    print(json.dumps({'jobs': [{'id': 200, 'name': 'CPU device (replacement)',
                                'conclusion': 'failure', 'steps': [
                                    {'name': 'Checkout', 'status': 'completed',
                                     'conclusion': 'failure'}]}]}))
elif path.endswith('/annotations'):
    print(json.dumps([{'message':
                       'The hosted runner lost communication with the server'}]))
elif '-X' in args and 'POST' in args:
    print('{}')
else:
    raise SystemExit(f'unexpected gh call: {args}')
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return calls


def _workflow_env(tmp_path: Path, calls: Path, *, run_attempt: int) -> dict[str, str]:
    return {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "GH_CALLS": str(calls),
        "FAKE_ATTEMPT": str(run_attempt),
        "GH_TOKEN": "test-token",
        "REPO": "LMCache/LMCache",
        "RUN_ID": "42",
        "TRIGGERING_ATTEMPT": "1",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "GITHUB_OUTPUT": str(tmp_path / "output.txt"),
        "WORKDIR": str(tmp_path / "rerun"),
    }


def test_classify_reads_jobs_from_triggering_attempt(tmp_path: Path) -> None:
    """Replacement jobs must not enter the first attempt's decision."""
    calls = _fake_gh(tmp_path)
    script = tmp_path / ".github/scripts/classify_runner_failure.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(REPO / ".github/scripts/classify_runner_failure.py", script)
    subprocess.run(
        ["bash", "-e", "-c", WORKFLOW["jobs"]["classify"]["steps"][2]["run"]],
        cwd=tmp_path,
        env=_workflow_env(tmp_path, calls, run_attempt=1),
        check=True,
    )

    decision = json.loads((tmp_path / "rerun/decision.json").read_text())
    assert decision["rerun_job_ids"] == [100]
    assert "attempts/1/jobs?per_page=100" in calls.read_text()


@pytest.mark.parametrize(("run_attempt", "should_post"), [(1, True), (2, False)])
def test_rerun_rechecks_attempt_before_post(
    tmp_path: Path, run_attempt: int, should_post: bool
) -> None:
    """Only the still-current triggering attempt may rerun a job."""
    calls = _fake_gh(tmp_path)
    workdir = tmp_path / "rerun"
    workdir.mkdir()
    (workdir / "decision.json").write_text('{"rerun_job_ids": [100]}')

    subprocess.run(
        ["bash", "-e", "-c", WORKFLOW["jobs"]["classify"]["steps"][3]["run"]],
        cwd=tmp_path,
        env=_workflow_env(tmp_path, calls, run_attempt=run_attempt),
        check=True,
    )

    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    assert any("POST" in call for call in recorded) is should_post

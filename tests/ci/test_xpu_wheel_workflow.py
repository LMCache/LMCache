# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the multi-CPython XPU wheel build and release wiring.

The runtime image fixes torch; the build derives the PyTorch builder image, the
SYCL runtime and the CPython range from it, builds one wheel per ABI with
cibuildwheel, and publishes them all. GitHub Actions and cibuildwheel accept
broken wiring between these files silently: an undeclared output expands to an
empty string, and a variable missing from ``environment-pass`` never reaches
the build container. Steps are found by what they run, not by display name.
"""

# Standard
from collections.abc import Iterable
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import Any
import re
import sys

# Third Party
import yaml

# First Party
from tests.import_utils import repo_path

if sys.version_info >= (3, 11):
    # Standard
    import tomllib
else:
    # Third Party
    import tomli as tomllib

BUILD_WORKFLOW = ".github/workflows/build_xpu_artifacts.yml"
RELEASE_WORKFLOW = ".github/workflows/publish.yml"
PUBLISHERS = (RELEASE_WORKFLOW, ".github/workflows/nightly_build.yml")
CIBW_CONFIG = ".github/cibuildwheel/xpu.toml"
BEFORE_ALL = ".github/scripts/cibw_xpu_before_all.sh"
VERIFY = ".github/scripts/verify_xpu_wheels.sh"


def _load_workflow(relative_path: str) -> dict[str, Any]:
    """Load a GitHub Actions workflow without YAML 1.1 key coercion."""
    return yaml.load(repo_path(relative_path).read_text(), Loader=yaml.BaseLoader)


def _needs(job: dict[str, Any]) -> list[str]:
    """Return the jobs that ``job`` waits for."""
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _steps(jobs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the steps of ``jobs``; reusable-workflow callers have none."""
    return [step for job in jobs for step in job.get("steps", [])]


def _referenced_outputs(text: str, job: str) -> set[str]:
    """Return the ``needs.<job>.outputs.*`` names that ``text`` uses."""
    return set(re.findall(rf"needs\.{re.escape(job)}\.outputs\.(\w+)", text))


def _callers(jobs: dict[str, Any]) -> set[str]:
    """Return the jobs that call the reusable XPU build workflow."""
    return {
        name for name, job in jobs.items() if job.get("uses") == f"./{BUILD_WORKFLOW}"
    }


def _consumers(jobs: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the jobs that wait for a call of the reusable XPU build workflow."""
    callers = _callers(jobs)
    return [job for job in jobs.values() if callers & set(_needs(job))]


def _artifact_names(steps: Iterable[dict[str, Any]], action: str) -> set[str]:
    """Return the artifact names that the ``actions/<action>`` steps use."""
    return {
        step["with"]["name"]
        for step in steps
        if step.get("uses", "").startswith(f"actions/{action}@")
        and "name" in step.get("with", {})
    }


def test_workflow_outputs_and_manual_trigger_match_the_reusable_contract() -> None:
    """Each declared output maps to a job output; manual runs take the same inputs."""
    workflow = _load_workflow(BUILD_WORKFLOW)
    call = workflow["on"]["workflow_call"]
    assert {"xpu_version", "torch_version", "wheel_artifact_id"} <= set(call["outputs"])
    for output in call["outputs"].values():
        match = re.fullmatch(
            r"\$\{\{ jobs\.([\w-]+)\.outputs\.(\w+) \}\}", output["value"]
        )
        assert match is not None, output["value"]
        job, name = match.groups()
        assert name in workflow["jobs"][job]["outputs"]
    assert workflow["on"]["workflow_dispatch"]["inputs"] == call["inputs"]
    # An input that no job reads is silently ignored, e.g. a nightly dev_version.
    for name in call["inputs"]:
        assert f"inputs.{name}" in str(workflow["jobs"]), name


def test_output_references_resolve_to_declared_outputs() -> None:
    """Every step, job and caller output reference names an existing output."""
    workflow = _load_workflow(BUILD_WORKFLOW)
    jobs = workflow["jobs"]
    used_across_jobs: set[str] = set()
    for job in jobs.values():
        step_ids = {step["id"] for step in job.get("steps", []) if "id" in step}
        assert set(re.findall(r"steps\.([\w-]+)\.outputs\.", str(job))) <= step_ids
        for needed in _needs(job):
            used = _referenced_outputs(str(job), needed)
            assert used <= set(jobs[needed].get("outputs", {})), (needed, used)
            used_across_jobs |= used
    assert used_across_jobs

    declared = set(workflow["on"]["workflow_call"]["outputs"])
    for path in PUBLISHERS:
        publisher_jobs = _load_workflow(path)["jobs"]
        callers = _callers(publisher_jobs)
        assert callers, path
        for caller in callers:
            used = set().union(
                *(
                    _referenced_outputs(str(job), caller)
                    for job in publisher_jobs.values()
                )
            )
            assert used and used <= declared, (path, caller, used)


def test_release_and_nightly_publish_the_uploaded_wheels() -> None:
    """The smoke test and both publishers fetch the artifact the build uploads."""
    jobs = _load_workflow(BUILD_WORKFLOW)["jobs"]
    uploaded = _artifact_names(_steps(jobs.values()), "upload-artifact")
    assert len(uploaded) == 1
    assert _artifact_names(_steps(jobs.values()), "download-artifact") == uploaded
    for path in PUBLISHERS:
        consumers = _consumers(_load_workflow(path)["jobs"])
        assert uploaded <= _artifact_names(_steps(consumers), "download-artifact"), path

    # The release job is skipped unless its path filter matches a changed file.
    release_jobs = _load_workflow(RELEASE_WORKFLOW)["jobs"]
    gates = [
        release_jobs[name] for job in _consumers(release_jobs) for name in _needs(job)
    ]
    filters = "\n".join(
        step["with"]["filters"]
        for step in _steps(gates)
        if step.get("uses", "").startswith("dorny/paths-filter@")
    )
    for path in (BUILD_WORKFLOW, CIBW_CONFIG, BEFORE_ALL, VERIFY):
        assert f"'{path}'" in filters, path


def test_cibuildwheel_config_matches_the_build_step() -> None:
    """The XPU config builds regular x86_64 CPythons and gets the step's inputs."""
    steps = next(
        job["steps"]
        for job in _load_workflow(BUILD_WORKFLOW)["jobs"].values()
        if any(
            "-m cibuildwheel" in step.get("run", "") for step in job.get("steps", [])
        )
    )
    build = next(step for step in steps if "-m cibuildwheel" in step.get("run", ""))
    assert f"--config-file {CIBW_CONFIG}" in build["run"]
    # The version the build stamps into every wheel carries the +xpu local segment.
    prepare = next(
        step
        for step in steps
        if step.get("uses") == "./.github/actions/build-artifacts"
    )
    assert prepare["with"]["version_suffix"] == "+xpu"

    config = tomllib.loads(repo_path(CIBW_CONFIG).read_text())["tool"]["cibuildwheel"]
    # cibuildwheel reads CIBW_* on the host; the rest reach the container only
    # through environment-pass.
    container_env = {name for name in build["env"] if not name.startswith("CIBW_")}
    assert container_env <= set(config["environment-pass"])

    def selected(identifier: str) -> bool:
        """Apply cibuildwheel's fnmatch build/skip selection to ``identifier``."""
        return any(fnmatch(identifier, p) for p in config["build"].split()) and not any(
            fnmatch(identifier, p) for p in config.get("skip", "").split()
        )

    assert selected("cp311-manylinux_x86_64")
    assert selected("cp314-manylinux_x86_64")
    assert not selected("cp314-manylinux_aarch64")
    # The extensions do not declare free-threading support: 3.14t re-enables the GIL.
    assert not selected("cp314t-manylinux_x86_64")

    # PIP_CONSTRAINT is the file before-all writes into cibuildwheel's /project copy.
    assert BEFORE_ALL in config["before-all"]
    constraint = PurePosixPath(config["environment"]["PIP_CONSTRAINT"])
    assert constraint.parent == PurePosixPath("/project")
    assert constraint.name in repo_path(BEFORE_ALL).read_text()

    # torch and the SYCL runtime come from the runtime environment, not the wheel.
    repair = config["linux"]["repair-wheel-command"]
    for library in ("libtorch", "libc10", "libsycl"):
        assert re.search(rf"--exclude\s+'?{library}", repair), library

# SPDX-License-Identifier: Apache-2.0
"""Static contract tests for the multi-CPython XPU wheel build and release wiring.

The runtime image fixes torch; the build derives the PyTorch builder image, the
SYCL runtime and the CPython range from it, builds one wheel per ABI with
cibuildwheel, and publishes them all.
"""

# Standard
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
CIBW_CONFIG = ".github/cibuildwheel/xpu.toml"
BEFORE_ALL = ".github/scripts/cibw_xpu_before_all.sh"
VERIFY = ".github/scripts/verify_xpu_wheels.sh"
ARTIFACT = "release-xpu-artifacts"


def _load_workflow(relative_path: str) -> dict[str, Any]:
    """Load a GitHub Actions workflow without YAML 1.1 key coercion."""
    return yaml.load(repo_path(relative_path).read_text(), Loader=yaml.BaseLoader)


def _step(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(step for step in steps if step.get("name") == name)


def _referenced_outputs(text: str, job: str) -> set[str]:
    """Return the ``needs.<job>.outputs.*`` names that ``text`` uses."""
    return set(re.findall(rf"needs\.{re.escape(job)}\.outputs\.(\w+)", text))


def _declared_outputs() -> set[str]:
    """Return the outputs the reusable XPU build workflow declares."""
    workflow = _load_workflow(BUILD_WORKFLOW)
    return set(workflow["on"]["workflow_call"]["outputs"])


def test_wheels_are_built_in_the_builder_resolved_from_the_runtime_image() -> None:
    """cibuildwheel gets its image, Python range and torch from the resolve job."""
    jobs = _load_workflow(BUILD_WORKFLOW)["jobs"]
    resolve = jobs["resolve-xpu-toolchain"]
    read = _step(resolve["steps"], "Read torch toolchain from the runtime image")
    assert read["env"]["XPU_IMAGE"] == "${{ inputs.xpu_image }}"
    # The builder tagged with torch's commit has the matching DPC++, unlike the
    # moving xpu tags; the digest pins the image cibuildwheel pulls.
    builder = _step(resolve["steps"], "Resolve the PyTorch XPU builder image")
    assert builder["env"]["GIT_VERSION"] == "${{ steps.runtime.outputs.git_version }}"
    assert "manylinux2_28-builder:xpu-${GIT_VERSION}" in builder["run"]
    assert '"image=${tag%%:*}@${digest}"' in builder["run"]
    assert resolve["outputs"]["builder_image"] == "${{ steps.builder.outputs.image }}"

    build = jobs["build-xpu-artifacts"]
    assert build["needs"] == "resolve-xpu-toolchain"
    prepare = _step(build["steps"], "Prepare artifact build")
    assert prepare["with"]["version_suffix"] == "+xpu"
    assert prepare["with"]["dev_version"] == "${{ inputs.dev_version }}"
    cibw = _step(build["steps"], "Build XPU wheels with cibuildwheel")
    assert f"--config-file {CIBW_CONFIG}" in cibw["run"]
    resolved = "${{ needs.resolve-xpu-toolchain.outputs.%s }}"
    assert cibw["env"]["CIBW_MANYLINUX_X86_64_IMAGE"] == resolved % "builder_image"
    assert cibw["env"]["CIBW_PROJECT_REQUIRES_PYTHON"] == resolved % "requires_python"
    assert cibw["env"]["TORCH_XPU_VERSION"] == resolved % "torch_version"
    assert cibw["env"]["XPU_SYCL_RUNTIME_VERSION"] == resolved % "sycl_runtime_version"
    assert (
        cibw["env"]["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE"]
        == "${{ steps.prepare.outputs.version }}"
    )
    used = _referenced_outputs(str(cibw["env"]), "resolve-xpu-toolchain")
    assert used <= set(resolve["outputs"])
    verify = _step(build["steps"], "Verify XPU wheels")
    assert f"{VERIFY} dist/*.whl" in verify["run"]
    upload = _step(build["steps"], "Upload XPU release artifacts to GHA")
    assert upload["id"] == "upload"
    assert upload["with"]["name"] == ARTIFACT

    smoke = jobs["smoke-test-xpu-wheel"]
    assert "build-xpu-artifacts" in smoke["needs"]
    assert _step(smoke["steps"], "Fetch XPU wheels")["with"]["name"] == ARTIFACT
    install = _step(smoke["steps"], "Smoke-check wheel install in XPU runtime image")
    # The documented install: pip picks the wheel for the image's Python.
    assert "--no-index --find-links" in install["run"]
    assert install["env"]["XPU_IMAGE"] == "${{ inputs.xpu_image }}"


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


def test_cibuildwheel_config_builds_and_checks_xpu_wheels() -> None:
    """x86_64 only, torch pinned via before-all, torch/SYCL left to the runtime."""
    config = tomllib.loads(repo_path(CIBW_CONFIG).read_text())["tool"]["cibuildwheel"]
    assert config["build"] == "cp3*-manylinux_x86_64"
    assert {
        "TORCH_XPU_VERSION",
        "XPU_SYCL_RUNTIME_VERSION",
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE",
    } <= set(config["environment-pass"])
    assert config["before-all"] == f"bash {{project}}/{BEFORE_ALL} {{project}}"
    environment = config["environment"]
    assert environment["BUILD_WITH_SYCL"] == "1"
    assert environment["PIP_EXTRA_INDEX_URL"] == "https://download.pytorch.org/whl/xpu"
    # The file before-all writes into the container's project copy.
    assert environment["PIP_CONSTRAINT"] == "/project/cibw-xpu-constraints.txt"
    # cibuildwheel's build Python must stay first on PATH.
    assert environment["PATH"].startswith("$PATH:")

    repair = config["linux"]["repair-wheel-command"]
    assert "--plat manylinux_2_28_x86_64" in repair
    for library in ("libtorch*.so*", "libc10*.so*", "libsycl.so*"):
        assert f"--exclude '{library}'" in repair
    assert any("lmcache.xpu_ops" in command for command in config["test-command"])


def test_release_and_nightly_publish_every_xpu_wheel() -> None:
    """Both publishers upload the whole artifact and use only declared outputs."""
    jobs = _load_workflow(".github/workflows/publish.yml")["jobs"]
    assert jobs["build-xpu"]["uses"] == f"./{BUILD_WORKFLOW}"
    release = jobs["publish-xpu-github-release"]
    fetch = _step(release["steps"], "Fetch XPU release artifacts")
    assert fetch["with"]["name"] == ARTIFACT
    publish = _step(release["steps"], "Publish XPU wheels to dedicated GitHub Release")
    assert 'gh release create "${{ github.ref_name }}-xpu"' in publish["run"]
    assert publish["run"].rstrip().endswith("dist/*.whl")
    used = _referenced_outputs(publish["run"], "build-xpu")
    assert "torch_version" in used
    assert used <= _declared_outputs()
    path_filter = next(s for s in jobs["changes"]["steps"] if s.get("id") == "filter")
    for path in (BUILD_WORKFLOW, CIBW_CONFIG, BEFORE_ALL, VERIFY):
        assert f"'{path}'" in path_filter["with"]["filters"]

    nightly = _load_workflow(".github/workflows/nightly_build.yml")["jobs"]
    build = nightly["nightly-xpu-wheel"]
    assert build["uses"] == f"./{BUILD_WORKFLOW}"
    assert build["with"]["dev_version"] == "true"
    step = _step(
        nightly["publish-nightly-xpu"]["steps"],
        "Publish XPU wheels to rolling nightly-xpu release",
    )
    assert step["run"].rstrip().endswith("dist/xpu/*")
    used = _referenced_outputs(str(step["env"]), "nightly-xpu-wheel")
    assert used and used <= _declared_outputs()

# SPDX-License-Identifier: Apache-2.0
"""Generate Python gRPC bindings from LMCache service schemas.

Each ``_proto_gen`` package mirrors the ``protos`` directory next to it, and
every such pair under ``lmcache`` is built. Pass package names to build only
those. Run it as a file from the repository root,
the way ``setup.py`` and CI do::

    python lmcache/v1/transport/grpc/_proto_gen/_generate.py
"""

# Standard
from pathlib import Path
import argparse
import re
import subprocess
import sys

GENERATED_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GENERATED_DIR.parents[4]
GENERATED_PACKAGE = "lmcache.v1.transport.grpc._proto_gen"


def _find_generated_packages() -> tuple[str, ...]:
    """Return every ``_proto_gen`` package with a ``protos`` directory beside it.

    The transport package comes first because the others may import its
    schemas.
    """
    found = {
        ".".join(path.relative_to(PROJECT_ROOT).parts)
        for path in (PROJECT_ROOT / "lmcache").rglob("_proto_gen")
        if (path / "__init__.py").is_file() and (path.parent / "protos").is_dir()
    }
    found.discard(GENERATED_PACKAGE)
    return (GENERATED_PACKAGE, *sorted(found))


GENERATED_PACKAGES = _find_generated_packages()

SPDX_HEADER = "# SPDX-License-Identifier: Apache-2.0\n"
MYPY_IGNORE = "# mypy: ignore-errors\n"
RUFF_IGNORE = "# ruff: noqa\n"
FORMAT_OFF = "# fmt: off\n"
ISORT_SKIP = "# isort: skip_file\n"
PB2_IMPORT_RE = re.compile(
    r"^(?:from (?P<parent>[\w.]+) import |import )"
    r"(?P<module>\w+_pb2) as (?P<alias>\w+)$",
    re.MULTILINE,
)


def _package_dir(generated_package: str) -> Path:
    """Return the source directory of a package under ``PROJECT_ROOT``."""
    return PROJECT_ROOT.joinpath(*generated_package.split("."))


def _generated_files(directory: Path) -> tuple[Path, ...]:
    """Return generated protobuf modules, stubs, and gRPC modules."""
    return (
        tuple(directory.rglob("*_pb2.py"))
        + tuple(directory.rglob("*_pb2.pyi"))
        + tuple(directory.rglob("*_pb2_grpc.py"))
    )


def _cleanup_generated_files(generated_dir: Path, proto_dir: Path) -> None:
    """Remove current output and legacy output next to the proto sources."""
    for path in _generated_files(generated_dir) + _generated_files(proto_dir):
        path.unlink(missing_ok=True)


def _patch_generated_file(path: Path, module_packages: dict[str, str]) -> None:
    """Qualify generated imports with their Python packages and add headers.

    Args:
        path: A generated Python module or type stub.
        module_packages: Protobuf module names relative to a ``protos``
            directory, such as ``cache_server.client.lookup_service_pb2``, mapped to the
            Python package that holds them.
    """

    def qualify_import(match: re.Match[str]) -> str:
        parent, module, alias = match.group("parent", "module", "alias")
        package = module_packages.get(f"{parent}.{module}" if parent else module)
        if package is None:
            return match[0]
        return f"from {package} import {module} as {alias}"

    text = PB2_IMPORT_RE.sub(qualify_import, path.read_text())
    prefix = ""
    if not text.startswith(SPDX_HEADER):
        prefix += SPDX_HEADER
    if path.suffix == ".py":
        if MYPY_IGNORE not in text.splitlines()[:5]:
            prefix += MYPY_IGNORE
    else:
        if RUFF_IGNORE not in text.splitlines()[:5]:
            prefix += RUFF_IGNORE
        if FORMAT_OFF not in text.splitlines()[:5]:
            prefix += FORMAT_OFF
        if ISORT_SKIP not in text.splitlines()[:5]:
            prefix += ISORT_SKIP
    path.write_text(prefix + text)


def _check_generated_imports(
    generated_files: tuple[Path, ...],
    generated_package: str = GENERATED_PACKAGE,
) -> bool:
    """Import generated modules without importing ``lmcache.__init__``."""
    package_dir = _package_dir(generated_package)
    module_names = tuple(
        ".".join(path.relative_to(package_dir).with_suffix("").parts)
        for path in generated_files
        if path.suffix == ".py"
    )
    script = f"""
from pathlib import Path
import importlib
import sys
import types

package = {generated_package!r}
project_root = Path({str(PROJECT_ROOT)!r})
generated_dir = Path({str(_package_dir(generated_package))!r})
parts = package.split(".")

for index in range(1, len(parts) + 1):
    name = ".".join(parts[:index])
    package_path = (
        generated_dir
        if index == len(parts)
        else project_root.joinpath(*parts[:index])
    )
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = [str(package_path)]
        sys.modules[name] = module
    parent_name, _, child_name = name.rpartition(".")
    if parent_name:
        setattr(sys.modules[parent_name], child_name, module)

for stem in {module_names!r}:
    importlib.import_module(f"{{package}}.{{stem}}")
"""
    return subprocess.call([sys.executable, "-c", script], cwd=PROJECT_ROOT) == 0


def generate(generated_package: str = GENERATED_PACKAGE) -> None:
    """Generate all protobuf and gRPC modules of one ``_proto_gen`` package.

    Args:
        generated_package: Dotted name of the package that receives the
            generated modules; its directory must exist under the project
            root. Defaults to the multiprocess transport bindings.

    Note:
        Generate the transport bindings first: other packages may import
        their schemas. ``GENERATED_PACKAGES`` has this order.

    Raises:
        RuntimeError: If no schemas exist, compilation fails, or a generated
            module cannot be imported.
    """
    generated_dir = _package_dir(generated_package)
    proto_dir = generated_dir.parent / "protos"
    proto_files = tuple(sorted(proto_dir.rglob("*.proto")))
    if not proto_files:
        raise RuntimeError(f"No proto sources found under {proto_dir}")

    # Third Party
    from grpc_tools import protoc

    # Other packages may import the transport schemas.
    transport_proto_dir = _package_dir(GENERATED_PACKAGE).parent / "protos"
    module_packages: dict[str, str] = {}
    for source_dir, package in (
        (transport_proto_dir, GENERATED_PACKAGE),
        (proto_dir, generated_package),
    ):
        for proto in source_dir.rglob("*.proto"):
            parts = proto.relative_to(source_dir).with_suffix("").parts
            module_packages[".".join(parts) + "_pb2"] = ".".join((package, *parts[:-1]))

    _cleanup_generated_files(generated_dir, proto_dir)
    result = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{proto_dir}",
            f"-I{transport_proto_dir}",
            f"--python_out={generated_dir}",
            f"--pyi_out={generated_dir}",
            f"--grpc_python_out={generated_dir}",
            *(str(path) for path in proto_files),
        ]
    )
    if result != 0:
        raise RuntimeError(f"grpc_tools.protoc failed with exit code {result}")

    generated_files = _generated_files(generated_dir)
    for path in generated_files:
        _patch_generated_file(path, module_packages)

    if not _check_generated_imports(generated_files, generated_package):
        _cleanup_generated_files(generated_dir, proto_dir)
        raise RuntimeError("Generated gRPC modules failed their import check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "generated_packages",
        nargs="*",
        default=GENERATED_PACKAGES,
        help="Dotted names of the _proto_gen packages to build (default: all).",
    )
    for package in parser.parse_args().generated_packages:
        generate(package)

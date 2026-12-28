# SPDX-License-Identifier: Apache-2.0
"""Download the XPU wheel built by the current GitHub Actions run.

The artifact holds one wheel per CPython ABI; this prints the path of the one
built for the running interpreter.
"""

# Standard
from http.client import HTTPMessage
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import hashlib
import io
import os
import re
import sys
import sysconfig
import tempfile
import zipfile


def interpreter_abi_tag() -> str:
    """Return the wheel ABI tag of the running interpreter.

    Returns:
        ``cpXY`` for CPython X.Y, with a ``t`` suffix (``cpXYt``) on a
        free-threaded build, i.e. when ``sysconfig``'s ``Py_GIL_DISABLED`` is
        set. This is the ABI tag of the wheel built for this interpreter.
    """
    free_threaded = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    return f"cp{sys.version_info.major}{sys.version_info.minor}{free_threaded}"


def select_wheel(names: list[str], abi_tag: str) -> str:
    """Return the one LMCache wheel in ``names`` built for ``abi_tag``.

    Args:
        names: Member names of the wheel artifact archive.
        abi_tag: Wheel ABI tag to select, e.g. ``cp314`` or ``cp314t``.

    Returns:
        The matching member name. It is a bare file name, safe to join to a
        directory.

    Raises:
        RuntimeError: If no name, or more than one, is a bare
            ``lmcache-<version>-<python>-<abi_tag>-<platform>.whl`` file
            name; the message lists ``names``.
    """
    # The ABI tag, not the python tag, tells cp314t (cp314-cp314t) from cp314.
    pattern = (
        r"lmcache-[A-Za-z0-9_.+]+-[a-z0-9]+-"
        + re.escape(abi_tag)
        + r"-[a-z0-9_.]+\.whl"
    )
    matches = [name for name in names if re.fullmatch(pattern, name)]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one LMCache wheel for {abi_tag}, found {len(matches)} in: "
            + ", ".join(names)
        )
    return matches[0]


class _GitHubRedirects(HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        url: str,
    ) -> Request | None:
        redirected = super().redirect_request(request, fp, code, msg, headers, url)
        if (
            redirected is not None
            and urlsplit(url).hostname != urlsplit(request.full_url).hostname
        ):
            redirected.remove_header("Authorization")
        return redirected


def main() -> None:
    """Fetch and verify the requested wheel artifact; print this ABI's wheel.

    Reads the artifact ID, its SHA-256 digest, and a GitHub token from
    ``XPU_WHEEL_ARTIFACT_ID``, ``XPU_WHEEL_ARTIFACT_DIGEST`` and
    ``GITHUB_TOKEN``, writes the wheel built for this interpreter's ABI tag to
    a new temporary directory, and prints its path.

    Raises:
        KeyError: If one of those environment variables is unset.
        ValueError: If the artifact ID or digest is malformed, or the token is
            empty.
        OSError: If the download fails, e.g. ``urllib.error.HTTPError``.
        RuntimeError: If the archive fails SHA-256 validation or does not hold
            exactly one wheel for this interpreter's ABI tag.
    """
    artifact_id = os.environ["XPU_WHEEL_ARTIFACT_ID"]
    expected_digest = os.environ["XPU_WHEEL_ARTIFACT_DIGEST"]
    token = os.environ["GITHUB_TOKEN"]
    if (
        not re.fullmatch(r"[0-9]+", artifact_id)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_digest)
        or not token
    ):
        raise ValueError(
            "Wheel artifact ID, SHA-256 digest, and GitHub token are required"
        )

    request = Request(
        f"https://api.github.com/repos/LMCache/LMCache/actions/artifacts/{artifact_id}/zip",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
    )
    with build_opener(_GitHubRedirects()).open(request, timeout=120) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != expected_digest.removeprefix("sha256:"):
        raise RuntimeError(
            f"XPU wheel artifact {artifact_id} failed SHA-256 validation"
        )

    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        wheel = select_wheel(bundle.namelist(), interpreter_abi_tag())
        wheel_path = Path(tempfile.mkdtemp(prefix="lmcache-xpu-wheel-")) / wheel
        wheel_path.write_bytes(bundle.read(wheel))
    print(wheel_path)


if __name__ == "__main__":
    main()

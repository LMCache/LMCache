# SPDX-License-Identifier: Apache-2.0
"""PyPI and Docker registry probes with explicit PRESENT/MISSING/UNKNOWN state."""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import json
import time
import urllib.error
import urllib.request

# Local
# First Party (relative within release package)
from .gates import verify_docker_manifest

DOCKER_ACCEPT_HEADER = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json"
)


class RegistryStatus(str, Enum):
    """Explicit tri-state returned by external registry probes."""

    PRESENT = "PRESENT"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PyPIVersionsProbe:
    """Result of querying all published versions of a PyPI distribution."""

    status: RegistryStatus
    versions: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class PyPIVersionProbe:
    """Result of querying a single package version on PyPI."""

    status: RegistryStatus
    files: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class DockerManifestProbe:
    """Result of querying a Docker registry manifest list/index."""

    status: RegistryStatus
    digest: str = ""
    manifest_valid: bool = False
    error: str | None = None


def _http_get_json(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: int,
    retries: int,
    retry_delay_sec: float,
) -> tuple[dict[str, Any] | None, dict[str, str], int | None, str | None]:
    """Fetch JSON over HTTPS with bounded retries and HTTP status reporting.

    Args:
        url: Target HTTPS URL.
        headers: HTTP request headers.
        timeout_sec: Per-attempt socket timeout in seconds.
        retries: Total number of attempts before returning failure.
        retry_delay_sec: Sleep duration between retryable failures.

    Returns:
        Tuple of ``(json_payload, resp_headers, http_status, error_message)``.
    """
    last_err: str | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return json.loads(raw), hdrs, int(resp.status), None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, {}, 404, None
            last_err = f"HTTP {exc.code}: {exc.reason}"
        except (OSError, TimeoutError, urllib.error.URLError, ValueError) as exc:
            last_err = str(exc)
        if attempt + 1 < retries and retry_delay_sec > 0:
            time.sleep(retry_delay_sec)
    return None, {}, None, last_err


def probe_pypi_versions(
    package: str = "lmcache",
    *,
    timeout_sec: int = 10,
    retries: int = 2,
    retry_delay_sec: float = 1.0,
) -> PyPIVersionsProbe:
    """Query published versions on PyPI, returning UNKNOWN on network errors.

    Args:
        package: PyPI distribution name.
        timeout_sec: HTTP timeout per attempt.
        retries: Number of attempts on transient failures.
        retry_delay_sec: Pause between retries.

    Returns:
        ``PyPIVersionsProbe`` distinguishing PRESENT, MISSING, and UNKNOWN.
    """
    payload, _, status, err = _http_get_json(
        f"https://pypi.org/pypi/{package}/json",
        headers={"User-Agent": "lmcache-release-verifier"},
        timeout_sec=timeout_sec,
        retries=retries,
        retry_delay_sec=retry_delay_sec,
    )
    if status == 404:
        return PyPIVersionsProbe(status=RegistryStatus.MISSING)
    if payload is None:
        return PyPIVersionsProbe(status=RegistryStatus.UNKNOWN, error=err)
    releases = payload.get("releases", {})
    if not isinstance(releases, dict):
        return PyPIVersionsProbe(
            status=RegistryStatus.UNKNOWN, error="Invalid PyPI releases schema"
        )
    versions = [str(ver) for ver, files in releases.items() if files]
    return PyPIVersionsProbe(status=RegistryStatus.PRESENT, versions=versions)


def probe_pypi_version(
    version: str,
    *,
    package: str = "lmcache",
    timeout_sec: int = 15,
    retries: int = 2,
    retry_delay_sec: float = 1.0,
) -> PyPIVersionProbe:
    """Query a specific package version on PyPI with explicit status.

    Args:
        version: Exact PEP 440 version string without leading ``v``.
        package: PyPI distribution name.
        timeout_sec: HTTP timeout per attempt.
        retries: Number of attempts on transient failures.
        retry_delay_sec: Pause between retries.

    Returns:
        ``PyPIVersionProbe`` with ``files`` populated when PRESENT.
    """
    payload, _, status, err = _http_get_json(
        f"https://pypi.org/pypi/{package}/{version}/json",
        headers={"User-Agent": "lmcache-release-verifier"},
        timeout_sec=timeout_sec,
        retries=retries,
        retry_delay_sec=retry_delay_sec,
    )
    if status == 404:
        return PyPIVersionProbe(status=RegistryStatus.MISSING)
    if payload is None:
        return PyPIVersionProbe(status=RegistryStatus.UNKNOWN, error=err)
    urls = payload.get("urls", [])
    if not isinstance(urls, list) or not urls:
        return PyPIVersionProbe(status=RegistryStatus.MISSING)
    return PyPIVersionProbe(status=RegistryStatus.PRESENT, files=urls)


def probe_docker_manifest(
    repository: str,
    tag: str,
    *,
    timeout_sec: int = 15,
    retries: int = 2,
    retry_delay_sec: float = 1.0,
) -> DockerManifestProbe:
    """Probe a Docker Hub multi-arch manifest index with explicit tri-state.

    Args:
        repository: Docker Hub repository (for example ``lmcache/vllm-openai``).
        tag: Image tag to query.
        timeout_sec: HTTP timeout per attempt.
        retries: Number of attempts on transient failures.
        retry_delay_sec: Pause between retries.

    Returns:
        ``DockerManifestProbe`` distinguishing PRESENT, MISSING, and UNKNOWN.
    """
    tok_payload, _, _, tok_err = _http_get_json(
        f"https://auth.docker.io/token?service=registry.docker.io"
        f"&scope=repository:{repository}:pull",
        headers={"User-Agent": "lmcache-release-verifier"},
        timeout_sec=timeout_sec,
        retries=retries,
        retry_delay_sec=retry_delay_sec,
    )
    if tok_payload is None or not tok_payload.get("token"):
        return DockerManifestProbe(
            status=RegistryStatus.UNKNOWN,
            error=tok_err or "Docker token response missing token",
        )
    token = str(tok_payload["token"])
    payload, hdrs, status, err = _http_get_json(
        f"https://registry-1.docker.io/v2/{repository}/manifests/{tag}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": DOCKER_ACCEPT_HEADER,
        },
        timeout_sec=timeout_sec,
        retries=retries,
        retry_delay_sec=retry_delay_sec,
    )
    if status == 404:
        return DockerManifestProbe(status=RegistryStatus.MISSING)
    if payload is None:
        return DockerManifestProbe(status=RegistryStatus.UNKNOWN, error=err)
    valid = verify_docker_manifest(payload).passed
    digest = hdrs.get("docker-content-digest", "")
    return DockerManifestProbe(
        status=RegistryStatus.PRESENT,
        digest=digest,
        manifest_valid=valid,
        error=None if valid else "Docker manifest missing required architectures",
    )


def verify_docker_latest_parity(
    repository: str,
    version_tag: str,
    *,
    timeout_sec: int = 15,
    retries: int = 2,
) -> tuple[RegistryStatus, str]:
    """Verify ``version_tag`` and ``latest`` share a valid multi-arch digest.

    Args:
        repository: Docker Hub repository (for example ``lmcache/vllm-openai``).
        version_tag: Immutable release tag (for example ``v0.6.0``).
        timeout_sec: HTTP timeout per attempt.
        retries: Number of attempts on transient failures.

    Returns:
        Tuple of ``(RegistryStatus, explanation_message)``.
    """
    ver_probe = probe_docker_manifest(
        repository, version_tag, timeout_sec=timeout_sec, retries=retries
    )
    if ver_probe.status == RegistryStatus.UNKNOWN:
        return RegistryStatus.UNKNOWN, f"{version_tag}: {ver_probe.error}"
    if ver_probe.status == RegistryStatus.MISSING or not ver_probe.manifest_valid:
        return (
            RegistryStatus.MISSING,
            ver_probe.error or f"{version_tag} manifest missing or invalid",
        )
    lat_probe = probe_docker_manifest(
        repository, "latest", timeout_sec=timeout_sec, retries=retries
    )
    if lat_probe.status == RegistryStatus.UNKNOWN:
        return RegistryStatus.UNKNOWN, f"latest: {lat_probe.error}"
    if lat_probe.status == RegistryStatus.MISSING or not lat_probe.manifest_valid:
        return (
            RegistryStatus.MISSING,
            lat_probe.error or "latest manifest missing or invalid",
        )
    if not ver_probe.digest or ver_probe.digest != lat_probe.digest:
        return (
            RegistryStatus.MISSING,
            f"Digest mismatch: {version_tag}={ver_probe.digest!r} "
            f"vs latest={lat_probe.digest!r}",
        )
    return RegistryStatus.PRESENT, f"Verified digest {ver_probe.digest}"

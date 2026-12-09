# SPDX-License-Identifier: Apache-2.0
"""Shared HTTP helpers for CLI commands."""

# Standard
from collections.abc import Mapping
from http.client import IncompleteRead
from typing import Any
import argparse
import codecs
import json
import sys
import urllib.error
import urllib.request

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.security.api_key import API_KEY_ENV_VAR
from lmcache.v1.transport.auth import (
    load_request_client_api_key,
    request_client_auth_headers,
)

logger = init_logger(__name__)

DEFAULT_URLS: dict[str, str] = {
    "kvcache": "http://localhost:8080",
    "engine": "http://localhost:8000",
}

# Upper bound on error-body bytes read for a diagnostic; the rest of an
# oversized body is not buffered, and the response is closed either way.
_MAX_ERROR_BODY_BYTES = 4096


# Spelled out rather than built from API_KEY_ENV_VAR: CodeQL treats any value
# derived from a name containing "API_KEY" as a secret and flags logging it.
UNAUTHORIZED_HINT = (
    "the server requires an API key; set LMCACHE_API_KEY or pass --api-key-file"
)


class CLIHTTPError(Exception):
    """Raised when a CLI HTTP request fails."""


def add_api_key_file_arg(parser: argparse.ArgumentParser) -> None:
    """Register ``--api-key-file`` on a command that calls an LMCache service.

    Only commands whose requests go to an LMCache MP server or coordinator
    register it; the key must never reach an inference engine.

    Args:
        parser: Parser of the command that sends the requests.
    """
    parser.add_argument(
        "--api-key-file",
        type=str,
        default=None,
        metavar="PATH",
        help="Send the API key in PATH to an LMCache server or coordinator "
        f"that requires one. Without it, {API_KEY_ENV_VAR} or "
        f"{API_KEY_ENV_VAR}_FILE is used when set.",
    )


def lmcache_api_key(args: argparse.Namespace) -> str | None:
    """Load the API key a CLI command sends to an LMCache service.

    ``--api-key-file`` takes precedence; otherwise the key comes from the
    environment variables the MP server and coordinator also read. Loading
    reuses :func:`lmcache.v1.transport.auth.load_request_client_api_key`, so
    the CLI picks a key exactly like the services do for each other. Commands
    that open a request-transport client pass this key to it; HTTP requests
    use :func:`lmcache_auth_headers`.

    Args:
        args: Parsed arguments of a command that registered
            :func:`add_api_key_file_arg`.

    Returns:
        The key, or ``None`` when no key is configured.

    Raises:
        SystemExit: With status 2 when the key file cannot be read or holds
            no single key, or when both key environment variables are set.
    """
    api_key_file = getattr(args, "api_key_file", None)
    key_files = (api_key_file,) if api_key_file else ()
    try:
        return load_request_client_api_key(key_files=key_files)
    except (OSError, ValueError) as exc:
        logger.error("Cannot load the API key: %s", exc)
        sys.exit(2)


def lmcache_auth_headers(args: argparse.Namespace) -> dict[str, str]:
    """Build the headers that authenticate a CLI request to an LMCache service.

    The key is loaded by :func:`lmcache_api_key`, with the same precedence.

    Args:
        args: Parsed arguments of a command that registered
            :func:`add_api_key_file_arg`.

    Returns:
        An ``Authorization: Bearer`` header, or an empty mapping when no key
        is configured.

    Raises:
        SystemExit: With status 2 when the key cannot be loaded, as
            :func:`lmcache_api_key` describes.
    """
    api_key = lmcache_api_key(args)
    if api_key is None:
        return {}
    return request_client_auth_headers(api_key=api_key)


def normalize_url(url: str) -> str:
    """Ensure *url* has an ``http://`` or ``https://`` scheme.

    Existing HTTP(S) schemes are recognized case-insensitively.

    Args:
        url: The URL string to normalize.

    Returns:
        The normalized URL string with a scheme and without trailing slashes.
    """
    if not url.lower().startswith(("http://", "https://")):
        url = f"http://{url}"
    return url.rstrip("/")


def _error_body(url: str, exc: urllib.error.HTTPError) -> tuple[str, bool]:
    """Read a bounded prefix of an HTTP error body for diagnostics.

    Preserves the diagnostics ``describe`` already guarantees: a body
    that ends before the response's effective length is reported as an
    incomplete response, and undecodable bytes as a read failure. A
    multi-byte character split by the bound is the one tolerated defect:
    the prefix is all that is shown either way.

    Args:
        url: The URL the failed request targeted (used in error messages).
        exc: The HTTP error whose response body should be read.

    Returns:
        ``(body, truncated)`` — the decoded body text and whether the
        bound truncated the body at all.

    Raises:
        CLIHTTPError: When the body cannot be read or decoded; the
            original failure is chained as the cause.
    """
    try:
        # The length the client expects for this response, read before
        # read() consumes it: 0 for HEAD and 204/304 (which carry no body
        # regardless of Content-Length, RFC 9110 section 8.6), None when
        # chunked — an interrupted chunk makes read() raise below.
        expected = getattr(getattr(exc, "fp", None), "length", None)
        raw = exc.read(_MAX_ERROR_BODY_BYTES + 1)
    except IncompleteRead as read_exc:
        raise CLIHTTPError(
            f"Incomplete HTTP response from {url}: {read_exc}"
        ) from read_exc
    except OSError as read_exc:
        raise CLIHTTPError(
            f"Cannot read HTTP {exc.code} response from {url}: {read_exc}"
        ) from read_exc
    finally:
        exc.close()

    # A bounded read returns a short body instead of raising when the
    # server declares Content-Length and closes early; detect that.
    if isinstance(expected, int) and len(raw) < min(
        expected, _MAX_ERROR_BODY_BYTES + 1
    ):
        incomplete = IncompleteRead(raw, expected - len(raw))
        raise CLIHTTPError(
            f"Incomplete HTTP response from {url}: {incomplete}"
        ) from incomplete

    truncated = len(raw) > _MAX_ERROR_BODY_BYTES
    try:
        # Incremental strict decode: a character split by the bound is
        # tolerated, invalid bytes anywhere in the prefix are not.
        decoder = codecs.getincrementaldecoder("utf-8")()
        body = decoder.decode(raw[:_MAX_ERROR_BODY_BYTES], final=not truncated)
    except UnicodeDecodeError as read_exc:
        raise CLIHTTPError(
            f"Cannot read HTTP {exc.code} response from {url}: {read_exc}"
        ) from read_exc
    return body, truncated


def _detail_from_body(body: str) -> str | None:
    """Extract a human-readable reason from a JSON error body.

    Prefers FastAPI-style ``{"detail": ...}`` bodies, then the ``error``
    and ``message`` keys used by some endpoints.

    Args:
        body: The decoded error body text.

    Returns:
        The explanation, or ``None`` when the body is not a JSON object
        carrying one of the known fields.
    """
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail") or payload.get("error") or payload.get("message")
    if not detail:
        return None
    return detail if isinstance(detail, str) else json.dumps(detail)


def fetch_json(
    url: str,
    timeout: int = 10,
    headers: Mapping[str, str] | None = None,
    *,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    report_503_as_unhealthy: bool = True,
) -> dict[str, Any]:
    """Send an HTTP request and return the parsed JSON body.

    Args:
        url: The URL to request.
        timeout: Request timeout in seconds.
        headers: Extra request headers, such as from
            :func:`lmcache_auth_headers`.
        method: HTTP method (e.g. ``"GET"``, ``"POST"``).
        data: Optional JSON body to send with the request.
        report_503_as_unhealthy: Use the legacy ``Server unhealthy`` prefix for
            HTTP 503. If false, include the HTTP status and URL.

    Returns:
        The parsed JSON response as a dictionary.

    Raises:
        CLIHTTPError: On network or HTTP errors — including the server's
            ``detail``/``error``/``message`` explanation from JSON error
            bodies when present — and on JSON decoding errors. A 401
            names how to supply an API key.
    """
    body = None
    request_headers = dict(headers or {})
    if data is not None:
        body = json.dumps(data).encode()
        request_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            exc.close()
            raise CLIHTTPError(f"HTTP 401 from {url}: {UNAUTHORIZED_HINT}") from exc
        error_body, truncated = _error_body(url, exc)
        detail = _detail_from_body(error_body)
        if exc.code == 503:
            # A 503 can carry its diagnostic in the raw response body.
            reason = detail if detail is not None else error_body
            if truncated and detail is None:
                reason += " [truncated]"
            if report_503_as_unhealthy:
                raise CLIHTTPError(f"Server unhealthy: {reason}") from exc
        else:
            reason = detail if detail is not None else str(exc.reason)
        raise CLIHTTPError(f"HTTP {exc.code} from {url}: {reason}") from exc
    except urllib.error.URLError as exc:
        raise CLIHTTPError(f"Cannot connect to {url}: {exc.reason}") from exc
    except IncompleteRead as exc:
        raise CLIHTTPError(f"Incomplete HTTP response from {url}: {exc}") from exc
    except ValueError as exc:
        raise CLIHTTPError(f"Invalid JSON response from {url}: {exc}") from exc
    except OSError as exc:
        raise CLIHTTPError(f"Cannot connect to {url}: {exc}") from exc

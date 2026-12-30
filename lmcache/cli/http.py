# SPDX-License-Identifier: Apache-2.0
"""Shared HTTP helpers for CLI commands."""

# Standard
from collections.abc import Mapping
from http.client import IncompleteRead
from typing import Any
import argparse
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


def fetch_json(
    url: str, timeout: int = 10, headers: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """GET *url* and return the parsed JSON body.

    Args:
        url: The URL to fetch.
        timeout: Request timeout in seconds.
        headers: Extra request headers, such as from
            :func:`lmcache_auth_headers`.

    Returns:
        The parsed JSON response as a dictionary.

    Raises:
        CLIHTTPError: On network, HTTP (including truncated bodies), JSON
            decoding errors, failures while reading a 503 error body, or a
            top-level JSON value that is not an object. A 401 names how to
            supply an API key.
    """
    req = urllib.request.Request(url, headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            if not isinstance(data, dict):
                raise CLIHTTPError(
                    f"Invalid JSON response from {url}: expected a JSON object, "
                    f"got {type(data).__name__}"
                )
            return data
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            try:
                body = exc.read().decode()
            except IncompleteRead as read_exc:
                raise CLIHTTPError(
                    f"Incomplete HTTP response from {url}: {read_exc}"
                ) from read_exc
            except (OSError, UnicodeDecodeError) as read_exc:
                raise CLIHTTPError(
                    f"Cannot read HTTP 503 response from {url}: {read_exc}"
                ) from read_exc
            try:
                detail = json.loads(body).get("error", body)
            except (json.JSONDecodeError, AttributeError):
                detail = body
            raise CLIHTTPError(f"Server unhealthy: {detail}") from exc
        if exc.code == 401:
            raise CLIHTTPError(f"HTTP 401 from {url}: {UNAUTHORIZED_HINT}") from exc
        raise CLIHTTPError(f"HTTP {exc.code} from {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise CLIHTTPError(f"Cannot connect to {url}: {exc.reason}") from exc
    except IncompleteRead as exc:
        raise CLIHTTPError(f"Incomplete HTTP response from {url}: {exc}") from exc
    except ValueError as exc:
        raise CLIHTTPError(f"Invalid JSON response from {url}: {exc}") from exc
    except OSError as exc:
        raise CLIHTTPError(f"Cannot connect to {url}: {exc}") from exc

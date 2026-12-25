# SPDX-License-Identifier: Apache-2.0
"""Map cache-control domain errors onto HTTP responses, centrally.

The ``cache_control`` services raise transport-agnostic
:class:`CacheControlError` subclasses; this module owns the single place where
those become HTTP status codes. Registering one handler for the base class
(Starlette matches by the exception's MRO) means routes never need a
``try/except`` -- a domain error raised anywhere in the call stack is converted
here into a ``{"detail": ...}`` body with the mapped status.
"""

# Standard
from collections.abc import Mapping
from http import HTTPStatus

# Third Party
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# First Party
from lmcache.v1.multiprocess.cache_control.errors import (
    CacheControlError,
    InvalidRequest,
    NotFound,
    Unavailable,
)

# Domain error type -> HTTP status. The only place the two vocabularies meet.
_STATUS_BY_ERROR: dict[type[CacheControlError], HTTPStatus] = {
    InvalidRequest: HTTPStatus.BAD_REQUEST,
    NotFound: HTTPStatus.NOT_FOUND,
    Unavailable: HTTPStatus.SERVICE_UNAVAILABLE,
}


def error_response(
    status_code: int,
    message: str,
    *,
    legacy_key: str = "error",
    extra: Mapping[str, object] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build a non-2xx JSON response with ``detail`` and a compatibility field.

    Args:
        status_code: HTTP status code for the failure response.
        message: Human-readable error description stored under ``detail`` and
            ``legacy_key``.
        legacy_key: Existing field name retained for backwards compatibility
            (``"error"`` by default, or ``"reason"`` for ``/healthcheck``).
        extra: Optional extra top-level JSON fields (e.g. ``{"status": "unhealthy"}``).
        headers: Optional HTTP response headers.

    Returns:
        A :class:`JSONResponse` carrying ``detail`` alongside ``legacy_key``.
    """
    content: dict[str, object] = {}
    if extra is not None:
        content.update(extra)
    content[legacy_key] = message
    content["detail"] = message
    return JSONResponse(status_code=status_code, content=content, headers=headers)


def register_error_handlers(app: FastAPI) -> None:
    """Register the cache-control domain-error handler on ``app``.

    Must be called on the ``FastAPI`` app (not a router); router auto-discovery
    does not pick up exception handlers.

    Args:
        app: The FastAPI application to attach the handler to.
    """

    async def _handle(request: Request, exc: Exception) -> JSONResponse:
        # Registered for CacheControlError, so the isinstance branch always
        # holds; the signature is widened to ``Exception`` to match Starlette's
        # handler type (and narrowed back here for the typed lookup).
        if isinstance(exc, CacheControlError):
            status = _STATUS_BY_ERROR.get(type(exc), HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    app.add_exception_handler(CacheControlError, _handle)

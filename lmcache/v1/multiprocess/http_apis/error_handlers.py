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
from http import HTTPStatus

# Third Party
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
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


def register_error_handlers(app: FastAPI) -> None:
    """Register request validation and cache-control error handlers on ``app``.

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

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Invalid input can be a large batch or a non-finite number that
        # cannot be serialized back into a JSON response.
        detail = [
            {key: error[key] for key in ("type", "loc", "msg")}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    app.add_exception_handler(CacheControlError, _handle)

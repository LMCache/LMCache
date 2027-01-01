# SPDX-License-Identifier: Apache-2.0
"""Shared wire vocabulary for the ``/reconfigure`` endpoint family.

Human-friendly size parsing, the family's error-response helpers, and engine
lookup, shared by the family's route modules so every tier follows one wire
contract.
"""

# Standard
from decimal import Decimal
from typing import Annotated, Protocol, TypeAlias

# Third Party
from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import Field, StrictBool, StrictInt, ValidationError

SIZE_ERROR = "size must be a positive integer byte count or a string like '100GiB'"
OFFSET_ERROR = (
    "offset must be a non-negative integer byte count or a string like '512GiB'"
)
# Strict on the wire: JSON booleans and floats are schema violations (422),
# never silently coerced into byte counts.
_MAX_SIZE_STRING_LEN = 64
_MAX_BYTES = 2**63 - 1
_SizeString: TypeAlias = Annotated[
    str, Field(min_length=1, max_length=_MAX_SIZE_STRING_LEN)
]
SizeRequest: TypeAlias = Annotated[StrictInt, Field(gt=0, le=_MAX_BYTES)] | _SizeString
OffsetRequest: TypeAlias = (
    Annotated[StrictInt, Field(ge=0, le=_MAX_BYTES)] | _SizeString
)
DevicePath: TypeAlias = Annotated[str, Field(min_length=1, max_length=4096)]
AdapterIndex: TypeAlias = Annotated[StrictInt, Field(ge=0, le=2**31 - 1)]
ReconfigurePayload: TypeAlias = dict[str, StrictInt | StrictBool | str | None]

_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


class _ReconfigureErrorLike(Protocol):
    """Shape shared by the tiers' HTTP-mappable reconfiguration errors."""

    status_code: int
    payload: dict[str, object]


def _is_ascii_digits(text: str) -> bool:
    """Return whether ``text`` is made only of the digits 0-9.

    ``str.isdigit`` also accepts characters such as superscripts, which
    ``Decimal`` then rejects with an error that is not a ``ValueError``.
    """
    return text.isascii() and text.isdigit()


def parse_size_string(size: str) -> int:
    """Parse a human-friendly size string into a byte count.

    Args:
        size: A size such as ``"100GiB"``, ``"512mb"``, or ``"1048576"``.
            Decimal values (``"1.5GiB"``) are accepted; the unit suffix is
            case-insensitive and binary (1024-based).

    Returns:
        The size in bytes.

    Raises:
        ValueError: If the string cannot be parsed.
    """
    text = size.strip()
    if not text or len(text) > _MAX_SIZE_STRING_LEN:
        raise ValueError(SIZE_ERROR)

    unit_start = len(text)
    while unit_start > 0 and text[unit_start - 1].isalpha():
        unit_start -= 1

    value_text = text[:unit_start].strip()
    unit = text[unit_start:].lower()
    if unit not in _SIZE_UNITS:
        raise ValueError(SIZE_ERROR)
    if "." in value_text:
        whole, fraction = value_text.split(".", 1)
        if not whole or not fraction:
            raise ValueError(SIZE_ERROR)
        if not _is_ascii_digits(whole) or not _is_ascii_digits(fraction):
            raise ValueError(SIZE_ERROR)
    elif not _is_ascii_digits(value_text):
        raise ValueError(SIZE_ERROR)

    result = int(Decimal(value_text) * _SIZE_UNITS[unit])
    if result > _MAX_BYTES:
        raise ValueError(SIZE_ERROR)
    return result


def resolve_offset_bytes(offset: OffsetRequest) -> int:
    """Resolve a wire-level device offset into a non-negative byte count.

    Args:
        offset: Non-negative byte count or a size string such as ``"512GiB"``.

    Returns:
        The offset in bytes.

    Raises:
        ValueError: If the value is negative or cannot be parsed.
    """
    if isinstance(offset, bool):
        raise ValueError(OFFSET_ERROR)
    if isinstance(offset, int):
        if offset < 0:
            raise ValueError(OFFSET_ERROR)
        return offset
    try:
        return parse_size_string(offset)
    except ValueError as exc:
        raise ValueError(OFFSET_ERROR) from exc


def resolve_size_bytes(size: SizeRequest) -> int:
    """Resolve a wire-level size value into a positive byte count.

    Args:
        size: A positive integer byte count or a size string accepted by
            :func:`parse_size_string`.

    Returns:
        The size in bytes.

    Raises:
        ValueError: If the value is not a positive size.
    """
    if isinstance(size, bool):
        raise ValueError(SIZE_ERROR)
    resolved = size if isinstance(size, int) else parse_size_string(size)
    if resolved <= 0:
        raise ValueError(SIZE_ERROR)
    return resolved


def validation_error_response(exc: ValidationError) -> JSONResponse:
    """Return the family's 422 response for a request-schema violation.

    Args:
        exc: The validation error raised by a request model.

    Returns:
        A 422 response whose body is ``{"detail": [...]}`` -- the same outer
        response envelope FastAPI's own request validation produces.
    """
    return JSONResponse(
        status_code=422,
        content={
            "detail": exc.errors(
                include_input=False, include_context=False, include_url=False
            )
        },
    )


def reconfigure_error_response(exc: _ReconfigureErrorLike) -> JSONResponse:
    """Return the response for an HTTP-mappable reconfiguration error.

    Args:
        exc: A domain error carrying an HTTP ``status_code`` and a JSON
            ``payload``.

    Returns:
        A response with the error's status code and its payload as the body.
    """
    return JSONResponse(status_code=exc.status_code, content=exc.payload)


def get_engine_from_request(request: Request) -> object | None:
    """Return the app's engine, or ``None`` before engine initialization.

    Args:
        request: The FastAPI request whose app state holds the engine.

    Returns:
        The engine object, or ``None`` while the server is still starting up.
    """
    return getattr(request.app.state, "engine", None)

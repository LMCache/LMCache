# SPDX-License-Identifier: Apache-2.0
"""Runtime L2 adapter reconfiguration endpoints for MP mode."""

# Standard
from typing import Annotated, Protocol, TypeAlias, cast
import asyncio

# Third Party
from fastapi import APIRouter, Path, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

# First Party
from lmcache.v1.distributed.l2_adapters.reconfiguration import L2ReconfigureError
from lmcache.v1.multiprocess.http_apis.dax_reconfigure import (
    DaxAddRequest,
    DaxRemoveRequest,
    DaxResizeRequest,
    parse_dax_reconfigure_request,
)
from lmcache.v1.multiprocess.http_apis.reconfigure_schemas import (
    AdapterIndex,
    ReconfigurePayload,
    get_engine_from_request,
    reconfigure_error_response,
    validation_error_response,
)

router = APIRouter()

_Name: TypeAlias = Annotated[str, Path(min_length=1, max_length=128)]

_REQUEST_PARSERS = {"dax": parse_dax_reconfigure_request}


class _StorageManagerLike(Protocol):
    def get_l2_adapter_reconfigure_status(self) -> dict: ...

    def reconfigure_l2_adapter(
        self,
        adapter_index: int,
        operation: str,
        payload: dict[str, object],
    ) -> dict: ...


class _EngineLike(Protocol):
    storage_manager: _StorageManagerLike


class GenericReconfigureRequest(BaseModel):
    """Request body for generic ``POST /reconfigure/{backend}/l2/{operation}``."""

    model_config = ConfigDict(extra="forbid")

    adapter_index: AdapterIndex = 0
    enabled: StrictBool = False


_L2Request: TypeAlias = (
    DaxAddRequest | DaxRemoveRequest | DaxResizeRequest | GenericReconfigureRequest
)


def _get_storage_manager(request: Request) -> _StorageManagerLike | JSONResponse:
    engine = get_engine_from_request(request)
    if engine is None:
        return JSONResponse(
            status_code=503,
            content={"error": "engine not initialized"},
        )
    return cast(_EngineLike, engine).storage_manager


def _normalize_backend(backend: str) -> str:
    normalized = backend.strip().lower()
    if not normalized:
        raise L2ReconfigureError(400, "backend must be non-empty")
    return normalized


def _normalize_operation(operation: str) -> str:
    normalized = operation.strip().lower()
    if not normalized:
        raise L2ReconfigureError(400, "operation must be non-empty")
    return normalized


def _adapter_backend_name(adapter: dict) -> str | None:
    backend = adapter.get("backend", adapter.get("type"))
    if isinstance(backend, str) and backend:
        return backend
    return None


def _backend_adapter_entries(status: dict, backend: str) -> list[tuple[int, dict]]:
    raw_adapters = status.get("adapters", [])
    if not isinstance(raw_adapters, list):
        return []

    backend_adapters = []
    for raw_index, adapter in enumerate(raw_adapters):
        if not isinstance(adapter, dict) or _adapter_backend_name(adapter) != backend:
            continue
        generic_index = adapter.get("adapter_index", raw_index)
        if not isinstance(generic_index, int):
            generic_index = raw_index
        backend_adapters.append((generic_index, adapter))
    return backend_adapters


def _backend_status_response(status: dict, backend: str) -> dict:
    adapters = []
    for backend_index, (_, adapter) in enumerate(
        _backend_adapter_entries(status, backend)
    ):
        public_adapter = dict(adapter)
        public_adapter["adapter_index"] = backend_index
        adapters.append(public_adapter)
    return {
        "enabled": bool(adapters),
        "backend": backend,
        "num_adapters": len(adapters),
        "adapters": adapters,
    }


def _resolve_backend_adapter_index(
    sm: _StorageManagerLike,
    backend: str,
    adapter_index: int,
) -> int:
    adapters = _backend_adapter_entries(
        sm.get_l2_adapter_reconfigure_status(),
        backend,
    )
    if adapter_index < 0 or adapter_index >= len(adapters):
        raise L2ReconfigureError(404, f"{backend} adapter not found")
    generic_index, _ = adapters[adapter_index]
    return generic_index


def _generic_operation_payload(
    payload: ReconfigurePayload,
) -> tuple[int, dict[str, object]] | JSONResponse:
    try:
        body = GenericReconfigureRequest.model_validate(payload)
    except ValidationError as exc:
        return validation_error_response(exc)

    operation_payload = body.model_dump(
        mode="json", exclude={"adapter_index"}, exclude_unset=True
    )
    return body.adapter_index, operation_payload


def _operation_payload(
    backend: str,
    operation: str,
    payload: ReconfigurePayload,
) -> tuple[int, dict[str, object]] | JSONResponse:
    parser = _REQUEST_PARSERS.get(backend)
    if parser is not None:
        return parser(operation, payload)
    return _generic_operation_payload(payload)


@router.get("/reconfigure/{backend}/l2/status", response_model=None)
async def reconfigure_status(backend: _Name, request: Request) -> dict | JSONResponse:
    """Return runtime reconfiguration status for one backend type."""
    sm = _get_storage_manager(request)
    if isinstance(sm, JSONResponse):
        return sm
    try:
        normalized_backend = _normalize_backend(backend)
        status = await asyncio.to_thread(sm.get_l2_adapter_reconfigure_status)
        return _backend_status_response(status, normalized_backend)
    except L2ReconfigureError as exc:
        return reconfigure_error_response(exc)


@router.post("/reconfigure/{backend}/l2/{operation}", response_model=None)
async def reconfigure_backend(
    backend: _Name,
    operation: _Name,
    payload: _L2Request,
    request: Request,
) -> dict | JSONResponse:
    """Apply a runtime reconfiguration operation to one backend type."""
    try:
        normalized_backend = _normalize_backend(backend)
        normalized_operation = _normalize_operation(operation)
        # Add and resize share fields. Validate the submitted fields against
        # the URL-selected operation without injecting another model's defaults.
        resolved = _operation_payload(
            normalized_backend,
            normalized_operation,
            payload.model_dump(mode="json", exclude_unset=True),
        )
        if isinstance(resolved, JSONResponse):
            return resolved
        adapter_index, operation_payload = resolved
        sm = _get_storage_manager(request)
        if isinstance(sm, JSONResponse):
            return sm

        def reconfigure() -> dict:
            """Keep status-probe locks and the operation off the event loop."""
            generic_adapter_index = _resolve_backend_adapter_index(
                sm,
                normalized_backend,
                adapter_index,
            )
            return sm.reconfigure_l2_adapter(
                generic_adapter_index,
                normalized_operation,
                operation_payload,
            )

        return await asyncio.to_thread(reconfigure)
    except L2ReconfigureError as exc:
        return reconfigure_error_response(exc)

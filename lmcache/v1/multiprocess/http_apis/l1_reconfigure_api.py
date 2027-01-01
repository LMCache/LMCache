# SPDX-License-Identifier: Apache-2.0
"""Runtime Device-DAX L1 reconfiguration endpoints for MP mode."""

# Standard
from dataclasses import asdict
from typing import Protocol, cast
import asyncio

# Third Party
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.error import L1ReconfigureError
from lmcache.v1.multiprocess.http_apis.reconfigure_schemas import (
    OFFSET_ERROR,
    SIZE_ERROR,
    DevicePath,
    OffsetRequest,
    SizeRequest,
    get_engine_from_request,
    reconfigure_error_response,
    resolve_offset_bytes,
    resolve_size_bytes,
)
from lmcache.v1.server_common.memory.allocators.devdax_memory_allocator import (
    DevDaxArenaStatus,
    DevDaxRemoveMode,
)

logger = init_logger(__name__)

router = APIRouter()


class _StorageManagerLike(Protocol):
    def get_l1_devdax_arena_statuses(self) -> list[DevDaxArenaStatus]: ...

    def add_l1_devdax_device(
        self,
        device_path: str,
        size_in_bytes: int,
        offset_in_bytes: int,
    ) -> DevDaxArenaStatus: ...

    def remove_l1_devdax_device(
        self,
        device_path: str,
        mode: DevDaxRemoveMode,
        offset_in_bytes: int,
    ) -> DevDaxArenaStatus: ...


class L1DaxAddRequest(BaseModel):
    """Request body for ``POST /reconfigure/dax/l1/add``; ``offset`` defaults to 0."""

    model_config = ConfigDict(extra="forbid")

    device_path: DevicePath
    size: SizeRequest
    offset: OffsetRequest | None = None


class L1DaxRemoveRequest(BaseModel):
    """Request body for ``POST /reconfigure/dax/l1/remove``.

    ``device_path`` and ``offset`` (default 0) identify the arena as added.
    """

    model_config = ConfigDict(extra="forbid")

    device_path: DevicePath
    mode: DevDaxRemoveMode = DevDaxRemoveMode.DRAIN
    offset: OffsetRequest | None = None


def _get_storage_manager(request: Request) -> _StorageManagerLike | JSONResponse:
    """Resolve the storage manager used by the L1 reconfigure routes.

    Args:
        request: Incoming request whose application state holds the engine.

    Returns:
        The storage manager, or a 503 response before engine initialization.
    """
    engine = get_engine_from_request(request)
    storage_manager = getattr(engine, "storage_manager", None)
    if storage_manager is None:
        return JSONResponse(
            status_code=503, content={"error": "engine not initialized"}
        )
    return cast(_StorageManagerLike, storage_manager)


def _arena_dict(status: DevDaxArenaStatus) -> dict[str, object]:
    """Convert an arena status to a JSON-safe dictionary.

    Args:
        status: Arena status returned by the Device-DAX L1 manager.

    Returns:
        The arena fields with the lifecycle state represented as a string.
    """
    d = asdict(status)
    d["state"] = status.state.value
    return d


@router.get("/reconfigure/dax/l1/status")
async def l1_dax_status(request: Request) -> JSONResponse:
    """Return Device-DAX L1 arena status.

    Args:
        request: Incoming request used to resolve the running engine.

    Returns:
        A response containing the arena statuses or a mapped error.
    """
    storage_manager = _get_storage_manager(request)
    if isinstance(storage_manager, JSONResponse):
        return storage_manager
    try:
        statuses = await asyncio.to_thread(storage_manager.get_l1_devdax_arena_statuses)
    except L1ReconfigureError as exc:
        return reconfigure_error_response(exc)
    return JSONResponse(
        status_code=200,
        content={"arenas": [_arena_dict(status) for status in statuses]},
    )


@router.post("/reconfigure/dax/l1/add")
async def l1_dax_add(
    body: L1DaxAddRequest,
    request: Request,
) -> JSONResponse:
    """Add a Device-DAX range to the L1 arena pool.

    Args:
        body: Device path, mapped size, and optional device offset.
        request: Incoming request used to resolve the running engine.

    Returns:
        A response containing the added arena status or a mapped error.
    """
    storage_manager = _get_storage_manager(request)
    if isinstance(storage_manager, JSONResponse):
        return storage_manager
    try:
        size_bytes = resolve_size_bytes(body.size)
    except ValueError:
        return JSONResponse(status_code=400, content={"error": SIZE_ERROR})
    try:
        offset_bytes = 0 if body.offset is None else resolve_offset_bytes(body.offset)
    except ValueError:
        return JSONResponse(status_code=400, content={"error": OFFSET_ERROR})
    try:
        status = await asyncio.to_thread(
            storage_manager.add_l1_devdax_device,
            body.device_path,
            size_bytes,
            offset_bytes,
        )
    except L1ReconfigureError as exc:
        logger.warning("l1 dax add failed for %s: %s", body.device_path, exc)
        return reconfigure_error_response(exc)
    return JSONResponse(status_code=200, content={"added": _arena_dict(status)})


@router.post("/reconfigure/dax/l1/remove")
async def l1_dax_remove(
    body: L1DaxRemoveRequest,
    request: Request,
) -> JSONResponse:
    """Remove a Device-DAX arena using the currently supported drain mode.

    The request must use the device path and offset the arena was added with.

    Args:
        body: Device path, removal mode, and optional device offset.
        request: Incoming request used to resolve the running engine.

    Returns:
        A response containing the removed arena status or a mapped error.
    """
    storage_manager = _get_storage_manager(request)
    if isinstance(storage_manager, JSONResponse):
        return storage_manager
    try:
        offset_bytes = 0 if body.offset is None else resolve_offset_bytes(body.offset)
    except ValueError:
        return JSONResponse(status_code=400, content={"error": OFFSET_ERROR})
    try:
        status = await asyncio.to_thread(
            storage_manager.remove_l1_devdax_device,
            body.device_path,
            body.mode,
            offset_bytes,
        )
    except L1ReconfigureError as exc:
        logger.warning("l1 dax remove failed for %s: %s", body.device_path, exc)
        return reconfigure_error_response(exc)
    return JSONResponse(
        status_code=200,
        content={
            "removed": {
                "device_path": status.device_path,
                "arenas": [_arena_dict(status)],
            }
        },
    )

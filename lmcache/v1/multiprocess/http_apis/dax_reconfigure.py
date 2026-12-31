# SPDX-License-Identifier: Apache-2.0
"""DAX L2 runtime reconfiguration request parsing."""

# Standard
from typing import Literal

# Third Party
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

# First Party
from lmcache.v1.distributed.l2_adapters.reconfiguration import L2ReconfigureError
from lmcache.v1.multiprocess.http_apis.reconfigure_schemas import (
    OFFSET_ERROR,
    SIZE_ERROR,
    AdapterIndex,
    DevicePath,
    OffsetRequest,
    ReconfigurePayload,
    SizeRequest,
    resolve_offset_bytes,
    resolve_size_bytes,
    validation_error_response,
)


class DaxAddRequest(BaseModel):
    """Request body for ``POST /reconfigure/dax/l2/add``."""

    model_config = ConfigDict(extra="forbid")

    adapter_index: AdapterIndex = 0
    device_path: DevicePath
    size: SizeRequest
    offset: OffsetRequest | None = None


class DaxRemoveRequest(BaseModel):
    """Request body for ``POST /reconfigure/dax/l2/remove``."""

    model_config = ConfigDict(extra="forbid")

    adapter_index: AdapterIndex = 0
    device_path: DevicePath
    mode: Literal["migrate", "evict", "drain"] = "migrate"
    force: StrictBool = False
    offset: OffsetRequest | None = None


class DaxResizeRequest(BaseModel):
    """Request body for ``POST /reconfigure/dax/l2/resize``."""

    model_config = ConfigDict(extra="forbid")

    adapter_index: AdapterIndex = 0
    device_path: DevicePath
    size: SizeRequest
    mode: Literal["migrate", "evict"] = "migrate"
    force: StrictBool = False
    offset: OffsetRequest | None = None


def _dax_offset_bytes(offset: OffsetRequest | None) -> int | JSONResponse:
    try:
        return 0 if offset is None else resolve_offset_bytes(offset)
    except ValueError:
        return JSONResponse(status_code=400, content={"error": OFFSET_ERROR})


def parse_dax_reconfigure_request(
    operation: str,
    payload: ReconfigurePayload,
) -> tuple[int, dict[str, object]] | JSONResponse:
    """Validate a DAX operation and return its adapter index and payload."""
    try:
        if operation == "add":
            add_body = DaxAddRequest.model_validate(payload)
            try:
                size_bytes = resolve_size_bytes(add_body.size)
            except ValueError:
                return JSONResponse(status_code=400, content={"error": SIZE_ERROR})
            offset_bytes = _dax_offset_bytes(add_body.offset)
            if isinstance(offset_bytes, JSONResponse):
                return offset_bytes
            return (
                add_body.adapter_index,
                {
                    "device_path": add_body.device_path,
                    "size_bytes": size_bytes,
                    "offset_bytes": offset_bytes,
                },
            )

        if operation == "remove":
            remove_body = DaxRemoveRequest.model_validate(payload)
            offset_bytes = _dax_offset_bytes(remove_body.offset)
            if isinstance(offset_bytes, JSONResponse):
                return offset_bytes
            return (
                remove_body.adapter_index,
                {
                    "device_path": remove_body.device_path,
                    "mode": remove_body.mode,
                    "force": remove_body.force,
                    "offset_bytes": offset_bytes,
                },
            )

        if operation == "resize":
            resize_body = DaxResizeRequest.model_validate(payload)
            try:
                size_bytes = resolve_size_bytes(resize_body.size)
            except ValueError:
                return JSONResponse(status_code=400, content={"error": SIZE_ERROR})
            offset_bytes = _dax_offset_bytes(resize_body.offset)
            if isinstance(offset_bytes, JSONResponse):
                return offset_bytes
            return (
                resize_body.adapter_index,
                {
                    "device_path": resize_body.device_path,
                    "size_bytes": size_bytes,
                    "mode": resize_body.mode,
                    "force": resize_body.force,
                    "offset_bytes": offset_bytes,
                },
            )
    except ValidationError as exc:
        return validation_error_response(exc)

    raise L2ReconfigureError(
        400,
        f"unsupported dax reconfigure operation: {operation}",
    )

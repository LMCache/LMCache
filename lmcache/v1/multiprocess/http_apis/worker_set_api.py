# SPDX-License-Identifier: Apache-2.0
"""List and unregister worker sets on this MP server."""

# Standard
from http import HTTPStatus
from typing import Annotated

# Third Party
from fastapi import APIRouter, Path, Request, Response

# First Party
from lmcache.v1.multiprocess.http_apis.dependencies import get_context

router = APIRouter()


@router.get("/worker-sets")
def _list_worker_sets(request: Request) -> dict[str, list[str]]:
    return {"worker_set_ids": get_context(request).engine.worker_sets.list_ids()}


@router.delete("/worker-sets/{worker_set_id:path}", status_code=HTTPStatus.NO_CONTENT)
def _unregister_worker_set(
    request: Request, worker_set_id: Annotated[str, Path(min_length=1, max_length=1024)]
) -> Response:
    get_context(request).engine.worker_sets.unregister(worker_set_id)
    return Response(status_code=HTTPStatus.NO_CONTENT)

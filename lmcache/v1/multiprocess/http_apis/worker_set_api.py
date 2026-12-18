# SPDX-License-Identifier: Apache-2.0
"""Node-local discovery and cleanup of primary KV worker sets."""

# Standard
from http import HTTPStatus
from typing import TYPE_CHECKING, Annotated

# Third Party
from fastapi import APIRouter, Path, Request, Response

# First Party
from lmcache.v1.multiprocess.http_apis.dependencies import get_context

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.server import MPCacheServer

router = APIRouter()


@router.get("/worker-sets")
def _list_worker_sets(request: Request) -> dict[str, list[str]]:
    """List registered worker sets without refreshing heartbeats.

    Args:
        request: HTTP request for the local MP server.

    Returns:
        A worker_set_ids array of sorted, distinct IDs across transfer modes.

    Raises:
        HTTPException: 503 if the server is not initialized.
    """
    engine: MPCacheServer = get_context(request).engine
    ids = {
        set_id
        for owner in engine.worker_set_owners
        for set_id in owner.list_worker_sets()
    }
    return {"worker_set_ids": sorted(ids)}


@router.delete("/worker-sets/{worker_set_id:path}", status_code=HTTPStatus.NO_CONTENT)
def _unregister_worker_set(
    request: Request, worker_set_id: Annotated[str, Path(min_length=1)]
) -> Response:
    """Unregister a set across active transfer modes after all its workers exit.

    Args:
        request: HTTP request for the local MP server.
        worker_set_id: Non-empty ID shared by the stopped workers.

    Returns:
        204 even if the set has already been removed.

    Raises:
        HTTPException: 503 if the server is not initialized.
    """
    engine: MPCacheServer = get_context(request).engine
    for owner in engine.worker_set_owners:
        owner.unregister_kv_cache(worker_set_id=worker_set_id)
    return Response(status_code=HTTPStatus.NO_CONTENT)

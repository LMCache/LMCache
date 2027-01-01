# SPDX-License-Identifier: Apache-2.0
# Standard
import json
import os

# Third Party
from fastapi import APIRouter
from starlette.responses import PlainTextResponse

router = APIRouter()

# A variable is a secret when the last ``_``-separated part of its name is one
# of these: LMCACHE_API_KEY and HF_TOKEN are, LMCACHE_API_KEY_FILE (a path) and
# BT_ROW_KEY_TEMPLATE are not.
_SECRET_NAME_SUFFIXES = frozenset({"KEY", "TOKEN", "SECRET", "PASSWORD"})
_REDACTED_VALUE = "<redacted>"


def _is_secret(name: str) -> bool:
    """Return whether the environment variable ``name`` holds a credential."""
    return name.rsplit("_", 1)[-1] in _SECRET_NAME_SUFFIXES


@router.get("/env")
async def get_env():
    """
    Get all environment variables
    """
    env_dict = {
        name: _REDACTED_VALUE if _is_secret(name) else value
        for name, value in os.environ.items()
    }
    return PlainTextResponse(
        content=json.dumps(env_dict, indent=2, sort_keys=True),
        media_type="text/plain",
    )

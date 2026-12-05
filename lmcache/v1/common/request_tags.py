# SPDX-License-Identifier: Apache-2.0
"""Cache identity tags shared by connectors and storage."""

# Standard
from collections.abc import Mapping

CHUNK_SIZE_TAG = "chunk_size"
"""Identity tag containing an object's effective full chunk size."""


def validate_identity_tags(tags: Mapping[str, str]) -> None:
    """Validate identity tag names and values.

    Args:
        tags: Identity tags with their request-config prefix already removed.

    Raises:
        ValueError: A name is empty or a name or value is not a string.
    """
    for name, value in tags.items():
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")


def extract_request_tags(
    request_configs: Mapping[str, object] | None,
) -> dict[str, str]:
    """Extract the identity tags a request contributes to a cache key.

    Args:
        request_configs: Per-request metadata, including any ``lmcache.tag.*`` keys.

    Returns:
        A fresh dictionary with the prefix removed, in input order.

    Raises:
        ValueError: A tag name is empty or reserved, or a value is not a string.
    """
    tags: dict[str, str] = {}
    for name, value in (request_configs or {}).items():
        if not name.startswith("lmcache.tag."):
            continue
        if not isinstance(value, str):
            raise ValueError("tags require non-empty string names and string values")
        tag_name = name.removeprefix("lmcache.tag.")
        if tag_name == CHUNK_SIZE_TAG:
            raise ValueError(
                f"lmcache.tag.{CHUNK_SIZE_TAG} is reserved for internal use"
            )
        tags[tag_name] = value
    validate_identity_tags(tags)
    return tags

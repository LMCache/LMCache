# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for LMCache in-process and external plugins."""

# First Party
from lmcache.v1.common.json_utils import make_json_safe, safe_asdict

__all__ = ["make_json_safe", "safe_asdict"]

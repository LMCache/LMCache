# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for LMCache in-process and external plugins."""

# First Party
from lmcache.v1.common.frozen_dict import FrozenDict, freeze_dict

__all__ = ["FrozenDict", "freeze_dict"]

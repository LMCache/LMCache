# SPDX-License-Identifier: Apache-2.0
"""Defaults shared by the warm-prefetch coordinator and MP server."""

# The coordinator tracks time since submission. The node tracks time since
# the last poll so a client can keep a slow load alive.
DEFAULT_PREFETCH_ABANDON_AFTER_SECONDS = 600.0

# SPDX-License-Identifier: Apache-2.0
"""Lazy DRAM allocation sizes shared by pool configuration and placement."""

PIN_CHUNK_BYTES = 64 << 20  # Pin 64 MiB at a time during background expansion.
COMMIT_BYTES = 1 << 30  # Publish up to 1 GiB per batch to the address manager.
LOG_INTERVAL_BYTES = 10 << 30  # Report progress every 10 GiB.

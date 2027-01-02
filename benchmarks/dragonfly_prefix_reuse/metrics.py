# SPDX-License-Identifier: Apache-2.0
def empty_record():
    return {
        "n_chunks": 0,
        "previously_seen": 0,
        "found_leading": 0,
        "found_total": 0,
        "hit": 0,
    }


def record_request(n_chunks, previously_seen, found_leading, found_total, hit):
    if not 0 <= hit <= found_leading <= found_total <= previously_seen <= n_chunks:
        raise ValueError(
            "expected 0 <= hit <= found_leading <= found_total "
            f"<= previously_seen <= n_chunks, got hit={hit}, "
            f"found_leading={found_leading}, found_total={found_total}, "
            f"previously_seen={previously_seen}, n_chunks={n_chunks}"
        )
    return {
        "n_chunks": n_chunks,
        "previously_seen": previously_seen,
        "found_leading": found_leading,
        "found_total": found_total,
        "hit": hit,
    }


def compute_run_metrics(records):
    total_requests = len(records)
    previously_seen = sum(r["previously_seen"] for r in records)
    reusable = sum(r["found_leading"] for r in records)
    unusable = sum(r["found_total"] - r["found_leading"] for r in records)
    resident_requested = sum(r["found_total"] for r in records)
    misses = sum(r["n_chunks"] - r["found_leading"] for r in records)
    seen_misses = previously_seen - reusable
    loaded_seen_misses = previously_seen - sum(r["hit"] for r in records)
    found_not_loaded = loaded_seen_misses - seen_misses
    reuse_rate = None
    if previously_seen > 0:
        reuse_rate = reusable / previously_seen
    stranded_ratio = None
    if resident_requested > 0:
        stranded_ratio = unusable / resident_requested
    return {
        "total_requests": total_requests,
        "previously_seen_chunks": previously_seen,
        "reusable_prefix_chunks": reusable,
        "stored_but_unusable_chunks": unusable,
        "resident_requested_chunks": resident_requested,
        "cache_misses": misses,
        "seen_misses": seen_misses,
        "loaded_seen_misses": loaded_seen_misses,
        "found_not_loaded_prefix_chunks": found_not_loaded,
        "reuse_rate": reuse_rate,
        "stranded_ratio": stranded_ratio,
    }


def finalize_row(base, records, extra):
    row = dict(base)
    row.update(compute_run_metrics(records))
    row.update(extra)
    return row


CSV_FIELDS = [
    "backend",
    "workload",
    "seed",
    "pressure",
    "effective_capacity_bytes",
    "request_rate",
    "achieved_rate",
    "total_requests",
    "previously_seen_chunks",
    "reusable_prefix_chunks",
    "stored_but_unusable_chunks",
    "resident_requested_chunks",
    "cache_misses",
    "seen_misses",
    "loaded_seen_misses",
    "found_not_loaded_prefix_chunks",
    "reuse_rate",
    "stranded_ratio",
    "evicted_chunks",
    "peak_memory_bytes",
]

# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import namedtuple
import random

ChunkRef = namedtuple("ChunkRef", ["key", "first_time"])

FULL_PREFIX_DOCS = 100
FULL_PREFIX_DOC_CHUNKS = 60
FULL_PREFIX_REQUESTS = 1200

MIDDLE_GAP_CHAINS = 100
MIDDLE_GAP_CHAIN_CHUNKS = 60
MIDDLE_GAP_REQUESTS = 1200

SHARED_PREFIX_CHUNKS = 16
SHARED_PREFIX_CONVERSATIONS = 125
SHARED_PREFIX_SUFFIX_CHUNKS = 48
SHARED_PREFIX_REQUESTS = 1200
SHARED_PREFIX_GROWTH = 4


def zipf_choice(rng, items, exponent=1.1):
    weights = [1.0 / (i + 1) ** exponent for i in range(len(items))]
    return rng.choices(items, weights=weights)[0]


class TraceBuilder:
    def __init__(self):
        self.seen_once = set()
        self.trace = []

    def emit(self, keys):
        request = []
        for key in keys:
            first = key not in self.seen_once
            if first:
                self.seen_once.add(key)
            request.append(ChunkRef(key, first))
        self.trace.append(request)


def gen_full_prefix(rng):
    docs = [
        [("doc%d" % d, i) for i in range(FULL_PREFIX_DOC_CHUNKS)]
        for d in range(FULL_PREFIX_DOCS)
    ]
    builder = TraceBuilder()
    for _ in range(FULL_PREFIX_REQUESTS):
        builder.emit(list(zipf_choice(rng, docs)))
    return builder.trace


def gen_middle_gap(rng):
    chains = [
        [("chain%d" % c, i) for i in range(MIDDLE_GAP_CHAIN_CHUNKS)]
        for c in range(MIDDLE_GAP_CHAINS)
    ]
    lengths = [60, 45, 30, 15]
    length_weights = [0.45, 0.2, 0.2, 0.15]
    builder = TraceBuilder()
    scan_counter = 0
    while len(builder.trace) < MIDDLE_GAP_REQUESTS:
        if rng.random() < 0.7:
            chain = zipf_choice(rng, chains)
            length = rng.choices(lengths, weights=length_weights)[0]
            builder.emit(list(chain[:length]))
        else:
            burst = rng.randint(5, 15)
            for _ in range(burst):
                if len(builder.trace) >= MIDDLE_GAP_REQUESTS:
                    break
                builder.emit([("scan", scan_counter)])
                scan_counter += 1
    return builder.trace


def gen_shared_prefix(rng):
    shared = [("sys", i) for i in range(SHARED_PREFIX_CHUNKS)]
    conversations = [
        [("conv%d" % c, i) for i in range(SHARED_PREFIX_SUFFIX_CHUNKS)]
        for c in range(SHARED_PREFIX_CONVERSATIONS)
    ]
    progress = [0] * len(conversations)
    builder = TraceBuilder()
    for _ in range(SHARED_PREFIX_REQUESTS):
        idx = rng.randrange(len(conversations))
        progress[idx] = min(
            progress[idx] + SHARED_PREFIX_GROWTH, SHARED_PREFIX_SUFFIX_CHUNKS
        )
        builder.emit(list(shared) + list(conversations[idx][: progress[idx]]))
    return builder.trace


GENERATORS = {
    "full_prefix": gen_full_prefix,
    "middle_gap": gen_middle_gap,
    "shared_prefix": gen_shared_prefix,
}

WORKING_SET_CHUNKS = {
    "full_prefix": FULL_PREFIX_DOCS * FULL_PREFIX_DOC_CHUNKS,
    "middle_gap": MIDDLE_GAP_CHAINS * MIDDLE_GAP_CHAIN_CHUNKS,
    "shared_prefix": SHARED_PREFIX_CHUNKS
    + SHARED_PREFIX_CONVERSATIONS * SHARED_PREFIX_SUFFIX_CHUNKS,
}


def generate(workload_name, seed):
    return GENERATORS[workload_name](random.Random(seed))


def working_set_chunks(workload_name):
    return WORKING_SET_CHUNKS[workload_name]


def trace_stats(trace):
    distinct = set()
    total_refs = 0
    first_refs = 0
    for request in trace:
        for ref in request:
            distinct.add(ref.key)
            total_refs += 1
            if ref.first_time:
                first_refs += 1
    return {
        "requests": len(trace),
        "total_refs": total_refs,
        "first_time_refs": first_refs,
        "repeat_refs": total_refs - first_refs,
        "distinct_chunks": len(distinct),
    }

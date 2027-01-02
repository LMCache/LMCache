# SPDX-License-Identifier: Apache-2.0
"""Replay the example from https://github.com/LMCache/LMCache/issues/7927."""

# Standard
from contextlib import closing
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time

# Third Party
import redis
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.internal_api import L2AdapterListener
from lmcache.v1.distributed.key_codec import encode_storage_key
from lmcache.v1.distributed.l2_adapters.config import (
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.storage_manager import StorageManager

arm, seed = sys.argv[1:]
assert arm in ("cache", "managed")
rng = random.Random(int(seed))
events = []
t = 0.0
c = 0
while t < 36000:
    t += rng.expovariate(12 / 3600)
    c += 1
    if rng.random() < 0.5:
        events.append((t, c, rng.randint(16, 64)))
        continue
    n, at = rng.randint(8, 40), t
    for _ in range(rng.randint(1, 5)):
        for _ in range(max(1, int(rng.gauss(30, 7.5)))):
            n += rng.randint(1, 5)
            events.append((at, c, n))
            at += rng.uniform(0.4, 1.6) * 45
        at += 3600 * rng.lognormvariate(0, 1)


class Stores(L2AdapterListener):
    count = 0

    def on_l2_keys_stored(self, keys, sizes):
        self.count += len(keys)

    def on_l2_keys_accessed(self, keys):
        pass

    def on_l2_keys_deleted(self, keys):
        pass


def wait(check):
    end = time.monotonic() + 20
    while not (result := check()):
        if time.monotonic() > end:
            raise TimeoutError(check)
        time.sleep(0.001)
    return result


host = "127.0.0.1"
with socket.socket() as sock:
    sock.bind((host, 0))
    port = sock.getsockname()[1]
cfg = dict(type="resp", host=host, port=port, num_workers=2)
if arm == "managed":
    cfg.update(max_capacity_gb=240 / 1024, eviction={"eviction_policy": "LRU"})
adapters = parse_args_to_l2_adapters_config(
    argparse.Namespace(l2_adapter=[json.dumps(cfg)])
)
mem = L1MemoryManagerConfig(size_in_bytes=128 << 20, use_lazy=False)
config = StorageManagerConfig(L1ManagerConfig(mem), EvictionConfig("LRU"), adapters)
layout = MemoryLayoutDesc(shapes=[torch.Size([16384])], dtypes=[torch.float32])
keys = {}
seen = {}
old = missed = loaded = skipped = 0
with tempfile.TemporaryDirectory() as d:
    server = subprocess.Popen(
        [
            os.environ["DRAGONFLY"],
            f"--bind={host}",
            f"--admin_bind={host}",
            f"--port={port}",
            f"--cache_mode={str(arm == 'cache').lower()}",
            "--maxmemory=320mb",
            "--proactor_threads=1",
            "--version_check=false",
            "--keys_output_limit=1000000",
            "--dbfilename=",
            f"--dir={d}",
        ]
    )
    try:
        time.sleep(2)
        assert server.poll() is None
        db = redis.Redis(host=host, port=port, decode_responses=True)
        assert db.dbsize() == 0
        with closing(StorageManager(config)) as sm:
            adapter = sm.l2_adapters()[0][1]
            stores = Stores()
            adapter.register_listener(stores)
            for at, c, n in sorted(events):
                if at >= 36000:
                    break
                ids = [(0, i) for i in range(8)] + [(c, i) for i in range(n)]
                for k in ids:
                    if k not in keys:
                        keys[k] = ObjectKey(
                            ObjectKey.IntHash2Bytes(len(keys) + 1), "m", 0
                        )
                row = [keys[k] for k in ids]
                group = GroupedObjectKeys(row, 0, layout)
                h = sm.submit_prefetch_task(PrefetchTaskSpec([group]))
                r = wait(lambda h=h: sm.query_prefetch_status(h))
                hit = r.hit_cells[0].count_leading_ones()
                known = (8 if seen else 0) + seen.get(c, 0)
                assert hit == r.l1_hit_count + r.l2_hit_count <= known
                found = r.found_cells[0]
                prefix = found.count_leading_ones()
                assert hit <= prefix <= known
                if at >= 9000:
                    old += known
                    missed += known - hit
                    loaded += r.l2_hit_count
                    skipped += found.popcount() - prefix
                sm.finish_read(row[:hit])
                reserved, owners = sm.reserve_write(row[hit:], layout)
                assert len(reserved) == len(row) - hit
                target = stores.count + len(reserved)
                sm.finish_write(list(reserved), owners)
                wait(lambda target=target: stores.count == target)
                sm.touch_cached_keys(row)
                seen[c] = n
                wait(lambda: sm.get_l1_usage()[0] < 0.8 * (128 << 20))
                wait(lambda: adapter.get_usage().usage_fraction < 0.8)
                time.sleep(0.002)
            time.sleep(1)
            live = set(db.keys("*"))
            assert live and live <= {encode_storage_key(k) for k in keys.values()}
            gaps = 0
            for c, n in seen.items():
                gap = False
                for i in range(n):
                    if encode_storage_key(keys[c, i]) not in live:
                        gap = True
                    elif gap:
                        gaps += 1
            print(arm, seed, old, missed, loaded, skipped, len(live), gaps, flush=True)
    finally:
        server.terminate()
        server.wait()

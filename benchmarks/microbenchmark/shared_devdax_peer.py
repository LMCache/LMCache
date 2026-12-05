# SPDX-License-Identifier: Apache-2.0
"""Measure lookup through completed GPU retrieval on two dedicated MP servers.

Run `write` next to the writer MP, then `read` next to the reader MP, using
the same run ID, chunk sizes and CUDA stack. MP servers must stay up between
commands. Use a fresh run ID for each deployment. The default leaves the
reader's cache intact. On a dedicated reader, --clear-reader HTTP_URL clears its MP
cache before each first read to distinguish peer admission from local repeats.
Sample output is JSONL; three warm-up pairs per payload are excluded.
"""

# Standard
from contextlib import closing
import argparse
import json
import os
import time
import urllib.request

# Third Party
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
from lmcache.v1.platform.devices.cuda.ipc_wrapper import CudaIPCWrapper
from lmcache.v1.transport.request_client import RequestClient

TIMEOUT = 60
BLOCK_SIZE = 16
MODEL = "shared-devdax-peer-bench"


def lookup(client: RequestClient, key: IPCCacheServerKey) -> int | None:
    """Wait for the full lookup, including any peer prefetch."""
    client.lookup(key.no_worker_id_version(), 1).result(timeout=TIMEOUT)
    return client.wait_prefetch_status(key.request_id, TIMEOUT).result(
        timeout=TIMEOUT + 5
    )


def clear_reader(client: RequestClient, http_url: str) -> None:
    """Clear a dedicated reader and wait for any previously locked copies to go."""
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        client.clear(False).result(timeout=TIMEOUT)
        with urllib.request.urlopen(http_url.rstrip("/") + "/status", timeout=5) as r:
            managers = json.load(r)["storage_manager"]["l1_managers"].values()
        if all(
            m["total_object_count"] == m["staging_object_count"] == 0 for m in managers
        ):
            return
        time.sleep(0.02)
    raise RuntimeError("Dedicated reader still holds objects after clear")


def run(args: argparse.Namespace, client: RequestClient) -> None:
    """Seed or measure the same deterministic TP1 prefix on this GPU."""
    chunk = client.get_chunk_size().result(timeout=TIMEOUT)
    if chunk % BLOCK_SIZE:
        raise ValueError("Server chunk size must be divisible by 16")
    max_tokens = max(args.chunks) * chunk
    tokens = list(range(max_tokens))
    shape = (32, 2, max_tokens // BLOCK_SIZE, BLOCK_SIZE, 8, 128)
    rng = torch.Generator(device="cuda").manual_seed(6806)
    expected = torch.rand(shape, device="cuda", dtype=torch.float16, generator=rng)
    cache = expected if args.role == "write" else torch.empty_like(expected)
    worker = os.getpid()
    event = torch.cuda.Event(interprocess=True)
    client.register_kv_cache(
        worker,
        [CudaIPCWrapper(layer) for layer in cache],
        MODEL,
        1,
        EngineType.VLLM,
        {},
        [],
        None,
        chunk,
    ).result(timeout=TIMEOUT)

    def key_for(count: int, label: str) -> IPCCacheServerKey:
        return IPCCacheServerKey.from_token_ids(
            MODEL,
            1,
            0,
            tokens[:count],
            end=count,
            cache_salt=args.run_id,
            request_id=f"{args.run_id}-{worker}-{label}",
        )

    try:
        if args.role == "write":
            key = key_for(max_tokens, "seed")
            try:
                if lookup(client, key) != 0:
                    raise RuntimeError("Run ID already has cached data; use a fresh ID")
                event.record()
                blocks = [list(range(max_tokens // BLOCK_SIZE))]
                stored = client.store(key, worker, blocks, event.ipc_handle())
                if not stored.to_device_future().result(timeout=TIMEOUT):
                    raise RuntimeError("STORE failed")
            finally:
                client.free_lookup_locks(key.no_worker_id_version(), 1).result(
                    timeout=TIMEOUT
                )
                client.end_session(key.request_id).result(timeout=TIMEOUT)
            # GPU completion can precede publication.
            deadline = time.monotonic() + TIMEOUT
            while time.monotonic() < deadline:
                probe = key_for(max_tokens, "ready")
                try:
                    if lookup(client, probe) == max_tokens:
                        return
                finally:
                    client.free_lookup_locks(probe.no_worker_id_version(), 1).result(
                        timeout=TIMEOUT
                    )
                    client.end_session(probe.request_id).result(timeout=TIMEOUT)
                time.sleep(0.05)
            raise RuntimeError("Writer did not publish the full prefix")

        for chunks in args.chunks:
            count = chunk * chunks
            pages = count // BLOCK_SIZE
            destination = cache[:, :, :pages]
            blocks = [list(range(pages))]
            for sample in range(-3, args.samples):
                if args.clear_reader:
                    clear_reader(client, args.clear_reader)
                for phase in ("first", "repeat"):
                    key = key_for(count, f"{chunks}-{sample}-{phase}")
                    destination.zero_()
                    event.record()
                    event.synchronize()
                    try:
                        start = time.perf_counter_ns()
                        hits = lookup(client, key)
                        found = time.perf_counter_ns()
                        if hits != count:
                            client.free_lookup_locks(
                                key.no_worker_id_version(), 1
                            ).result(timeout=TIMEOUT)
                            raise RuntimeError(f"Cache hit: {hits} of {count} tokens")
                        future = client.retrieve(
                            key, worker, blocks, event.ipc_handle(), 0
                        )
                        if not future.to_device_future().result(timeout=TIMEOUT):
                            raise RuntimeError("RETRIEVE failed")
                        end = time.perf_counter_ns()
                        if not torch.equal(
                            destination.view(torch.uint8),
                            expected[:, :, :pages].view(torch.uint8),
                        ):
                            raise RuntimeError(
                                f"KV mismatch: {chunks} chunks, sample {sample}"
                            )
                        if sample >= 0:
                            print(
                                json.dumps(
                                    dict(
                                        chunks=chunks,
                                        payload_bytes=destination.numel()
                                        * destination.element_size(),
                                        phase=phase,
                                        sample=sample,
                                        hit_tokens=hits,
                                        lookup_ms=(found - start) / 1e6,
                                        retrieve_ms=(end - found) / 1e6,
                                        total_ms=(end - start) / 1e6,
                                        clear_reader=bool(args.clear_reader),
                                    )
                                ),
                                flush=True,
                            )
                    finally:
                        client.end_session(key.request_id).result(timeout=TIMEOUT)
    finally:
        client.unregister_kv_cache(worker).result(timeout=TIMEOUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("write", "read"))
    parser.add_argument("--rpc-url", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--chunks", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--clear-reader",
        metavar="HTTP_URL",
        help="Clear this dedicated reader's entire MP cache and verify it is empty",
    )
    args = parser.parse_args()
    if min(args.chunks) < 1 or args.samples < 1:
        parser.error("Chunk counts and sample count must be positive")
    if args.clear_reader and args.role != "read":
        parser.error("--clear-reader applies only to a reader")
    with closing(RequestClientFactory.create(args.rpc_url)) as client:
        run(args, client)
    if args.role == "write":
        print("Peer benchmark seed ready", flush=True)

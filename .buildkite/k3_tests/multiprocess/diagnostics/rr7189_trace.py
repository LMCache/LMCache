# SPDX-License-Identifier: Apache-2.0
"""Opt-in tracing for the CPU vLLM wheel used by the #7189 reproduction."""
from hashlib import sha256
from pathlib import Path
import inspect
import json
import os

import torch

OUT = Path(os.environ["RR_7189_DIR"])
ACTIVE = []
PREFIX = "rr7189-"


def emit(kind, **data):
    row = {"kind": kind, "pid": os.getpid(), **data}
    with (OUT / f"trace-{os.getpid()}.jsonl").open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    if kind != "attention" or data["layer"].endswith("layers.0.self_attn.attn"):
        print("7189 trace " + json.dumps(row), flush=True)


def ints(tensor):
    return tensor.tolist() if tensor is not None else None


def digest(tensor):
    return sha256(tensor.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def schedule_trace(scheduler_class):
    original = scheduler_class.schedule

    def schedule(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        for req_id, req in self.requests.items():
            if PREFIX not in req_id:
                continue
            allocation = self.kv_cache_manager.get_block_ids(req_id)
            emit(
                "scheduler",
                req=req_id,
                scheduled=result.num_scheduled_tokens.get(req_id, 0),
                computed_after_schedule=req.num_computed_tokens,
                prompt_tokens=req.num_prompt_tokens,
                output_tokens=list(req.output_token_ids),
                status=req.status.name,
                block_ids=allocation,
            )
        return result

    scheduler_class.schedule = schedule


def worker_trace(runner_class):
    original_prepare = runner_class._prepare_inputs
    original_forward = runner_class._model_forward
    original_sample = runner_class.sample_tokens
    forward_signature = inspect.signature(original_forward)
    from vllm.forward_context import get_forward_context

    def prepare(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
        result = original_prepare(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)
        ACTIVE.clear()
        offset = 0
        for i, req_id in enumerate(self.input_batch.req_ids):
            n = int(num_scheduled_tokens[i])
            if PREFIX in req_id:
                req = self.requests[req_id]
                computed = int(self.input_batch.num_computed_tokens_cpu[i])
                if computed <= req.num_prompt_tokens + 1:
                    ACTIVE.append({
                        "req": req_id, "index": i, "offset": offset,
                        "num_scheduled": n, "computed": computed,
                        "prompt_tokens": req.num_prompt_tokens,
                    })
            offset += n
        return result

    def forward(self, *args, **kwargs):
        if ACTIVE:
            bound = forward_signature.bind_partial(self, *args, **kwargs).arguments
            positions = bound.get("positions")
            input_ids = bound.get("input_ids")
            context = get_forward_context()
            groups = context.attn_metadata
            metadata = next(iter(groups.values())) if isinstance(groups, dict) else None
            for request in ACTIVE:
                start = request["offset"]
                end = start + request["num_scheduled"]
                emit(
                    "model-input", **request,
                    positions=ints(positions[start:end]) if positions is not None else None,
                    input_ids=ints(input_ids[start:end]) if input_ids is not None else None,
                    seq_len=int(metadata.seq_lens[request["index"]]) if metadata else None,
                )
        return original_forward(self, *args, **kwargs)

    def sample(self, *args, **kwargs):
        state = self.execute_model_state
        if ACTIVE and state is not None and state.logits is not None:
            probs = torch.log_softmax(state.logits.float(), dim=-1)
            for request in ACTIVE:
                row = probs[request["index"]]
                vals, ids = torch.topk(row, 8)
                emit(
                    "logits", **request,
                    top=list(zip(ids.tolist(), vals.tolist())),
                    newline_lp=float(row[50118]), the_lp=float(row[133]),
                )
        result = original_sample(self, *args, **kwargs)
        ACTIVE.clear()
        return result

    runner_class._prepare_inputs = prepare
    runner_class._model_forward = forward
    runner_class.sample_tokens = sample


def attention_trace(impl_class):
    original = impl_class.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        stages = []
        if ACTIVE and attn_metadata is not None and kv_cache.ndim == 4:
            blocks, heads, block_size, _ = kv_cache.shape
            key_cache, value_cache = kv_cache.reshape(blocks, heads, block_size * 2, -1).chunk(2, dim=2)
            for request in ACTIVE:
                i = request["index"]
                offset = request["offset"]
                end = offset + request["num_scheduled"]
                seq_len = int(attn_metadata.seq_lens[i])
                page_count = (seq_len + block_size - 1) // block_size
                block_table = attn_metadata.block_table[i, :page_count].tolist()
                page_hashes = []
                for page, block in enumerate(block_table):
                    valid = min(block_size, seq_len - page * block_size)
                    page_hashes.append([
                        digest(key_cache[block, :, :valid]),
                        digest(value_cache[block, :, :valid]),
                    ])
                stages.append((request, {
                    "layer": getattr(layer, "layer_name", "?"),
                    "seq_len": seq_len, "block_size": block_size,
                    "block_table": block_table,
                    "slot_mapping": ints(attn_metadata.slot_mapping[offset:end]),
                    "query_start_loc": ints(attn_metadata.query_start_loc),
                    "query_sha256": digest(query[offset:end]),
                    "last_query_sha256": digest(query[end - 1:end]),
                    "page_hashes": page_hashes,
                    "isa": str(getattr(layer, "isa", getattr(self, "isa", None))),
                }))
        result = original(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
        for request, row in stages:
            end = request["offset"] + request["num_scheduled"]
            row["last_attention_output_sha256"] = digest(output[end - 1:end])
            emit("attention", **request, **row)
        return result

    impl_class.forward = forward

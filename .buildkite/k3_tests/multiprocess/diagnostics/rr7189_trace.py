# SPDX-License-Identifier: Apache-2.0
"""Opt-in tracing for the CPU vLLM wheel used by the #7189 reproduction."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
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
                blocks_to_zero=result.new_block_ids_to_zero,
                block_copies=result.kv_cache_block_copies,
                has_sync_kv_loads=result.has_sync_kv_loads,
            )
        return result

    scheduler_class.schedule = schedule


def worker_trace(runner_class):
    original_prepare = runner_class.prepare_inputs
    original_sample = runner_class.sample

    def prepare(self, *args, **kwargs):
        batch = original_prepare(self, *args, **kwargs)
        ACTIVE.clear()
        for i, req_id in enumerate(batch.req_ids):
            if PREFIX not in req_id:
                continue
            state_index = int(batch.idx_mapping[i])
            prompt_len_state = self.req_states.prompt_len
            prompt_len = int((prompt_len_state.np if hasattr(prompt_len_state, "np") else prompt_len_state)[state_index])
            computed = int(batch.num_computed_tokens_np[i])
            if computed > prompt_len + 1:
                continue
            start, end = (int(x) for x in batch.query_start_loc[i:i + 2])
            req = {
                "req": req_id, "index": i, "offset": start,
                "num_scheduled": end - start, "computed": computed,
                "prompt_tokens": prompt_len,
            }
            ACTIVE.append(req)
            emit(
                "model-input", **req, positions=ints(batch.positions[start:end]),
                input_ids=ints(batch.input_ids[start:end]),
                seq_len=int(batch.seq_lens[i]),
                prefill_len=int(batch.prefill_len_np[i]),
                last_sampled=int(self.req_states.last_sampled_tokens[state_index, 0]),
                is_prefilling=bool(batch.is_prefilling_np[i]),
                computed_device=int((self.req_states.num_computed_tokens.gpu if hasattr(self.req_states.num_computed_tokens, "gpu") else self.req_states.num_computed_tokens)[state_index]),
            )
        return batch

    def sample(self, hidden_states, input_batch, *args, **kwargs):
        if ACTIVE:
            logits_fn = getattr(self.model_state, "compute_sample_logits", self.model.compute_logits)
            logits = logits_fn(hidden_states[input_batch.logits_indices])
            probs = torch.log_softmax(logits.float(), dim=-1)
            for req in ACTIVE:
                i = req["index"]
                row = probs[int(input_batch.cu_num_logits[i + 1]) - 1]
                vals, ids = torch.topk(row, 8)
                emit(
                    "logits", **req, top=list(zip(ids.tolist(), vals.tolist())),
                    newline_lp=float(row[50118]), the_lp=float(row[133]),
                )
        result = original_sample(self, hidden_states, input_batch, *args, **kwargs)
        ACTIVE.clear()
        return result

    runner_class.prepare_inputs = prepare
    runner_class.sample = sample


def logical_views(cache):
    nb, heads, bs, packed = cache.shape
    keys, values = cache.reshape(nb, heads, bs * 2, packed // 2).chunk(2, dim=2)
    return keys.reshape(nb, heads, packed // 2, bs).transpose(-1, -2), values


def kernel_controls(original, impl, layer, query, key, value, cache, metadata, output, request, args, kwargs):
    b = request["index"]
    begin = request["offset"]
    end = begin + request["num_scheduled"]
    seq = int(metadata.seq_lens[b])
    bs = cache.size(2)
    count = (seq + bs - 1) // bs
    pages = metadata.block_table[b, :count].to(torch.long)
    assert metadata.block_table.shape[0] == 1 and b == 0
    compact = cache.index_select(0, pages).contiguous()
    table = metadata.block_table.clone()
    table[b, :count] = torch.arange(count, dtype=table.dtype)
    compact_metadata = replace(metadata, block_table=table)
    exact = output[begin:end]
    results = {}
    for label, input_cache, attn in (
        ("compact", compact, compact_metadata),
        ("repeat", cache, metadata),
    ):
        result = torch.empty_like(output)
        original(impl, layer, query, key, value, input_cache, attn, result, *args, **kwargs)
        delta = (result[begin:end].float() - exact.float()).abs()
        results[label] = {
            "changed_rows": (delta.reshape(end-begin, -1).amax(1) != 0).nonzero().flatten().tolist(),
            "max_abs": float(delta.max()),
        }
    if seq % bs:
        keys, vals = logical_views(compact)
        keys[-1, :, seq % bs:].zero_()
        vals[-1, :, seq % bs:].zero_()
    result = torch.empty_like(output)
    original(impl, layer, query, key, value, compact, compact_metadata, result, *args, **kwargs)
    delta = (result[begin:end].float() - exact.float()).abs()
    results["zeroed_compact"] = {
        "changed_rows": (delta.reshape(end-begin, -1).amax(1) != 0).nonzero().flatten().tolist(),
        "max_abs": float(delta.max()),
    }
    return results


def attention_trace(impl_class):
    original = impl_class.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        stages = []
        if ACTIVE and attn_metadata is not None and kv_cache.ndim == 4:
            blocks, heads, block_size, _ = kv_cache.shape
            key_cache, value_cache = logical_views(kv_cache)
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
            begin = request["offset"]
            row["last_attention_output_sha256"] = digest(output[end - 1:end])
            row["attention_row_sha256"] = [digest(output[j]) for j in range(begin, end)]
            if row["layer"].endswith("layers.0.self_attn.attn") and request["computed"] in (384, 498):
                row["kernel_controls"] = kernel_controls(
                    original, self, layer, query, key, value, kv_cache, attn_metadata, output, request, args, kwargs,
                )

            emit("attention", **request, **row)
        return result

    impl_class.forward = forward

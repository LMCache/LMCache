# Multimodal Cache Keying

Status: implemented (in-process connector and all MP connector variants)

## Problem

vLLM emits identical placeholder token IDs for every multimodal item, so raw
token IDs cannot distinguish two different images: with token-based chunk
hashing alone, the same text with different images would produce identical
cache keys and silently share KV entries (cross-image contamination).

vLLM's own prefix cache solves this by appending `(mm_hash, offset)` extra
keys to each block hash. LMCache's key derivation is token-based and flows
through interfaces that carry only token IDs (lookup RPC, MP connector
metadata), so LMCache instead substitutes the placeholder token IDs with
values derived from the multimodal identifier before hashing.

## Contract

`lmcache/integration/vllm/utils.py`:

- `mm_hash_to_token_values(identifier, length)` derives a deterministic
  sequence of `length` values, each in `[0, 2**31)`, from the full
  identifier (SHA-256 based, counter-mode expansion). Guarantees:
  - **Full entropy**: every position gets an independent 31-bit value, so a
    chunk overlapping `k` placeholder tokens carries `31*k` bits of item
    identity (effectively bounded only by the 64-bit chunk-hash width for
    `k >= 3`).
  - **Position dependence**: the value at offset `i` is a function of the
    whole identifier *and* of `i`, so no two positions repeat. This is what
    makes the entropy accumulate: a span holding one repeated value carries
    that value's entropy however long the span is. It also separates two
    segments of the same item, which matters on the one path where the
    chunk hash is not chained -- `SegmentTokenDatabase` hashes each segment
    on its own, so nothing else there distinguishes an item's first tokens
    from its later ones. Under `ChunkedTokenDatabase` the prefix chain
    already carries position, and this property is the entropy argument
    alone. vLLM's `(mm_hash, offset)` extra keys encode the same pair.
  - **Prefix stability**: `values(x, m) == values(x, n)[:m]` for `m <= n`,
    so partial prompts (save-path truncation, chunk boundaries) hash
    consistently with full prompts.
- `apply_mm_hashes_to_token_ids(token_ids, mm_hashes, mm_positions)`
  overwrites each placeholder span in-place with that sequence, truncating
  at the tensor length. `token_ids` must be the full prompt or a prefix of
  it: `PlaceholderRange.offset` is absolute, so a suffix or a mid-slice
  would substitute the wrong positions and raise nothing.

Values are capped at 31 bits so they stay positive in a signed int32, the
narrowest integer representation token IDs may pass through downstream.

## Prompt embeddings

`prompt_embeds` requests have the same problem: vLLM puts token ID 0 at every
position fed by embeddings and keys its own prefix cache on a per-block hash
of them. `apply_prompt_embeds_to_token_ids` digests the rows in groups of 16
positions (with the dtype) and fills those positions with the
`mm_hash_to_token_values` expansion of the digest. Groups are aligned to the
prompt start, so prompts sharing an embeddings prefix share the keys of the
chunks they have in common. With a chunk size that is not a multiple of 16,
a group straddling a chunk boundary only costs reuse of that chunk.
In mixed mode a group with any embeddings position is substituted whole
(its real token IDs are digested with the rows), so a lone embedding in a
chunk carries the full digest, not one 31-bit value; groups of real token
IDs only keep them. Only a one-position last group is left with a single
value, and that position is the final prompt token, which vLLM recomputes
on a full hit. MP connector only.

## History

The original implementation (`hex_hash_to_int16`) collapsed the identifier
to 16 bits and filled the whole span with that single value. By the birthday
bound, ~300 distinct same-shape images gave ~50% probability of two images
sharing all their cache keys — a silent false hit serving the wrong image's
KV (issue #3301). `mm_hash_to_token_values` replaces it; on upgrade,
previously cached multimodal entries miss (safe) rather than collide.

## Alternative considered

Passing the full `mm_hash` through `TokenDatabase._hash_tokens(extra_keys=...)`
(the channel reserved for this) is the vLLM-aligned design, but requires
extending every token-carrying interface (lookup request protocol, MP metadata,
SDK) to carry per-chunk extra keys. The substitution approach achieves
equivalent collision resistance with no interface changes and fixes all
existing substitution call sites at once. `extra_keys` remains the right
channel for request-scoped metadata that must NOT be baked into tokens
(e.g. LoRA IDs). The MP connector carries the LoRA adapter out of band as the
`lora` tag (`lmcache.tag.lora`), which the MP server makes part of every
object key.

## TODO: migrate to an explicit `extra_keys` channel

Substitution is the right minimal change for image/video models, but it only
works when the identity has placeholder tokens to overwrite. The end-state
design is vLLM's: `key = hash(tokens, extra_keys)`, with identity carried
out-of-band through every token-carrying interface (lookup RPC, MP metadata,
storage key schema, SDK). At that point `mm_hash` substitution degenerates
into one producer of extra keys and can be retired.

Do the migration when the first of these lands, not before:

- **Modality LoRA support** (Phi-4-multimodal): the LoRA affects all KV and
  has no placeholder span to substitute — identity MUST go out-of-band.
- **`cache_salt` / request-scoped key partitioning**: same shape, same
  channel.
- **A second engine integration wants shared keys with vLLM semantics**
  (SGLang/TRT-LLM beyond the bypass guard).

Migration sketch: (1) extend `ObjectKey`/`_hash_tokens` call sites to
accept per-chunk `extra_keys`; (2) version the MP wire protocol and storage
key schema (old entries miss, never collide); (3) reimplement `mm_hash` as
an extra-key producer; (4) drop `apply_mm_hashes_to_token_ids` after one
deprecation cycle. Keys must remain engine/transport-independent — do NOT
shortcut by consuming vLLM `block_hashes` (couples key space to vLLM block
size and version, breaking cross-engine sharing and offline key
recomputation).

## Coverage

Substitution is applied on:

- the in-process connector (`vllm_v1_adapter.py` in the external
  [`LMCache_inprocess`](https://github.com/LMCache/LMCache_inprocess)
  package: save, load, lookup),
- the main MP connector (`lmcache_mp_metadata.py`; every key-carrying call
  reads through `packed_token_ids()`. Multimodal requests pack substituted
  IDs from `get_token_ids()`, while text-only requests pack the vLLM token
  buffer directly. This covers lookup, eager prefetch and lock release in
  `lmcache_mp_connector.py`, plus store and retrieve metadata in
  `lmcache_mp_metadata.py`).

NOT yet handled (multimodal requests on these paths can still cross-hit and
need either substitution or an MM bypass guard):

- SGLang and TRT-LLM integrations
- token-addressed SDK/CLI paths
- `prompt_embeds` on the in-process connector

## Verification

- Unit: `tests/integration/vllm/test_mm_hash_utils.py` (properties +
  16-bit collision regression),
  `tests/integration/vllm/test_mp_connector_mm_keys.py`,
  `tests/integration/vllm/test_prompt_embeds_hash_utils.py`,
  `tests/integration/vllm/test_mp_connector_prompt_embeds_keys.py`.
- Acceptance: `tests/e2e_mm/` (real-engine matrix: cross-image isolation,
  collision pressure, chunk-boundary phases, mixed traffic, multi-image,
  video modality, preemption recompute; T3 `mp_connector` scenario reruns
  the T0/T1 core against a real MP cache server through the main MP
  connector, including a per-path detector negative control).

# Public prefixes in MP prefix caching

A trusted gateway can opt a request into sharing the complete chunks of a
common prompt prefix. It sets `lmcache.cache_salt_start` to the token offset
of the first private token. A boundary of 500 with 256-token chunks shares
only tokens 0–255. The chunk ending at 512 stays private.

The boundary is absolute. For a slice starting at chunk `s` with `n` full
hashes, `count_public_chunks` returns
`min(n, max(0, boundary // effective_chunk_size - s))`. The size comes from
the registration. Worker transfers, covered-prefix touches, suffix prefetch,
windowed lock release and end-of-session touches each use their own slice.
This prevents a later store or a window starting inside private text from
restarting the public prefix.

Both IPC key expanders accept a keyword-only `num_public=0`. They expand
the leading hashes under the existing empty salt and the rest under the
request salt across every group and rank. Matching tags and rolling hashes
still apply. Neither the boundary nor the count becomes an identity field.
An omitted boundary means zero. Invalid values raise `ValueError`.

Pending shared-memory reads and writes also distinguish the boundary.
Two requests on one worker can have equal IPC keys but reserve different
objects. The server keeps their reservations separate until commit. This
discriminator stays local to the pending maps.

Unfull objects and CacheBlend retain the request salt, including transfers
that CacheBlend delegates to the shared worker path. Cache control and the
coordinator continue to resolve a single salt. See [#7893](https://github.com/LMCache/LMCache/issues/7893)
for the proposed interfaces and outstanding policy questions.

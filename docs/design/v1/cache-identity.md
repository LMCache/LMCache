# Cache identity tags

`ObjectKeyIdentity.tags` holds opaque string dimensions that participate in
cache matching. The mapping is copied, sorted by name, and made immutable so
insertion order and caller mutation cannot change equality or hashing.

Persistent L2 names append a versioned, canonical token:

```text
untagged: <model>@<rank>@<group>@<hash>[@<salt>]
tagged:   <model>@<rank>@<group>@<hash>@<salt>@x1-<token>
```

The token is unpadded base64url of the compact JSON tag map. The explicit empty
salt field prevents an unsalted tagged key from aliasing a legacy salted key.
Existing untagged names remain unchanged. Decoders reject unknown versions,
malformed maps, and noncanonical encodings. Python and native filesystem codecs
preserve the same representation without imposing backend-specific name-length
limits; storage backends report unsupported names through their normal I/O
results.

`EncodedObjectKey` and the internal `ObjectKeyIdentity` protobuf carry the same
mapping. Multiprocess clients select matching tags with string-valued
``lmcache.tag.<name>`` entries in ``IPCCacheServerKey.request_configs``. Object
expansion strips the prefix and preserves the canonical mapping through store,
lookup, and transfer paths. Invalid matching tags reject only their RPC instead
of being dropped or leaving the client waiting for a timeout. Control-plane
behavior belongs in a separate layer.

## Internal tags

Two tag names are reserved; requests cannot set them.

- `chunk_size`: the effective full chunk size of an unfull chunk.
- `stored_layout`: set per object group when its stored bytes changed layout,
  so objects an older LMCache stored never match. `blocked_scale_v1` marks
  blocked-scale groups with 68- or 584-byte rows, now stored per token as
  values then scale (`blocked_scale_geometry`: an 8-byte scale if the row
  divides by 8, else 4). Registration sets it on `ShardReplicationDesc`. The
  coordinator resolves keys without a registration, so its blend namespaces and
  chunk matching ignore this tag.

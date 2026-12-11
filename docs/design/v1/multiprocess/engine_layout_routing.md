# Engine layout routing

A vLLM scheduler and its worker ranks read the engine ID from the vLLM KV
transfer configuration. The worker sends the ID with its cache registration
and retains it across registration retries. The scheduler includes it in
lookup and lock-release keys. Worker transfers carry the same ID and validate
it against their instance registration before using the cache.

The MP server keeps one layout entry per model name, model-parallel world size,
and engine ID. Each worker owns its instance registration and holds one
reference to the layout. Unregistration and liveness reaping drop that
reference. The final reference removes the layout. Registrations and lookups
without an engine ID use the legacy model-name/world-size pair. A lookup with
an unknown engine ID reports a miss.

The routing ID travels as request metadata outside the matching tags. It does
not affect token hashes or object keys, so a vLLM restart can reuse existing
compatible KV. Matching tags continue to govern object compatibility.

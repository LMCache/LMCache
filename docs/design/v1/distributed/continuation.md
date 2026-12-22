# Resume at one verified boundary

Treat global attention, local windows, recurrent tensors and any other
state needed for the next token as a single checkpoint. The engine
defines the complete inventory independently of storage. A component
names a group, rank, absolute half-open range and layout. Include
positions, padding, scale format and sharding in the contract. A
component may be optional for finding a hit and required for using it.

Keep the immutable producer manifest in a trusted index. Bind it to
the namespace, execution fingerprint, token prefix, absolute hit and
generation. Capture bytes only from a known exact parent. A cache key
includes the manifest identity and its component. Publish a generation
only after all parts are available. Never reuse another generation's
index entry or publish a partial checkpoint.

On a hit, supply the independently expected boundary. Restore checks
all lengths and fingerprints before returning any bytes. Verify again
after staging at the destination, while its blocks remain private.
A miss requires recomputation. A successful check verifies transport,
not the producer claim or the model's interpretation of the bytes.
Storage placement, locking and atomic publication belong to the caller.

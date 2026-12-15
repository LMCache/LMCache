# Prefix tree view

Module: `lmcache/v1/mp_coordinator/views/prefix_tree_view.py`

A cache policy that plans by prompt prefix, for example one that evicts a
prompt's tail before its head (e.g. Gandalf), must know the prefix tree.
`PrefixTreeView` builds the prefix tree for the fleet from cache events. Views
consume each batch in class-name order, so it runs after the key directory and
asks the directory whether a deleted key has copies left.

## Building the tree

- `STORE` — a new chunk whose entry carries its token IDs and offset links to
  its parent: the chunk one position earlier whose hash, extended by these
  tokens, gives the new chunk's hash. The parent chunk is searched from the
  most recently added chunks in the tree (per model, salt and tags).
- `DELETE` — a key leaves its chunk once the key directory holds no copy of
  it. A chunk leaves the tree once it holds no key and no cached chunk
  continues it; emptied parents follow.
- `fence_instance` — when an MP server restarts or leaves, the key directory
  drops the L1 copies it reported, and no event lists them. The view checks
  every key against the directory and applies the `DELETE` rule to those with
  no copy left.

Linking hashes the tokens with the coordinator's `hash_algorithm`. It must
match the MP servers', or no chunk finds its parent.

## Branches

A branch is a stretch of chunks that ends where the tree forks or stops: at a
chunk with two or more children, or with none. For example, two prompts that
share the chunks `A B` and then continue with `C D` and with `E F` form three
branches: `A B`, `C D` and `E F`. The view stores only the chunks;
`branches()` and `branch_of` work out branches from them on each call. A
branch's ID is its first chunk's id, and `prev` is the ID of the branch it
continues. Continuing a prompt grows its branch. A prompt that diverges inside
a branch splits it: the head keeps its ID, and the two tails get their own.
When a fork loses all but one side, the branches join again. An ID stays valid
until a store or delete moves where its branch starts.

A chunk holds one key per object group and rank, for example the KV cache and
the recurrent state of a hybrid model. A branch lists its keys in chunk order,
then by group and rank, so a policy can pick single keys and keep the chunk
order.

## Design choices

1. Stores, deletes and `fence_instance` calls update only the prefix tree of
   chunks. The branches are worked out from it when the view is read. The
   view then holds no branch state to keep consistent; in exchange, each
   `branches()` call walks the whole tree. The walk holds the view's lock, so
   event batches that arrive meanwhile wait in the coordinator. The MP
   servers' stores do not wait, because the servers report events in the
   background. Less overhead per event.
2. For now, a chunk's parent is searched among the `_RECENT_PER_POSITION`
   most recently added chunks one position earlier. The MP server already
   knows each chunk's parent hash (`parent_hashes` on its `MP_TOKENS` event),
   but its cache-event subscriber leaves it off the `STORE` entry. Adding it
   there would let `consume()` look the parent up directly, find parents of
   any age, and remove the need for a matching `hash_algorithm`. Later due to
   larger change (only if needed).

# Frozen Interfaces

Some interfaces are frozen: other modules, plugins and downstream code are
written against them, so they must stay as they are. The rule:

> A frozen interface may not gain, lose or change a public member, a signature
> or its documented semantics without an approved design change.

The annotation lives in `lmcache/v1/common/frozen_interface.py`, the check in
`tools/check_frozen_interfaces.py`, and the recorded surface in
`tools/frozen_interfaces.lock`. The check runs in pre-commit and CI. The frozen
interface of `lmcache/v1/distributed/` is described in
[`v1/distributed/frozen_interfaces.md`](v1/distributed/frozen_interfaces.md).

## The annotation

```python
from lmcache.v1.common.frozen_interface import deprecated_interface, frozen_interface


@frozen_interface
class Store(ABC):
    @abstractmethod
    def put(self, key: str, ttl: int = 30) -> bool:
        """Store one object."""

    @deprecated_interface("put")
    def put_legacy(self, key: str) -> bool:
        """Old spelling of put."""
```

- `@frozen_interface` marks a class. Every public member is frozen: methods,
  properties, class attributes, dataclass fields and enum members. Public means
  the name does not start with an underscore; dunder methods such as `__init__`
  are public too.
- `@deprecated_interface(replacement)` marks a member or a class that is frozen
  and no longer maintained. It stays exactly as it is, no updates to it are
  accepted, and callers should move to the replacement. Always write the
  parentheses, `@deprecated_interface()` when there is no replacement.

`@frozen_interface` returns the class unchanged. `@deprecated_interface` on a
function or method makes its first call emit a `DeprecationWarning` and a log
warning, such as `Store.put_legacy is deprecated: use put instead`. On a class
it only marks it, so subclassing, `isinstance` and construction are unaffected.

`@deprecated_interface(...)` is the only deprecation decorator in LMCache, for
frozen and non-frozen code alike. Inside a frozen class the deprecation is
therefore part of the snapshot.

Put the class decorators above `@dataclass` and `@runtime_checkable`, and
`@deprecated_interface` below `@property` and `@abstractmethod`.

## How the check works

`tools/check_frozen_interfaces.py` parses every module under `lmcache/` with
`ast`, without importing it. For each frozen class it writes down the name, the
bases, the other decorators, every public class attribute with annotation and
value, and every public method with decorators, full signature (annotations and
defaults) and a hash of its docstring. The class docstring is hashed too, so
rewording a documented contract is caught like a signature change. The result
must equal `tools/frozen_interfaces.lock`. If it does not, the check prints a
diff per module (`-` is the snapshot, `+` is the source) and fails:

```text
lmcache/v1/example.py: frozen interface differs from tools/frozen_interfaces.lock
@@ -3,3 +3,3 @@
     LIMIT: int = 8
-    def put(self, key: str, ttl: int=30) -> bool doc=9e1b0c4d7a21
+    def put(self, key: str, ttl: int=60) -> bool doc=9e1b0c4d7a21
     @property def size(self) -> int doc=51c2a8e0b3f4
```

A module that defines a frozen class is a frozen module. Every other public
class or function at its top level is listed in the snapshot as `non-frozen`,
by name only, so it can change freely. A new public class or function in a
frozen module therefore fails the check until it is either decorated or added
to the snapshot as `non-frozen`. Both ways change the snapshot, so a new public
name cannot enter a frozen module unnoticed.

Changes that do not touch the surface pass: method bodies, comments, private
members, private classes, and anything in a `non-frozen` class.

## Changing a frozen interface

1. Get the design change approved first.
2. Change the code, then run `python tools/check_frozen_interfaces.py --update`
   and commit `tools/frozen_interfaces.lock` with the code. Never edit the
   snapshot by hand.
3. A maintainer who approves the interface change applies the
   `allow-interface-change` label to the pull request. Without the label, the
   workflow `.github/workflows/frozen_interface_guard.yml` fails every pull
   request that changes the snapshot. Adding the label runs the check again,
   and the check reads the labels when it runs, so re-running an older failed
   run after the label is on also passes.

Applying a label needs triage rights on the repository, so a contributor
cannot apply it to their own pull request. The annotation, the
check, the snapshot and the workflow are owned through `.github/CODEOWNERS`, so
a change to any of them needs a review from their code owner.

To freeze a new interface, add `@frozen_interface` and follow the same three
steps. To stop freezing one, remove the decorator and do the same.

## Limits

- Only the class's own body is read. Inherited members are frozen only if the
  base class is frozen as well.
- Attributes assigned on `self`, members defined inside `if` or `try` blocks,
  and module-level constants and type aliases are not recorded.
- A docstring hash catches a reworded contract, not behaviour that changes
  under an unchanged docstring. That is what review and tests are for.
- Draft pull requests skip pre-commit, so the comparison with the snapshot runs
  once a PR is ready for review. The label workflow runs on drafts too.

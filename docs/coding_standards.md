# LMCache Code Quality and Review Standard

This document defines the coding quality standards and code review expectations for the LMCache project. All contributors (human and AI) should follow these standards. Reviewers should use this as the authoritative reference when reviewing PRs.

> **Source of truth**: This file is the canonical reference; `AGENTS.md` and
> `.gemini/styleguide.md` point here (`CLAUDE.md` is an `@AGENTS.md` pointer).

---

## 1. General Rules

### 1.1 PR Scope and Breakdown

- **PRs must be small and focused.** If the number of changed files is large, break it down conceptually into multiple PRs. Each PR should do one thing well.
- Prefer a series of small, reviewable PRs over one large omnibus PR.
- If a feature spans multiple modules, split by module boundary or by logical phase (e.g., interface change first, then implementation together with its tests).

### 1.2 Documentation Requirements

- **User docs** (`docs/source/`) and **design docs** (`docs/design/`) must be updated whenever there are user-facing changes or new functionalities.
- **Docstrings** must be updated whenever there are changes to existing functions, methods, or class fields.
- If there are documents specifying schemas of arguments or return values, update them as well.
- **Code owners** must be updated if ownership changes. Reviewers should remind PR authors.

### 1.3 License Header

All Python files must have `# SPDX-License-Identifier: Apache-2.0` as the first line.

---

## 2. Typing

### 2.1 Strong Typing is Enforced

- All functions and methods must have type hints for arguments and return values.
- **Avoid `Any`**. If the type is not clear, redesign the interface until it is.
- Generic containers must be fully typed:
  - Use `list[SomeType]`, not bare `list`.
  - Use `dict[KeyType, ValueType]`, not bare `dict`.
  - Use `tuple[int, str]` or `tuple[int, ...]`, not bare `tuple`.
- **Avoid `Optional`**. Prefer always initializing objects (even if empty/unused) over wrapping in `Optional`. If a value can genuinely be absent, use `X | None` syntax rather than `Optional[X]`.

### 2.2 Runtime Validation

- **Never use `assert` in production code**, including for internal invariants and type narrowing. Tests may use `assert`.
- Python removes assertions under `python -O`. When a check is necessary, use an explicit condition and raise an appropriate exception, such as `ValueError` for invalid input.
- The `ban-production-assert` pre-commit hook checks staged changes under `lmcache/`. It allows existing assertions in the same file. To check a committed branch, run `pre-commit run ban-production-assert --from-ref origin/dev --to-ref HEAD` against the upstream base.

---

## 3. Docstrings

### 3.1 When Docstrings Are Required

| Scope | Requirement |
|-------|-------------|
| Public functions and methods | Full docstring (always required) |
| Module-level / global helper functions | Full docstring |
| Long private helper functions | Full docstring |
| Short, clear class-private helpers | Short docstring acceptable |
| Override methods with no new behavior | Short docstring acceptable |

### 3.2 Full Docstring Format

A full docstring must include:

1. **Summary**: A clear one-sentence description of what the function does.
2. **Details** (when needed): A few more sentences covering:
   - Thread safety guarantees or requirements
   - Assumptions about the caller/callee
   - Important invariants
3. **Args**: Detailed description of every argument, including:
   - Type and purpose
   - Assumptions or constraints (e.g., "length of `keys` must equal length of `values`")
4. **Returns**: Detailed description of the return value.
5. **Raises**: All exceptions the function may raise.
6. **Note** (when needed): Important assumptions or caveats that developers should be aware of.

### 3.3 Docstring Accuracy

- Docstrings must match the function's **actual current behavior**, not planned future behavior.
- When modifying a function, always update the docstring to reflect the change.
- If a parameter is currently a no-op (accepted but not yet used), the docstring must say so explicitly. Do not describe behavior that is not yet implemented.

---

## 4. Function and Interface Design

### 4.1 Naming

- Function names must be **self-explanatory**. A developer should understand the behavior without reading the implementation.
- Parameter names should imply semantics. For predicates/filters, name them to indicate what `True`/`False` means (e.g., `key_eligible_filter` rather than just `filter`).
- Variable naming must be consistent across files and modules.
- Private methods and private members start with `_`.

### 4.2 Self-Contained Functions

- Functions should be self-contained. If a function's input is expected to come from another specific function (or its output is expected to feed into another), this must be **documented explicitly** in the docstring.

### 4.3 Parameter and Return Value Design

- **Avoid ambiguity in return values.** For example, returning `None` for both "process not finished" and "request not found" makes it impossible for the caller to distinguish. Use distinct return types or raise exceptions.
- **Document schemas** if the parameter or return value includes `dict` or complex containers. Specify the expected keys, value types, and semantics.
- **Avoid boolean parameters.** They make call sites unreadable. Prefer:
  - Breaking into two separate functions, or
  - Using an `enum` to make intent explicit.
- **Clarify caller assumptions** in the docstring (e.g., "caller must hold the lock", "must be called from the main thread").

### 4.4 Class Design

- **Minimize the public interface.** Follow the principle of minimal surface area -- only add a new public method or property when there is a concrete need.
- When a project-owned class intentionally implements a project-owned base
  interface or `Protocol`, prefer explicit inheritance (e.g.,
  `class LocalStore(StorageInterface):`) to make that relationship clear. Do not
  omit inheritance merely because a `Protocol` supports structural typing.
  Omitting it requires a concrete, explainable benefit, such as adapting an
  external type that cannot be modified.
- **Class fields with internal state** must have:
  - A clear, documented meaning
  - A clear invariant (at any point in time, a developer should know what the value should be without running the code)
  - A docstring or inline comment explaining it
- **Private members must never be directly accessed by other classes.** Interact only through public APIs. This is enforced by CI in `lmcache/v1/multiprocess/` and `lmcache/v1/distributed/`, but applies project-wide.
- Prefer `@property` that derives from existing data over storing redundant fields.

### 4.5 Config and Dispatch

- Use `isinstance()` on config objects to determine behavior, not string-based type names.
- Config classes should follow existing conventions (e.g., `@dataclass`). Controllers and managers should always be created (even with empty/default config), never wrapped in `Optional`.

### 4.6 Open-Source Extensibility and Layer Boundaries

- When several real implementations share a contract, prefer a small typed
  interface with polymorphic implementations over conditionals spread through
  callers. Use inheritance only when the subtype relationship and lifecycle are
  stable; prefer composition for independently varying capabilities.
- When implementations are maintained independently, prefer registry,
  entry-point, plugin, or bounded subclass discovery over a central list of
  vendor names. Discovery must have deterministic ordering, validation,
  conflict handling, and failure isolation.
- Draw responsibility boundaries before adding an abstraction. Dependencies
  should point from concrete adapters toward stable contracts, not from core
  orchestration toward vendor or engine implementations. Do not introduce a
  plugin hook, base class, or configuration option without a concrete extension
  need.
- Outside `lmcache/integration/<engine>/`, production code must remain
  inference-engine and model agnostic. Engine-specific cache layouts, request
  objects, scheduler semantics, and model-family decisions belong in the
  corresponding integration adapter and must cross into core code through
  LMCache-owned typed contracts.
- Middle-layer orchestration and contracts must remain accelerator,
  storage-backend, and transport agnostic. Hardware operations, storage
  implementations, and wire/IPC mechanisms belong behind their platform,
  storage, and transfer interfaces; do not branch on concrete backend names in
  unrelated orchestration code.
- On non-critical paths, optimize for readability and maintainability. Prefer
  explicit typed data structures and direct dispatch over compact but opaque
  encodings, reflection, metaprogramming, or implicit mutation. Use advanced
  mechanisms only for a demonstrated requirement, document the invariant, and
  test failure behavior.

#### Keep LMCache Core L2-agnostic

- Shared Core code, including the storage manager, store and prefetch
  controllers, and cache policies, must use
  [`L2AdapterInterface`](../lmcache/v1/distributed/l2_adapters/base.py) and
  backend-neutral capability contracts. Do not import concrete adapters or
  their configs, branch on a backend name or concrete type, or inspect
  adapter-specific fields or private state from these paths. This rule also
  applies to fixes and fast paths for an existing adapter.
- Keep backend-specific configuration validation, I/O, layout, and recovery
  inside the adapter and its helpers. Backend names and concrete types are
  appropriate at the registration, configuration parsing, and construction
  boundary, where a backend is selected and instantiated.
- If Core needs to coordinate optional behavior, reuse a backend-neutral
  capability or define a narrow contract for the demonstrated need. Specify
  behavior for adapters that lack the capability. For example, use
  `supports_global_eviction` when wiring an adapter into global eviction.
- Before submitting an L2 change, check whether a different adapter with the
  same interface and capabilities could use the shared path unchanged. Keep
  backend-specific regression coverage with the adapter and exercise any
  changed shared behavior through the common contract.

### 4.7 Stable Interfaces and General Workflows

In this section, the **public interface** is every public function (method or
property without a leading `_`) of every public class (class without a leading
`_`). A **general workflow** is code that serves every implementation of a
contract: the storage manager, the store, prefetch and eviction controllers and
their main loops, and the server's request path.

- **Interface semantics are general and self-contained.** A class or function
  must make sense without knowing how any other module is implemented. Test: you
  can write its docstring without naming another module. Do not add a parameter,
  flag, field, or return value that exists only for one caller's special case,
  and do not bend an interface to work around a bug in another module; fix the
  bug where it is.
- **The public interface is frozen by default.** Do not add a public function
  to a public class, add a public class, or change the arguments of an existing
  public function (add, remove, rename, retype, or change a default) unless the
  PR links an issue or design doc in which a CODEOWNER of the affected path
  approved that interface. A large new feature gets this approval through its
  design doc (Section 5.1), which must list the interface changes. A bug fix or
  a small feature works within the existing interface.
- **General workflows do not know the concrete type of their inputs.** Do not
  add an `if` branch for one kind of input: no `isinstance` against a concrete
  L1 manager, L2 adapter, module, or config subclass, no comparison of type
  names, and no `getattr` probing for an attribute only some implementations
  have. Two things are not such branches: selecting and constructing an
  implementation at the registration or config-parsing boundary (Section 4.5),
  and dispatching over the workflow's own closed set of commands (for example
  `AddAdapterOp` / `RemoveAdapterOp`).
- **Specialized logic belongs in policy classes.** A policy class implements a
  general contract that the core module calls without knowing which policy it
  holds, for example
  [`StorePolicy`](../lmcache/v1/distributed/storage_controllers/store_policy.py),
  [`PrefetchPolicy`](../lmcache/v1/distributed/storage_controllers/prefetch_policy.py),
  and the eviction policies. Put behavior for one deployment mode, backend, or
  input type in a policy implementation, not in the controller.
- **A data class serves one contract.** Do not build a catch-all context or
  info object that gathers fields for several unrelated modules and is passed
  through the code. Pass each module only what it uses, and do not add a field
  to a shared data class because a single consumer needs it.
- **When the rules conflict, stop.** If the change seems to need both a new
  interface and a type branch, or no existing policy contract fits, do not pick
  the smaller violation. Open an issue (agents: ask the user) and get the
  interface approved first.

Existing code that breaks these rules is not a precedent; do not copy it.

Bad -- the general workflow asks what kind of L1 manager it holds:

```python
region_count = (
    manager.memory_region_count()
    if isinstance(manager, DevDaxL1Manager)
    else 1
)
```

Good -- the controller calls the policy contract and never learns which policy
or which adapters it is working with:

```python
plan = self._policy.select_store_targets(keys, routing_descriptors)
```

---

## 5. New Functionality

### 5.1 Design Documentation

- **A design doc is required** for non-trivial new features or architectural changes.
- **`docs/design/` mirrors the `lmcache/` package tree.** A design doc for code at
  `lmcache/<path>/` lives at `docs/design/<path>/`. For example, design docs for
  `lmcache/v1/distributed/l2_adapters/` go under
  `docs/design/v1/distributed/l2_adapters/`. A doc that spans several sibling
  submodules belongs at their common parent directory.
- Use descriptive file names (e.g., `overall.md`, `l2_eviction.md`, `query-command.md`)
  rather than mirroring module file names. See `docs/design/README.md` for the full
  convention.
- User-facing READMEs (`README.md` in module directories) stay next to the code and
  are symlinked from the corresponding `docs/design/<path>/` location -- do not move
  them.

### 5.2 Testing

- All new features must include corresponding unit tests.
- All bug fixes must include regression tests.
- Tests must:
  - Verify the **public interface and docstring contract**, not implementation details.
  - Be written as if the function's implementation is unknown.
  - **Not access private members** (`_`-prefixed) of the class under test.
  - Not test private helper functions directly. Exercise them through the public API.
- Test files should mirror the source structure under `tests/`.
- Use `tests.import_utils.lmcache_path()` for product files,
  `lmcache_subprocess_env()` for product subprocess environments, and `repo_path()`
  only for checkout resources. Do not derive product paths from the test location
  or inject the checkout into import paths.
- The `check-test-imports` pre-commit hook catches literal checkout package paths,
  checkout `sys.path`/`PYTHONPATH` injection, and forced checkout `cwd`. It follows
  simple pathlib and assignment/import aliases, not arbitrary dynamic code.
  Intentional source-inspection/build tests can exempt an expression or function
  with `# test-import: allow -- reason` on the same or preceding line.

#### Test-first order

New features, behavior changes, and bug fixes are test-first. Tests are written
from the agreed behavior before the code that implements it, so they check the
contract instead of echoing whatever the implementation happens to do.

1. **Design the user-facing surface.** Write the design doc (Section 5.1) and,
   if the feature has a CLI, define it: commands, flags and defaults, output,
   exit codes, and error messages.
2. **Write the end-to-end test before any implementation.** It drives the
   feature through its outermost public entry point the way a user would (the
   `lmcache` CLI in a subprocess, a server started and queried over its API, or
   the inference-engine integration path) and asserts only on what the user
   observes. Without a CLI, start from the outermost public API that reaches the
   feature.
3. **Finalize the interface.** Write the public classes and functions with full
   type hints and docstrings (Section 3), with bodies that
   `raise NotImplementedError`. The docstring is the behavior contract.
4. **Write unit tests against that interface before implementing it.** The
   rules above apply: test the docstring contract and never private members.
5. **Confirm the new tests fail for the expected reason**, such as an unknown
   command, `NotImplementedError`, or a wrong result. They must not fail because
   the test itself is broken. A new test that passes before the implementation
   exists is not testing the change.
6. **Implement until the unit tests and then the end-to-end test pass.**

For a bug fix, the regression test comes first. Reproduce the bug at the
highest level that shows it, confirm that the test fails on the current code,
then fix.

Do not edit tests to fit the implementation. If implementing shows that the CLI
or a docstring is wrong, change the design or docstring first, then update the
affected tests, and call out the contract change in the PR description.

Exempt from this order: refactors with no behavior change (existing tests must
keep passing unchanged), and changes that only touch documentation, CI, or
build config.

### 5.3 Reuse Existing Code

- When adding or updating functions, variables, or logic, check whether there is existing code that can be reused or existing state that can be exported instead of duplicating.

---

## 6. Modification to Existing Code

### 6.1 Documentation and Schema Updates

- **Must update docstrings** for any modified functions or fields.
- **Should update** user docs and design docs if the change affects behavior or APIs.
- Update schema documents if argument or return value structures change.
- Check for existing reusable code before introducing new helpers or utilities.

### 6.2 Caller Impact Analysis (Global View)

Any change to an existing function, class, or module must be evaluated in the
context of its **callers**, not just the file being edited. A local change that
looks correct in isolation can silently break unchanged code that depends on the
prior contract. Authors and reviewers must both take this global view.

**When caller analysis is required:**

- Adding, removing, renaming, or reordering function parameters
- Changing a parameter's type, default value, or accepted domain (e.g., allowing `None` where it wasn't before, or narrowing an accepted type)
- Changing the return type, return semantics, or the meaning of sentinel values (e.g., what `None` means)
- Adding, removing, or changing the exceptions a function raises
- Changing side effects, ordering guarantees, thread-safety guarantees, or blocking vs. non-blocking behavior
- Changing invariants of a class field that other classes read via a public accessor
- Modifying a public method that is part of an interface or base class (subclasses are callers too)

**How to perform the analysis:**

1. **Find every caller** of the changed symbol across the codebase, including:
   - Non-test production code
   - Unit tests and integration tests
   - Documentation snippets and examples
   - Downstream integrations (e.g., `lmcache/integration/vllm/`)
2. **For each caller, verify:**
   - The new signature is compatible (keyword-arg callers are especially sensitive to renames).
   - Caller assumptions about return values, exceptions, and side effects still hold.
   - If the caller passes the function's output to another function, that downstream contract still holds.
3. **Update callers in the same PR** when a breaking change is genuinely required. Do not leave callers broken with the intent to fix them later.
4. **Prefer backwards-compatible extensions** (new parameter with a default, new optional return field) over breaking changes unless there is a strong reason.
5. **If the change affects a base class or protocol**, check all implementers, not just direct callers.

**When in doubt, err on the side of reading one more caller.** The cost of
reading five call sites is small; the cost of a latent bug that ships because no
one looked is large.

---

## 7. Code Organization and Style

### 7.1 File Structure

- Module-level helper functions go **at the top** of the file (after imports, before classes).
- Private/helper methods within a class go **at the end** of the class, after all public methods.
- Code file length should not be too long. If a file is growing large, think about breaking it into smaller modules.

### 7.2 Import Ordering

Imports must follow this section-heading convention:

```python
# Standard
import os

# Third Party
import torch

# First Party
from lmcache.v1.multiprocess.config import LMCacheMPServerConfig

# Local
from .utils import helper
```

- All imports must be at the top of the file. No lazy imports.
- Always `import torch` before importing native C extensions
  (`lmcache.cuda_ops`, `lmcache.xpu_ops`, etc.).

### 7.3 Formatting and Linting

All code must pass `pre-commit run --all-files` (mirrors CI: ruff lint/format,
isort, mypy, codespell). C++/CUDA files use clang-format (Google style, 80-col).
Rust code uses `cargo fmt` and `cargo clippy`.

#### Direct torch device check

The `ban-direct-torch-device` hook uses
[`tools/check_direct_torch_device.py`](../tools/check_direct_torch_device.py).
It checks executable Python syntax, including annotations and definition fields,
while ignoring comments and strings. It recognizes direct backend references,
import/assignment aliases, constant `getattr`, and literal list/tuple contents
through indexing, unpacking and direct iteration. Function, class, lambda and
comprehension bindings respect lexical scope.

This is a bounded lint check, not a general Python data-flow analyzer:

- Function bodies are inspected independently, not simulated at call sites.
  Arguments, return values, escaping closures and call effects are not propagated.
- Deferred function globals use a conservative union of module-level bindings.
  An import after a definition is recognized, but exact call timing is not.
- Mutable container writes and alias identity, dictionary contents, container
  arithmetic/slices, wrapper iterators and generator consumption are not inferred.
  Generator expressions are still inspected for direct references.
- Branches conservatively join bindings. Loops flatten sequence shapes to keep
  analysis finite; only simple match captures propagate their subject.

These limits can produce both missed indirect references and conservative
matches (for example, clearing a list after storing torch is not modeled).
Do not use indirect access to bypass the rule; use platform abstractions instead.
Keep regression tests for supported syntax and explicit boundary cases rather
than adding Python execution machinery to cover unusual indirection.

### 7.4 Logging

- Use the project's `init_logger(__name__)` from `lmcache.v1.common.logging`, not bare `logging.getLogger()`.
- Operational logs (store/retrieve activity, background task progress) should be at `DEBUG` level, not `INFO`.
- Log levels must be appropriate: do not use `WARNING` for conditions that are expected during normal concurrent operation (e.g., a key not found due to a benign race condition).
- Use lazy `%`-formatting, not f-strings, in log calls so interpolation only runs when the record is emitted: `logger.info("instance %s", instance_id)`, not `logger.info(f"instance {instance_id}")`.
- Pick the format specifier from the variable's **type annotation**, not from neighboring log calls:
  - `int` (counts, numeric IDs) → `%d`
  - everything else (`str`, `bool`, objects, exceptions) → `%s`
  - floats use `%f` / `%.2f` as appropriate
  - Watch ambiguous names: `instance_id` is a `str` in most modules (e.g. `cache_engine.py`, `config_base.py`) but an `int` GPU index in some multiprocess modules -- check the annotation before choosing `%s` vs `%d`. Bools print as `1`/`0` under `%d`, so use `%s` when you want `True`/`False`.

### 7.5 Error Handling

- Error/failure paths must not leave the system in an inconsistent state. Check:
  - Locks are released
  - Pool entries are freed
  - File descriptors are closed
  - Partial state is cleaned up on failure

### 7.6 Resource Management

- Unbounded collections are memory leaks. If a set or dict grows over time (e.g., tracking seen keys), ensure entries are cleaned up when the corresponding resource is freed.
- CUDA/GPU resources must be properly managed (allocated, freed, synchronized).
- No unnecessary memory copies or allocations in hot paths, and no implicit
  GPU synchronization (`.item()`, `.cpu()`, `.tolist()`) on the store/retrieve
  hot path.

---

## 8. Thread Safety

- All shared state access must be protected by appropriate locks.
- Lock granularity should be appropriate -- not too coarse (blocking unrelated operations) and not too fine (risking missed synchronization).
- Even test-only or debug methods must hold `self._lock` for thread safety.
- When code runs under multiple controller threads (e.g., StoreController + PrefetchController), verify that concurrent access is safe.
- Start with the simplest correct design. Only introduce threading, locks, and queues when there is a concrete need that cannot be met otherwise.

---

## 9. Code Review Process

### 9.1 Review Focus

Reviews should focus on:
1. **Design decisions and architectural soundness** -- is this the right approach?
2. **Correctness** -- logic bugs, error handling, resource management, edge cases.
3. **Caller impact (global view)** -- do the changes break any unchanged callers, tests, or subclasses? (See Section 6.2.)
4. **Thread safety** -- shared state, lock protocols, concurrent access patterns.
5. **Code cleanliness and maintainability** -- naming, modularity, readability.
6. **Documentation** -- docstrings, design docs, user docs.
7. **Test coverage** -- especially failure paths and concurrent access.
8. **Design doc compliance** -- does the implementation match documented contracts?

Reviews should **not** focus on:
- Security-related issues (out of scope for most changes)
- Trivial style matters already caught by linters
- Unrelated refactors of unchanged code (only flag unchanged code when it is a **caller of a changed symbol** and the change affects it; do not report unrelated issues in unchanged code)

### 9.2 Severity Levels

| Severity | Meaning | Examples |
|----------|---------|----------|
| **error** | Must fix before merge | Missing SPDX header, missing type hints on public function, missing docstring on public function, new feature with zero tests, cross-class private member access, public interface added or its arguments changed without a linked CODEOWNER-approved issue or design doc (Section 4.7), new branch on a concrete input type in a general workflow (Section 4.7), poor architectural decision, ambiguous return values, `assert` in production code, **breaking change that leaves unchanged callers broken** |
| **warning** | Should fix | Docstring could be more detailed, tests that test implementation details, user-facing feature with no end-to-end test (Section 5.2), naming could be clearer, code could be more modular, catch-all data class that carries fields for unrelated modules (Section 4.7), missing `strict=True` on `zip` of parallel lists, **caller assumptions weakened without audit** |
| **info** | Suggestion only, non-blocking | Optional naming improvement, minor refactor for readability, style preference, **backwards-compatible extension where a cleaner API break might be justified** |

### 9.3 Reviewer Guidelines

- Only review lines in the diff. Do not report issues in unchanged code.
- Do not praise the code. Only report issues or confirm the PR is clean.
- Do not pad findings. If the PR is clean, say so.
- Be precise about file paths and line numbers.
- If unsure whether something is an issue, treat it as `info`, not `error`.
- Do not leave trivial or nitpick comments that do not affect correctness, maintainability, or readability.

### 9.4 Review Output Format

1. Start with a short summary of what the PR does.
2. Present **design doc compliance** as a table (requirement | pass/fail | notes) if a relevant design doc exists.
3. List issues grouped by severity (`error` > `warning` > `info`).
4. End with a summary table: severity | count | key items.

### 9.5 AI-Generated Code Signals

Check the diff against Section 10. Several violations together in one PR
suggest unreviewed AI output -- say so and ask the author to explain the design.

Severity: a broad `except` swallowing errors on a data path, or a defensive
branch masking real failures, is an **error**; boilerplate docstrings,
redundant guards, and style inconsistent with the surrounding module are
**warning**s.

---

## 10. AI-Assisted Coding

Hard requirements targeting the common failure modes of AI-generated code.

### 10.1 No Defensive Programming

- Do not handle failures that cannot occur. Validate at API boundaries
  (Section 2.2); internal helpers assume valid inputs. No speculative `None`
  checks or fallback defaults.
- Keep `try/except` narrow and catch specific types. `except Exception` only
  at thread/process entry points, RPC handlers, and background-loop bodies.
- Use `logger.exception` inside `except` blocks unless re-raising.

### 10.2 Comments and TODOs

- Comments explain WHY, not WHAT. Never narrate the change ("now we...",
  "previously..."); git history covers that.
- No docstring boilerplate that restates the signature on internal helpers.
- No TODOs that defer work the task requires. TODOs carry the owner's GitHub
  handle: `# TODO(Zhengfei): make this tunable`.

### 10.3 Match the Codebase

- Reuse existing helpers and patterns (Section 5.3); do not re-implement a
  textbook version.
- No speculative config options, hooks, or abstractions for problems the
  codebase does not have. New code should read as if the module's original
  author wrote it.

### 10.4 Do Not Reshape Interfaces for the Task at Hand

- Solve the task inside the existing public interface (Section 4.7). Do not add
  a public function, add an argument, or widen a data class because it is the
  shortest path to the current fix.
- Do not add a branch for one input type to a general workflow. Put the
  specialized behavior in a policy class.
- If neither is possible, stop and ask the user before writing the code.

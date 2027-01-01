# SPDX-License-Identifier: Apache-2.0
"""
Factory registry for L2 adapters.

Each adapter module self-registers a factory callable via
``register_l2_adapter_factory`` at import time.  The factory
signature is
``(L2AdapterConfigBase, Optional[L1MemoryDesc]) -> L2AdapterInterface``.

Built-in adapters are discovered via ``pkgutil`` but only
imported on demand -- their modules (and third-party
dependencies) are loaded only when the adapter type is
actually requested.
"""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Callable, Optional
import ast
import importlib
import importlib.util
import pathlib
import sys

if TYPE_CHECKING:
    from lmcache.v1.distributed.internal_api import (
        L1MemoryDesc,
    )
    from lmcache.v1.distributed.l2_adapters.base import (
        L2AdapterInterface,
    )
    from lmcache.v1.distributed.l2_adapters.config import (
        L2AdapterConfigBase,
    )

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# Type alias for factory callables:
#   (config, l1_memory_desc) -> L2AdapterInterface
L2AdapterFactory = Callable[
    ["L2AdapterConfigBase", "Optional[L1MemoryDesc]"],
    "L2AdapterInterface",
]

# -----------------------------------------------------------------
# Registry: adapter type name -> factory callable
# -----------------------------------------------------------------

_L2_ADAPTER_FACTORY_REGISTRY: dict[str, L2AdapterFactory] = {}

# -----------------------------------------------------------------
# Pending modules: fully-qualified module paths that have
# been discovered (e.g. via pkgutil) but not yet imported.
# When a type name is not found in the eager registry we
# import these one-by-one until the name appears.
# -----------------------------------------------------------------

_PENDING_MODULES: list[str] = []

# -----------------------------------------------------------------
# Diagnostics only: module path -> rendered "ImportError text +
# install hint".  Never read for control flow.  Bulk enumeration
# drains _PENDING_MODULES, so the reason must outlive it; the note
# is attached to the raised exception (see
# unavailable_dependency_note), not logged at WARNING.
# -----------------------------------------------------------------

_SKIPPED_IMPORTS: dict[str, str] = {}

# Cache of AST-extracted literal type names per module.  Only the
# failure path consults it, so enumeration stays cheap.
_DECLARED_TYPES_CACHE: dict[str, tuple[str, ...]] = {}

# Import root -> distribution, verified against requirements/common.txt
# (aiofiles, awscrt, google-api-core, google-cloud-bigtable are core).
_CORE_DEP_ROOTS = {
    "aiofiles": "aiofiles",
    "awscrt": "awscrt",
    # "google" is a namespace package, not a distribution name.
    "google": "google-cloud-bigtable",
}

# Import root -> optional extra that really exists (requirements/nixl.txt).
_EXTRA_ROOTS = {"nixl": "lmcache[nixl]"}


def _classify_and_hint(exc: ImportError) -> str:
    """Repo-facts install hint; "" when not a missing third-party package."""
    name = getattr(exc, "name", None)
    if not name:
        # Explicitly raised ImportError: there is no missing module to name.
        return ""
    root = name.split(".")[0]
    if root == "lmcache":
        # First-party compiled extension: pip cannot provide it.
        return (
            " LMCache native extension is missing; rebuild/reinstall LMCache"
            " (e.g. pip install -e .)."
        )
    if not isinstance(exc, ModuleNotFoundError) or root in sys.modules:
        # Circular import, ABI mismatch or too-old version of an already
        # imported package: not a missing distribution, so suggest nothing.
        return ""
    if root in _CORE_DEP_ROOTS:
        dist = _CORE_DEP_ROOTS[root]
        if root == "google":
            return (
                " google-cloud-bigtable / google-api-core are core LMCache"
                " requirements; your install is incomplete -- reinstall"
                " LMCache."
            )
        return (
            " %s is a core LMCache requirement; reinstall LMCache or run:"
            " pip install %s." % (dist, dist)
        )
    if root in _EXTRA_ROOTS:
        return " Install the optional extra: pip install %s." % _EXTRA_ROOTS[root]
    # Unknown root: never guess a pip target or an extra that may not exist.
    return " Install the distribution providing %r." % name


def _record_skip(mod_path: str, exc: ImportError) -> None:
    """Remember why *mod_path* could not be imported (diagnostics only)."""
    _SKIPPED_IMPORTS[mod_path] = "%s.%s" % (exc, _classify_and_hint(exc))


def _declared_types(mod_path: str) -> tuple[str, ...]:
    """Literal type names a module registers, via AST (never imports it).

    Returns () when the source is unknowable (no .py origin, unreadable or
    unparsable): such a module must not contribute a note, so a typo is never
    reported as a missing dependency.
    """
    if mod_path in _DECLARED_TYPES_CACHE:
        return _DECLARED_TYPES_CACHE[mod_path]
    names: list[str] = []
    try:
        # The parent package is already imported; this does not import the
        # failing module itself.
        spec = importlib.util.find_spec(mod_path)
        if spec and spec.origin and spec.origin.endswith(".py"):
            tree = ast.parse(pathlib.Path(spec.origin).read_text())
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id
                    in ("register_l2_adapter_type", "register_l2_adapter_factory")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    names.append(node.args[0].value)
    except (OSError, SyntaxError, ValueError, ImportError, AttributeError):
        names = []
    result = tuple(dict.fromkeys(names))
    _DECLARED_TYPES_CACHE[mod_path] = result
    return result


def unavailable_dependency_note(name: str) -> str:
    """Soft, factual note iff a skipped module declares *name*; else "".

    Pure diagnostics: no logging, no control-flow effect.  Appended to the
    raised exception message by config.py / ensure_adapter_loaded so the real
    cause is visible on every CLI path regardless of log level.  Never claims
    the name is valid: a typo, an unknown or non-str name, or an unknowable
    module source all yield "".
    """
    if not isinstance(name, str):
        return ""
    # Snapshot the keys: another thread may record a skip while we format.
    mods = sorted(m for m in list(_SKIPPED_IMPORTS) if name in _declared_types(m))
    if not mods:
        return ""
    detail = "; ".join(
        "%s: %s" % (m.rsplit(".", 1)[-1], _SKIPPED_IMPORTS[m]) for m in mods
    )
    return (
        " Note: L2 adapter type %r is provided by %s, which failed to import"
        " (%s). Fix the dependency and restart the process."
        % (name, ", ".join(m.rsplit(".", 1)[-1] for m in mods), detail)
    )


def register_l2_adapter_factory(
    name: str,
    factory: L2AdapterFactory,
) -> None:
    """Register an adapter factory for the given type
    name.

    Each adapter module should call this at import time
    **after** its config class has been registered via
    ``register_l2_adapter_type``.

    Args:
        name: Adapter type name (must match the name used
            in ``register_l2_adapter_type``).
        factory: ``(config, l1_memory_desc)``
            -> ``L2AdapterInterface``.
    """
    if name in _L2_ADAPTER_FACTORY_REGISTRY:
        raise ValueError("L2 adapter factory already registered: %s" % name)
    _L2_ADAPTER_FACTORY_REGISTRY[name] = factory


def add_pending_module(module_path: str) -> None:
    """Register a module path for deferred import.

    The module will only be imported when a type name
    lookup misses the eager registry.  Importing the
    module triggers its ``register_l2_adapter_type``
    and ``register_l2_adapter_factory`` calls.

    Args:
        module_path: Fully-qualified module path
            (e.g. ``"lmcache.v1.distributed.
            l2_adapters.fs_l2_adapter"``).
    """
    if module_path not in _PENDING_MODULES:
        _PENDING_MODULES.append(module_path)


def ensure_adapter_loaded(name: str) -> None:
    """Import pending modules until *name* appears in
    the factory registry (or all pending modules have
    been tried).

    Raises:
        ImportError: If a module fails to import due to
            a missing third-party dependency **and** it
            was the last candidate.  When a skipped module
            declares *name*, the message also carries
            :func:`unavailable_dependency_note`.
    """
    if name in _L2_ADAPTER_FACTORY_REGISTRY:
        return

    last_err: ImportError | None = None
    while _PENDING_MODULES:
        mod_path = _PENDING_MODULES.pop(0)
        try:
            importlib.import_module(mod_path)
        except ImportError as exc:
            _record_skip(mod_path, exc)
            logger.debug(
                "Skipping module %s (import failed: %s)",
                mod_path,
                exc,
            )
            last_err = exc
            continue
        # Check if the name is now registered
        if name in _L2_ADAPTER_FACTORY_REGISTRY:
            _SKIPPED_IMPORTS.pop(mod_path, None)
            return

    # If we exhausted all pending modules and still
    # didn't find the name, the last ImportError (if
    # any) might be the root cause.
    if last_err is not None and name not in _L2_ADAPTER_FACTORY_REGISTRY:
        note = unavailable_dependency_note(name)
        if note:
            # Enrich the very same exception object in place: its type,
            # identity, .name/.path and traceback are unchanged.  This
            # raise is the exit shared by both CLI paths when pending
            # modules were not drained yet.  Both args[0] and .msg must
            # be updated: CPython's ImportError.__str__ renders .msg (not
            # args[0]) whenever .name is set, i.e. for the usual
            # ModuleNotFoundError case.
            message = str(last_err) + note
            last_err.args = (message,) + tuple(last_err.args[1:])
            last_err.msg = message
        raise last_err


def load_all_adapters() -> None:
    """Attempt each currently pending adapter module for CLI enumeration.

    Missing dependencies and import-time ``TypeError`` failures are skipped
    quietly (DEBUG) during enumeration -- which also runs for ``--help``,
    where uninstalled optional backends must not warn.  Skips are recorded so
    a later explicit lookup can attach the real cause to the raised exception
    (:func:`unavailable_dependency_note`).  ``TypeError`` modules are left
    pending so explicit loading still raises the original error.  Other
    exceptions propagate.

    Returns:
        None. Successfully imported modules populate the registries.
    """
    for _ in range(len(_PENDING_MODULES)):
        mod_path = _PENDING_MODULES.pop(0)
        try:
            importlib.import_module(mod_path)
        except ImportError as exc:
            _record_skip(mod_path, exc)
            logger.debug(
                "Skipping module %s during bulk load: %s",
                mod_path,
                exc,
            )
        except TypeError:
            logger.debug(
                "Skipping incompatible module %s during bulk load",
                mod_path,
                exc_info=True,
            )
            _PENDING_MODULES.append(mod_path)
        else:
            _SKIPPED_IMPORTS.pop(mod_path, None)


def get_all_registered_names() -> list[str]:
    """Return registered adapter names after attempting pending imports.

    Modules with missing dependencies or import-time ``TypeError`` failures
    are skipped by :func:`load_all_adapters`.

    Returns:
        Sorted adapter type names whose factories have been registered.
    """
    load_all_adapters()
    return sorted(_L2_ADAPTER_FACTORY_REGISTRY)


def create_l2_adapter_from_registry(
    config: "L2AdapterConfigBase",
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> "L2AdapterInterface":
    """Create an L2 adapter using the factory registry.

    Looks up the type name for *config* via the config
    registry, then calls the matching factory.

    Args:
        config: An adapter config instance.
        l1_memory_desc: Optional L1 memory descriptor,
            required by adapters that register L1 memory
            with an external backend (e.g. Nixl).

    Returns:
        A new ``L2AdapterInterface`` instance.

    Raises:
        ValueError: If no factory is registered for this
            config type.
    """
    # Import here to avoid circular dependency
    # First Party
    from lmcache.v1.distributed.l2_adapters.config import (
        get_type_name_for_config,
    )

    name = get_type_name_for_config(config)

    # Trigger lazy import if needed
    ensure_adapter_loaded(name)

    factory = _L2_ADAPTER_FACTORY_REGISTRY.get(name)
    if factory is None:
        raise ValueError(
            "No adapter factory registered for type "
            "%s. Make sure the adapter module is "
            "imported." % name
        )
    return factory(config, l1_memory_desc)

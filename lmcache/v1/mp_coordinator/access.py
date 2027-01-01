# SPDX-License-Identifier: Apache-2.0
"""Who is calling the coordinator, and what that caller may touch.

The fleet key (``--api-key-file``) is one credential for the whole control
plane. A controller can accept more keys by implementing
:class:`AccessProvider`: the authentication middleware asks it about any key
that is not a fleet key, and routes that act on a ``cache_salt`` ask it whether
the caller may use that salt. With no such controller, :class:`DefaultAccess`
keeps the fleet-key-only behaviour.

Every HTTP request carries exactly one :class:`Caller` on
``request.state.caller``, set by the middleware. Routes never read keys or
headers; they call :func:`current_caller`, :func:`require_admin`,
:func:`require_salt_access` or :func:`require_all_salt_access`.
"""

# Standard
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable
import re

# Third Party
from fastapi import HTTPException, Request
from starlette.routing import compile_path


def _access_provider(request: Request) -> "AccessProvider":
    """Return the app's access provider, set by ``create_app``.

    Args:
        request: The incoming request.

    Returns:
        The provider on ``app.state.access_provider``.
    """
    return request.app.state.access_provider


def current_caller(request: Request) -> "Caller":
    """Return who the request acts as.

    Args:
        request: A request that passed the coordinator's authentication
            middleware.

    Returns:
        The caller the middleware set.

    Raises:
        AttributeError: If the middleware did not run, which is a wiring
            error; it fails rather than treating the request as the fleet.
    """
    return request.state.caller


def require_admin(request: Request) -> "Caller":
    """Let the request through only if its caller may manage.

    Args:
        request: The incoming request.

    Returns:
        The caller, once allowed.

    Raises:
        HTTPException: 403 if the caller may not manage.
        AttributeError: If the authentication middleware did not run.
    """
    caller = current_caller(request)
    if not _access_provider(request).can_manage(caller):
        raise HTTPException(status_code=403, detail="admin key required")
    return caller


def require_salt_access(request: Request, cache_salts: Iterable[str]) -> "Caller":
    """Let the request through only if its caller may use every salt named.

    Each distinct salt is checked once, in sorted order, so the error names
    the same salt for the same request.

    Args:
        request: The incoming request.
        cache_salts: Every salt the request acts on; repeats are fine.

    Returns:
        The caller, once allowed.

    Raises:
        HTTPException: 403 naming the first salt the caller may not use.
        AttributeError: If the authentication middleware did not run.
    """
    caller = current_caller(request)
    provider = _access_provider(request)
    for cache_salt in sorted(set(cache_salts)):
        if not provider.allows_salt(cache_salt, caller):
            raise HTTPException(
                status_code=403,
                detail=f"cache_salt {cache_salt!r} is not allowed for this key",
            )
    return caller


def require_all_salt_access(request: Request) -> "Caller":
    """Let the request through only if its caller may act on every salt.

    For a request that spans salts it cannot name one by one, such as a
    listing across all of them. It checks :attr:`Caller.is_admin` rather than
    asking the provider, because an admin may act on every salt.

    Args:
        request: The incoming request.

    Returns:
        The caller, once allowed.

    Raises:
        HTTPException: 403 unless the caller is an admin.
        AttributeError: If the authentication middleware did not run.
    """
    caller = current_caller(request)
    if not caller.is_admin:
        raise HTTPException(
            status_code=403, detail="a key allowed on every cache_salt is required"
        )
    return caller


class CallerKind(Enum):
    """Where a caller's credential came from.

    Attributes:
        FLEET: The fleet key, or any caller when fleet authentication is off.
        TENANT: A key the :class:`AccessProvider` recognised.
    """

    FLEET = "fleet"
    TENANT = "tenant"


@dataclass(frozen=True, slots=True)
class Caller:
    """The identity a request acts as.

    Frozen so a route cannot change who the caller is. It holds no key or key
    hash, so it is safe to log.

    Attributes:
        kind: Fleet key or tenant key. An admin tenant key is still
            ``TENANT``: it has a row, a salt of its own and can be revoked.
        tenant_id: The tenant's ID; ``None`` for the fleet.
        cache_salt: The salt the tenant's requests use: its group's, shared
            with the group's other members, or its own. ``None`` for the
            fleet, which has no salt.
        is_admin: Whether the caller may manage tenants and act on every salt.
            Always ``True`` for the fleet. Set by the provider in
            :meth:`AccessProvider.resolve_key`; an admin is never limited to
            some salts, since :func:`require_all_salt_access` lets it through
            without asking the provider.

    Raises:
        ValueError: If a fleet caller has a tenant ID, a salt or no admin
            rights, or a tenant caller lacks a tenant ID or a salt.
    """

    kind: CallerKind
    tenant_id: str | None = None
    cache_salt: str | None = None
    is_admin: bool = False

    def __post_init__(self) -> None:
        """Refuse combinations that would make the kind and fields disagree."""
        if self.kind is CallerKind.FLEET:
            if self.tenant_id is not None or self.cache_salt is not None:
                raise ValueError("a fleet caller has no tenant_id or cache_salt")
            if not self.is_admin:
                raise ValueError("a fleet caller is always an admin")
        elif self.tenant_id is None or self.cache_salt is None:
            raise ValueError("a tenant caller needs a tenant_id and a cache_salt")

    @classmethod
    def fleet(cls) -> "Caller":
        """Build the caller for the fleet key, or for anyone with auth off.

        Returns:
            A ``FLEET`` caller with admin rights and no tenant or salt.
        """
        return cls(CallerKind.FLEET, is_admin=True)

    @property
    def is_fleet(self) -> bool:
        """Whether the caller holds the fleet key (or auth is off)."""
        return self.kind is CallerKind.FLEET


@runtime_checkable
class AccessProvider(Protocol):
    """Accepts keys other than the fleet key and decides what they may do.

    A controller implementing these methods is picked up by discovery, like
    :class:`~lmcache.v1.mp_coordinator.http_routes.HttpRoutes`; at most one
    may exist per coordinator. Every method runs on the event loop for each
    request that needs it, so each must answer from memory without blocking.
    """

    def resolve_key(self, api_key: str) -> Caller | None:
        """Identify the owner of a key that is not a fleet key.

        Args:
            api_key: The token from ``Authorization: Bearer`` or
                ``X-LMCache-API-Key``, as sent.

        Returns:
            The ``TENANT`` caller that owns the key, or ``None`` if no one
            does. The middleware then answers ``401``.
        """
        ...

    def can_manage(self, caller: Caller) -> bool:
        """Decide whether the caller may change tenants or quotas.

        Args:
            caller: The request's caller.

        Returns:
            ``True`` if the change is allowed.
        """
        ...

    def allows_salt(self, cache_salt: str, caller: Caller) -> bool:
        """Decide whether the caller may act on cached KV under a salt.

        Args:
            cache_salt: The salt the request names, the empty one included.
            caller: The request's caller.

        Returns:
            ``True`` if the caller may pin, prefetch, look up, delete or read
            the quota under ``cache_salt``. Always ``True`` for an admin.
        """
        ...

    def tenant_routes(self) -> Collection[tuple[str, str]]:
        """List the routes a ``TENANT`` caller may reach.

        Called once, when the app is built. Matching is exact: a route added
        later stays fleet-only until it is listed here on purpose. A listed
        route still runs its own check (:func:`require_admin`,
        :func:`require_salt_access` or :func:`require_all_salt_access`).

        Returns:
            ``(method, path template)`` pairs in Starlette's path syntax, for
            example ``("GET", "/quota/{cache_salt}")``.
        """
        ...


class DefaultAccess(AccessProvider):
    """The access rules when no controller provides any: fleet key only.

    No key but the fleet key gets past the middleware, so every caller is the
    fleet and may do everything.
    """

    def resolve_key(self, api_key: str) -> Caller | None:
        """Recognise no key.

        Args:
            api_key: Unused.

        Returns:
            ``None``: only the fleet key is accepted.
        """
        return None

    def can_manage(self, caller: Caller) -> bool:
        """Allow admins, which here means the fleet.

        Args:
            caller: The request's caller.

        Returns:
            ``caller.is_admin``.
        """
        return caller.is_admin

    def allows_salt(self, cache_salt: str, caller: Caller) -> bool:
        """Allow every salt: every caller here is the fleet.

        Args:
            cache_salt: Unused.
            caller: Unused.

        Returns:
            ``True``.
        """
        return True

    def tenant_routes(self) -> Collection[tuple[str, str]]:
        """Open no route to tenant callers, since there are none.

        Returns:
            An empty tuple.
        """
        return ()


class TenantRouteTable:
    """The routes a ``TENANT`` caller may reach, compiled once for matching.

    Args:
        routes: ``(method, path template)`` pairs from
            :meth:`AccessProvider.tenant_routes`.

    Raises:
        ValueError: If a path template does not start with ``/``.
    """

    def __init__(self, routes: Iterable[tuple[str, str]]) -> None:
        # Method (upper case) -> compiled path patterns for that method.
        self._patterns: dict[str, list[re.Pattern[str]]] = {}
        for method, path in routes:
            if not path.startswith("/"):
                raise ValueError(f"tenant route path must start with '/': {path!r}")
            pattern, _, _ = compile_path(path)
            self._patterns.setdefault(method.upper(), []).append(pattern)

    def matches(self, method: str, path: str) -> bool:
        """Check whether a request's method and path is a listed route.

        Args:
            method: The request's HTTP method.
            path: The request's path, without the query string.

        Returns:
            ``True`` if a listed route matches the whole path for this method.
        """
        return any(
            pattern.match(path) for pattern in self._patterns.get(method.upper(), ())
        )

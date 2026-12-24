# SPDX-License-Identifier: Apache-2.0
"""HTTP authentication configuration for the mp coordinator.

The coordinator is the fleet-level control plane: its HTTP endpoints register
instances, mutate quotas and pins, inject cache events, and expose the key
directory. When an operator configures an API key, every non-public route must
present it. Shared primitives in :mod:`lmcache.v1.common.security` are reused here so
the coordinator, the MP HTTP frontend, and the request transports accept one
credential set (``--api-key-file`` / ``LMCACHE_API_KEY_FILE`` /
``LMCACHE_API_KEY``) instead of each service growing its own.
"""

# Standard
from collections.abc import Collection, Sequence
from pathlib import Path

# Third Party
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from typing_extensions import Self

# First Party
from lmcache.v1.common.security.api_key import (
    APIKeyVerifier,
    load_api_keys_from_files,
    load_service_api_keys,
)
from lmcache.v1.common.security.bearer import bearer_token
from lmcache.v1.mp_coordinator.access import (
    AccessProvider,
    Caller,
    DefaultAccess,
    TenantRouteTable,
)
from lmcache.v1.server_common.security.http import HTTPBearerAuthenticationMiddleware

# Paths that stay reachable without credentials even when authentication is on.
# ``/healthz`` is the orchestrator liveness probe: it returns only
# ``{"status": "healthy"}`` and must not force probe configuration through the
# fleet key. Everything else, ``/metrics`` included, requires a valid API key:
# the metrics describe fleet placement and reported-byte counts. An operator who
# wants a public metrics endpoint adds it back with ``--public-endpoint``.
PUBLIC_COORDINATOR_PATHS = frozenset({"/healthz"})


class CoordinatorAuthenticationConfig(APIKeyVerifier):
    """API keys accepted by the mp coordinator fleet control plane."""

    def __init__(self, api_keys: Sequence[str] = ()) -> None:
        """Initialize accepted keys and select the first for outbound calls.

        Args:
            api_keys: Keys accepted by the coordinator. The first configured
                key is also used when the coordinator calls MP servers.
        """
        super().__init__(api_keys)
        self._client_api_key = api_keys[0] if api_keys else None

    def client_auth_headers(self) -> dict[str, str]:
        """Build credentials for the coordinator's outbound MP requests.

        Returns:
            Bearer headers using the first configured CLI/environment key, or
            the environment fallback when this config has no keys.
        """
        # First Party
        from lmcache.v1.transport.auth import (
            request_client_auth_headers,
        )

        if self._client_api_key is not None:
            return request_client_auth_headers(api_key=self._client_api_key)
        return request_client_auth_headers()

    @classmethod
    def from_key_files(
        cls, key_files: Sequence[str | Path]
    ) -> "CoordinatorAuthenticationConfig":
        """Load one API key from each command-line key file.

        Args:
            key_files: Paths containing one plaintext API key each.

        Returns:
            Authentication configuration containing the loaded keys.

        Raises:
            OSError: If a key file cannot be read.
            ValueError: If a file is empty or contains more than one line.
        """
        return cls(load_api_keys_from_files(key_files))

    @classmethod
    def from_sources(cls, key_files: Sequence[str | Path]) -> Self:
        """Load API keys from coordinator CLI files and environment variables.

        Args:
            key_files: Key files supplied through the command line.

        Returns:
            Authentication configuration containing every loaded key. An empty
            set leaves authentication disabled, preserving the no-key default.

        Raises:
            OSError: If a key file cannot be read.
            ValueError: If a key file is empty or contains more than one line.
        """
        return cls(load_service_api_keys(key_files))

    def accepts_authorization_header(self, authorization: str | None) -> bool:
        """Validate one HTTP Bearer authorization header.

        Args:
            authorization: Complete ``Authorization`` header value.

        Returns:
            ``True`` when the Bearer token matches a configured key.
        """
        return self.verify_token(bearer_token(authorization))


class CoordinatorAuthenticationMiddleware(HTTPBearerAuthenticationMiddleware):
    """Identify the caller of each request, or refuse it with ``401``.

    Sets a :class:`Caller` on ``request.state.caller``. The fleet key is
    checked first; any other key goes to the :class:`AccessProvider`, and a
    tenant reaches only the routes it lists. See
    ``docs/design/v1/mp_coordinator/tenant_access.md``.
    """

    def __init__(
        self,
        app: ASGIApp,
        public_paths: Collection[str] | None = None,
        access_provider: AccessProvider | None = None,
    ) -> None:
        """Initialize the coordinator authentication adapter.

        Args:
            app: Downstream ASGI application.
            public_paths: Exact paths that stay reachable without credentials.
                ``None`` keeps :data:`PUBLIC_COORDINATOR_PATHS`, so a
                deployment that never sets the option behaves as before; an
                empty collection requires a key on every path, including the
                liveness probe.
            access_provider: Recognises keys other than the fleet key.
                ``None`` uses :class:`DefaultAccess`, which recognises none.

        Raises:
            ValueError: If a tenant route's path does not start with ``/``.
        """
        super().__init__(
            app,
            public_paths=(
                PUBLIC_COORDINATOR_PATHS if public_paths is None else public_paths
            ),
        )
        self._access_provider = access_provider or DefaultAccess()
        self._tenant_routes = TenantRouteTable(self._access_provider.tenant_routes())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Attach the caller to one HTTP request, or answer ``401``."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        caller = self._identify(scope)
        if caller is None:
            response = JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        # Starlette's ``request.state`` reads this dict.
        scope.setdefault("state", {})["caller"] = caller
        await self.app(scope, receive, send)

    def _identify(self, scope: Scope) -> Caller | None:
        """Work out who one HTTP request acts as.

        Args:
            scope: The request's ASGI scope.

        Returns:
            The caller, or ``None`` when the request must get ``401``.
        """
        verifier: APIKeyVerifier = scope["app"].state.http_authentication
        path = scope["path"]
        if path in self.public_paths or path.startswith(self.public_path_prefixes):
            return Caller.fleet()

        headers = Headers(scope=scope)
        api_keys = [
            api_key
            for api_key in (
                bearer_token(headers.get("authorization")),
                headers.get("x-lmcache-api-key"),
            )
            if api_key is not None
        ]
        if verifier.enabled and any(verifier.verify_token(k) for k in api_keys):
            return Caller.fleet()

        for api_key in api_keys:
            tenant = self._access_provider.resolve_key(api_key)
            if tenant is not None:
                if self._tenant_routes.matches(scope["method"], path):
                    return tenant
                return None

        # With no fleet key every route is open; a tenant key was still
        # identified above, so salt checks apply to it.
        return None if verifier.enabled else Caller.fleet()

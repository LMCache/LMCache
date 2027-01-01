# Coordinator access: callers and the AccessProvider hook

Code: [`access.py`](../../../../lmcache/v1/mp_coordinator/access.py),
[`http_auth.py`](../../../../lmcache/v1/mp_coordinator/http_auth.py).

The fleet key (`--api-key-file`) is one credential for the whole control
plane. Some deployments also want per-tenant keys: a key that may use the cache
API on its `cache_salt` and nothing else. Several keys can share a salt, and so
share cached KV, when the registry puts them in one group. LMCache does not
store such keys. It provides a hook, and a controller that keeps a tenant
registry implements it.

## The caller

Every HTTP request carries exactly one `Caller` on `request.state.caller`, set
by the authentication middleware. Routes never read keys or headers.

```python
Caller(CallerKind.FLEET, is_admin=True)                    # fleet key, or auth off
Caller(CallerKind.TENANT, tenant_id="ops", cache_salt="t-77aa…", is_admin=True)
Caller(CallerKind.TENANT, tenant_id="alice", cache_salt="g-9f3c…")
```

`kind` says where the credential came from; `is_admin` says whether it may
manage and act on every salt. An admin tenant key is still `TENANT`: it has a
row, a salt of its own and can be revoked. A separate `ADMIN` kind would give
two ways to say "admin", and some check would test one and forget the other.
`Caller` is frozen and holds no key or hash, so it is safe to log.

## The hook

A controller that implements `AccessProvider` is picked up by discovery, like
`HttpRoutes`. At most one may exist; `create_app` refuses two, since they could
answer the same key two ways. With none, `DefaultAccess` keeps today's
behaviour: only the fleet key gets in, and every caller may use every salt.

| Method | Asked by | Question |
| --- | --- | --- |
| `resolve_key(api_key)` | middleware, for a key that is not a fleet key | Whose key is this? `None` → `401`. |
| `tenant_routes()` | middleware, once at startup | Which `(method, path template)` routes may a tenant reach? |
| `allows_salt(cache_salt, caller)` | `require_salt_access` | May this caller act on this salt? |
| `can_manage(caller)` | `require_admin` | May this caller change tenants or quotas? |

Each runs on the event loop for every request that needs it, so each answers
from memory without blocking. An admin may act on every salt: `allows_salt`
must allow it every salt, and `require_all_salt_access` checks `is_admin` without
asking the provider. Admins limited to some salts would need a new method
here, added when a provider needs them.

**A provider that fails to start stops the coordinator.** Any other controller
whose `run()` raises is logged and skipped, but the middleware would still ask
the provider about every key, from a registry it may never have loaded. A
provider that finds its saved state unusable raises in `run()` for this
reason, rather than serving an empty registry.

## The middleware

```mermaid
flowchart TD
    R[HTTP request] --> P{public path?}
    P -- yes --> F[Caller.fleet]
    P -- no --> K{an API key matches a fleet key?}
    K -- yes --> F
    K -- no --> T{resolve_key gives a caller?}
    T -- yes --> M{method + path in tenant_routes?}
    M -- yes --> C[tenant Caller]
    M -- no --> U[401]
    T -- no --> A{fleet auth on?}
    A -- yes --> U
    A -- no --> F
```

Keys come from `Authorization: Bearer` and `X-LMCache-API-Key`, as for the
fleet key. The fleet key is checked first, so fleet requests never reach the
provider.

**Exact routes, not prefixes.** `tenant_routes` is matched with Starlette's own
`compile_path`, so `GET /quota/{cache_salt}` matches `/quota/t-77aa` and nothing
longer. With a prefix such as `/cache/`, a route added later would be open to
tenants at once, and if its author forgot the salt check, any tenant could use
it on any salt. With an exact list a new route is fleet-only until someone
lists it on purpose.

**A tenant on any other path gets `401`**, the same answer as an unknown key,
so `/instances`, `/events`, `/status` and `/metrics` stay fleet-only.

**Fleet auth off.** Every route is open, as before; a caller with no key, or an
unknown one, is the fleet. A tenant key that is presented anyway is still
identified, so the provider can answer "which tenant is this key", and the
salt checks below still apply to it. Startup logs a warning when a provider is
loaded without a fleet key.

## Route checks

A route that acts on a salt calls one helper before doing anything:

```python
@router.post("/directory/lookup")
async def lookup_placements(body: DirectoryLookupRequest, request: Request):
    require_salt_access(request, body.cache_salts())   # 403 naming the salt
    ...
```

| Helper | Refuses with |
| --- | --- |
| `current_caller(request)` | — (returns the caller) |
| `require_salt_access(request, salts)` | `403` naming the first salt, in sorted order, that `allows_salt` refuses |
| `require_admin(request)` | `403 admin key required` when `can_manage` refuses |
| `require_all_salt_access(request)` | `403` unless the caller is an admin, for requests that span every salt |

Every in-tree route that acts on a salt checks it, so a provider can list any
of them for tenants without opening another tenant's salt:

| Route | Check |
| --- | --- |
| `POST /cache/prefetches`, `POST /directory/lookup`, `POST`/`DELETE /cache/pins`, `POST /cache/delete` | `require_salt_access` on the request's salts: the keys' own in the keys form, `cache_salt` in the tokens form |
| `POST /directory/blend-lookup`, `GET /quota/{cache_salt}` | `require_salt_access` on the one salt named |
| `GET /cache/pins` | `require_salt_access` on `?cache_salt=`; with none, `require_all_salt_access` |
| `GET /quota`, `GET /directory/keys` | `require_all_salt_access`: they list every salt's usage or keys |
| `PUT`/`DELETE /quota/{cache_salt}`, `PUT /quota/config` | `require_admin`: a quota is the operator's limit on a tenant, so a tenant may read its own but not set it |
| `GET /cache/prefetches/{instance_id}/{request_id}` | `require_salt_access` on the salts the prefetch was submitted with, while the coordinator tracks it; otherwise none, and the server answers |

The prefetch poll is checked because the first poll that sees a prefetch
completed consumes it on the server: another tenant polling it would take the
result from its owner. A prefetch the coordinator no longer tracks, after a
restart or once forgotten as abandoned, is not checked: refusing it would leave
its owner unable to collect it, and its `request_id` is a random id the server
gave only to whoever submitted it. Under `DefaultAccess` every caller is the
fleet and every salt is allowed, so these checks change nothing for a
coordinator without a provider.

Routes a provider brings itself (for example `/tenants`, or the quota and pin
endpoints of an out-of-tree eviction controller that replaces the in-tree one)
call the same helpers.

## Interface

New in `lmcache/v1/mp_coordinator/access.py`:

```python
class CallerKind(Enum): FLEET, TENANT
@dataclass(frozen=True, slots=True)
class Caller:
    kind: CallerKind
    tenant_id: str | None = None
    cache_salt: str | None = None
    is_admin: bool = False
    @classmethod
    def fleet(cls) -> Caller
    @property
    def is_fleet(self) -> bool

@runtime_checkable
class AccessProvider(Protocol):
    def resolve_key(self, api_key: str) -> Caller | None
    def can_manage(self, caller: Caller) -> bool
    def allows_salt(self, cache_salt: str, caller: Caller) -> bool
    def tenant_routes(self) -> Collection[tuple[str, str]]

class DefaultAccess(AccessProvider)          # no provider: fleet key only
class TenantRouteTable:
    def __init__(self, routes: Iterable[tuple[str, str]]) -> None
    def matches(self, method: str, path: str) -> bool

def current_caller(request: Request) -> Caller
def require_admin(request: Request) -> Caller
def require_salt_access(request: Request, cache_salts: Iterable[str]) -> Caller
def require_all_salt_access(request: Request) -> Caller
```

Changed elsewhere:

| Where | Change | Why |
| --- | --- | --- |
| `CoordinatorAuthenticationMiddleware.__init__` (`http_auth.py`) | new `access_provider: AccessProvider \| None = None`; `None` means `DefaultAccess` | the middleware asks the provider about keys that are not fleet keys. The default keeps existing callers that build the middleware without a provider working |
| `PrefetchManager.submit_prefetch` | new required `cache_salts: frozenset[str]` | the manager remembers whose prefetch it is, for the status poll check |
| `PrefetchManager.submitted_salts(instance_id, request_id)` | new, returns `frozenset[str] \| None` | the status route reads those salts; `None` when the prefetch is not tracked |
| `DirectoryLookupRequest.cache_salts()`, `KeysOrTokensRequest.cache_salts()` (`schemas.py`) | new, return `set[str]` | one place that knows which salts a request names, in either the keys or the tokens form |
| `create_app` (`app.py`) | no signature change. It finds the provider, refuses two, stops startup if the provider's `run()` raises, and sets `app.state.access_provider` | discovery, as for `HttpRoutes` |

Under `DefaultAccess` none of these changes what a coordinator without a
provider accepts or refuses.

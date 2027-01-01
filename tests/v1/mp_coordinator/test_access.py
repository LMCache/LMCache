# SPDX-License-Identifier: Apache-2.0
"""Tests for tenant access hooks on the coordinator.

A controller that implements ``AccessProvider`` lets keys other than the fleet
key through the authentication middleware, and decides which salts they may
use. Each test drops a fake provider into the controller package and drives
the real app, so the middleware, ``create_app`` wiring and route checks are
exercised together.
"""

# Standard
from collections.abc import Iterator
import sys

# Third Party
from fastapi.testclient import TestClient
import httpx
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_coordinator import app as app_module
from lmcache.v1.mp_coordinator import controllers as controllers_package
from lmcache.v1.mp_coordinator.access import (
    Caller,
    CallerKind,
    DefaultAccess,
    TenantRouteTable,
)
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.http_auth import CoordinatorAuthenticationConfig

FLEET_KEY = "fleet-key"
ALICE_KEY = "alice-key"
ADMIN_KEY = "admin-key"
BOB_KEY = "bob-key"
ALICE_SALT = "t-alice"

_PROVIDER = '''
# SPDX-License-Identifier: Apache-2.0
"""A fake tenant provider: two keys, a who-am-I route and an admin route."""

from contextlib import asynccontextmanager

from fastapi import APIRouter, Request

from lmcache.v1.mp_coordinator.access import (
    Caller,
    CallerKind,
    current_caller,
    require_admin,
)
from lmcache.v1.mp_coordinator.controllers.base import Controller

CALLERS = {
    "alice-key": Caller(CallerKind.TENANT, tenant_id="alice", cache_salt="t-alice"),
    "bob-key": Caller(CallerKind.TENANT, tenant_id="bob", cache_salt="t-bob"),
    "admin-key": Caller(
        CallerKind.TENANT, tenant_id="ops", cache_salt="t-ops", is_admin=True
    ),
}


class FakeTenantsController(Controller):
    def resolve_key(self, api_key):
        return CALLERS.get(api_key)

    def can_manage(self, caller):
        return caller.is_admin

    def allows_salt(self, cache_salt, caller):
        return caller.is_admin or cache_salt == caller.cache_salt

    def tenant_routes(self):
        return (
            ("GET", "/whoami"),
            ("GET", "/manage/{tenant_id}"),
            ("POST", "/cache/prefetches"),
            ("GET", "/cache/prefetches/{instance_id}/{request_id}"),
            ("POST", "/directory/lookup"),
            ("POST", "/directory/blend-lookup"),
            ("GET", "/directory/keys"),
            ("POST", "/cache/pins"),
            ("DELETE", "/cache/pins"),
            ("GET", "/cache/pins"),
            ("POST", "/cache/delete"),
            ("GET", "/quota"),
            ("PUT", "/quota/config"),
            ("GET", "/quota/{cache_salt}"),
            ("PUT", "/quota/{cache_salt}"),
            ("DELETE", "/quota/{cache_salt}"),
        )

    def get_routers(self):
        router = APIRouter()

        @router.get("/whoami")
        async def whoami(request: Request) -> dict:
            caller = current_caller(request)
            return {"kind": caller.kind.value, "tenant_id": caller.tenant_id}

        @router.get("/manage/{tenant_id}")
        async def manage(tenant_id: str, request: Request) -> dict:
            require_admin(request)
            return {"managed": tenant_id}

        return (router,)
'''

_SECOND_PROVIDER = _PROVIDER.replace("FakeTenantsController", "OtherTenantsController")

_FAILING_PROVIDER = _PROVIDER.replace(
    "class FakeTenantsController(Controller):",
    """class FakeTenantsController(Controller):
    @asynccontextmanager
    async def run(self, runtime):
        raise RuntimeError("registry did not load")
        yield
""",
)


def _config() -> MPCoordinatorConfig:
    return MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)


def _fleet_auth() -> CoordinatorAuthenticationConfig:
    return CoordinatorAuthenticationConfig([FLEET_KEY])


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _prefetch_tokens(cache_salt: str) -> dict[str, object]:
    return {
        "instance_id": "nobody",
        "token_ids": list(range(8)),
        "model_name": "m",
        "world_size": 1,
        "cache_salt": cache_salt,
    }


def _key(cache_salt: str) -> dict[str, object]:
    return {
        "chunk_hash_hex": "ab" * 8,
        "model_name": "m",
        "kv_rank": ObjectKey.ComputeKVRank(
            world_size=1, global_rank=0, local_world_size=1, local_rank=0
        ),
        "cache_salt": cache_salt,
    }


def _mock_mp_server() -> httpx.AsyncClient:
    """An outbound client standing in for MP server ``mp-1``: it accepts a
    prefetch as ``abc`` and reports it pending."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                202, json={"request_id": "abc", "chunks": 1, "status": "submitted"}
            )
        if request.url.path == "/cache/prefetches/abc":
            return httpx.Response(200, json={"status": "pending"})
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _register_mock_mp_server(client: TestClient) -> None:
    """Register MP server ``mp-1`` and route outbound calls to the mock."""
    client.post(
        "/instances",
        headers=_bearer(FLEET_KEY),
        json={"instance_id": "mp-1", "ip": "127.0.0.1", "http_port": 8080},
    )
    client.app.state.outbound_client = _mock_mp_server()


def _drop_in(tmp_path, monkeypatch, name: str, source: str) -> None:
    """Add a controller module to the package for one test."""
    (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    controllers_package.__path__.append(str(tmp_path))


@pytest.fixture
def provider(tmp_path, monkeypatch) -> Iterator[None]:
    """Make the fake tenant provider part of the coordinator for one test."""
    _drop_in(tmp_path, monkeypatch, "fake_tenants", _PROVIDER)
    try:
        yield
    finally:
        controllers_package.__path__.remove(str(tmp_path))
        sys.modules.pop(f"{controllers_package.__name__}.fake_tenants", None)


@pytest.fixture
def client(provider) -> Iterator[TestClient]:
    """The real app with fleet auth on and the fake provider loaded."""
    with TestClient(create_app(_config(), http_authentication=_fleet_auth())) as c:
        yield c


# -- Caller -------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": CallerKind.FLEET, "tenant_id": "alice", "is_admin": True},
        {"kind": CallerKind.FLEET, "cache_salt": ALICE_SALT, "is_admin": True},
        {"kind": CallerKind.FLEET},
        {"kind": CallerKind.TENANT, "tenant_id": "alice"},
        {"kind": CallerKind.TENANT, "cache_salt": ALICE_SALT},
    ],
)
def test_a_caller_whose_kind_and_fields_disagree_is_refused(kwargs) -> None:
    """Routes trust ``kind`` and ``is_admin`` without re-checking them, so a
    fleet caller with a tenant's salt, or a tenant with none, must not exist."""
    with pytest.raises(ValueError):
        Caller(**kwargs)


# -- Route table --------------------------------------------------------------


def test_tenant_routes_match_whole_paths_and_methods_only() -> None:
    """An exact list fails closed: a longer path, a prefix or another method
    stays fleet-only until someone lists it on purpose."""
    table = TenantRouteTable([("GET", "/quota/{cache_salt}"), ("post", "/cache/pins")])

    assert table.matches("GET", "/quota/t-alice")
    assert table.matches("POST", "/cache/pins")
    assert not table.matches("GET", "/quota")
    assert not table.matches("GET", "/quota/t-alice/extra")
    assert not table.matches("PUT", "/quota/t-alice")
    assert not table.matches("POST", "/cache/pins/extra")


def test_a_tenant_route_without_a_leading_slash_is_refused() -> None:
    """A relative template can never match a request path, so a typo in a
    provider would silently lock its tenants out."""
    with pytest.raises(ValueError):
        TenantRouteTable([("GET", "quota")])


# -- Without a provider --------------------------------------------------------


def test_without_a_provider_only_the_fleet_key_works() -> None:
    """Coordinators that load no tenant controller behave exactly as before."""
    app = create_app(_config(), http_authentication=_fleet_auth())
    with TestClient(app) as c:
        assert isinstance(app.state.access_provider, DefaultAccess)
        assert c.get("/instances", headers=_bearer(FLEET_KEY)).status_code == 200
        assert c.get("/instances", headers=_bearer(ALICE_KEY)).status_code == 401


def test_without_a_provider_or_a_fleet_key_routes_stay_open() -> None:
    """The salt check on cache routes must not close a coordinator that had
    no authentication: every caller there is the fleet."""
    with TestClient(create_app(_config())) as c:
        response = c.post("/directory/lookup", json={"keys": [_key("any")]})

    assert response.status_code == 200


# -- Middleware, fleet auth on --------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (_bearer(FLEET_KEY), {"kind": "fleet", "tenant_id": None}),
        (_bearer(ALICE_KEY), {"kind": "tenant", "tenant_id": "alice"}),
        ({"X-LMCache-API-Key": ALICE_KEY}, {"kind": "tenant", "tenant_id": "alice"}),
    ],
)
def test_a_route_sees_who_is_calling(client, headers, expected) -> None:
    """Fleet and tenant keys, in either header the fleet key accepts, reach
    the route as the right caller."""
    response = client.get("/whoami", headers=headers)

    assert response.status_code == 200
    assert response.json() == expected


@pytest.mark.parametrize(
    ("method", "path", "headers"),
    [
        ("GET", "/whoami", {}),
        ("GET", "/whoami", _bearer("nobody-has-this-key")),
        ("GET", "/whoami", {"Authorization": f"Basic {ALICE_KEY}"}),
        ("GET", "/instances", _bearer(ALICE_KEY)),
        ("GET", "/instances", _bearer(ADMIN_KEY)),
        ("POST", "/whoami", _bearer(ALICE_KEY)),
    ],
)
def test_unknown_keys_and_unlisted_routes_get_401(
    client, method, path, headers
) -> None:
    """A tenant key, admin or not, only reaches the provider's routes;
    everywhere else it is answered like a missing key."""
    response = client.request(method, path, headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key"}


def test_the_public_liveness_probe_needs_no_key(client) -> None:
    """Loading a provider must not put ``/healthz`` behind a key."""
    assert client.get("/healthz").status_code == 200


@pytest.mark.parametrize(
    ("key", "status"), [(FLEET_KEY, 200), (ADMIN_KEY, 200), (ALICE_KEY, 403)]
)
def test_only_admins_pass_require_admin(client, key, status) -> None:
    """A listed route still runs its own check: a tenant key gets through
    the middleware and is refused by the route."""
    response = client.get("/manage/bob", headers=_bearer(key))

    assert response.status_code == status


# -- Salt checks on cache routes ---------------------------------------------------


@pytest.mark.parametrize("path", ["/cache/prefetches", "/directory/lookup"])
@pytest.mark.parametrize("cache_salt", ["t-bob", ""])
def test_a_tenant_key_is_refused_another_salt(client, path, cache_salt) -> None:
    """The empty salt is someone else's too; the error names the salt so the
    caller can see what it asked for."""
    response = client.post(
        path, headers=_bearer(ALICE_KEY), json=_prefetch_tokens(cache_salt)
    )

    assert response.status_code == 403
    assert repr(cache_salt) in response.json()["detail"]


@pytest.mark.parametrize(
    ("path", "cache_salts"),
    [
        # Prefetch keys must share one salt (422 otherwise).
        ("/cache/prefetches", ["t-bob"]),
        ("/directory/lookup", [ALICE_SALT, "t-bob"]),
    ],
)
def test_a_foreign_salt_in_the_keys_form_is_refused(client, path, cache_salts) -> None:
    """In the keys form the salts come from the keys themselves, and one that
    is not the caller's stops the request before anything runs."""
    body = {"instance_id": "nobody", "keys": [_key(salt) for salt in cache_salts]}

    response = client.post(path, headers=_bearer(ALICE_KEY), json=body)

    assert response.status_code == 403
    assert "'t-bob'" in response.json()["detail"]


def test_a_tenant_key_looks_up_its_own_salt(client) -> None:
    """Its own salt passes the check and the route answers as usual."""
    response = client.post(
        "/directory/lookup",
        headers=_bearer(ALICE_KEY),
        json={"keys": [_key(ALICE_SALT)]},
    )

    assert response.status_code == 200


@pytest.mark.parametrize("key", [ALICE_KEY, ADMIN_KEY, FLEET_KEY])
def test_a_prefetch_on_an_allowed_salt_reaches_the_route(client, key) -> None:
    """Passing the salt check hands over to the route itself, which then
    reports the unknown instance."""
    response = client.post(
        "/cache/prefetches", headers=_bearer(key), json=_prefetch_tokens(ALICE_SALT)
    )

    assert response.status_code == 404


@pytest.mark.parametrize("key", [ADMIN_KEY, FLEET_KEY])
def test_admins_use_any_salt(client, key) -> None:
    """The fleet key and admin tenant keys act on every tenant's salt."""
    response = client.post(
        "/directory/lookup", headers=_bearer(key), json={"keys": [_key("t-bob")]}
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        (
            "POST",
            "/directory/blend-lookup",
            {"tokens_b64": "", "model_name": "m", "cache_salt": "t-bob"},
        ),
        ("POST", "/cache/pins", _prefetch_tokens("t-bob")),
        ("DELETE", "/cache/pins", _prefetch_tokens("t-bob")),
        ("POST", "/cache/delete", _prefetch_tokens("t-bob")),
        ("GET", "/quota/t-bob", None),
        ("GET", "/cache/pins?cache_salt=t-bob", None),
    ],
)
def test_every_salt_route_refuses_a_tenant_another_salt(
    client, method, path, body
) -> None:
    """Each route that acts on a named salt checks it, so listing the route
    for tenants never opens another tenant's salt."""
    response = client.request(method, path, headers=_bearer(ALICE_KEY), json=body)

    assert response.status_code == 403
    assert "'t-bob'" in response.json()["detail"]


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/cache/pins", _prefetch_tokens(ALICE_SALT)),
        ("DELETE", "/cache/pins", _prefetch_tokens(ALICE_SALT)),
        ("GET", f"/quota/{ALICE_SALT}", None),
        ("GET", f"/cache/pins?cache_salt={ALICE_SALT}", None),
    ],
)
def test_a_tenant_uses_salt_routes_on_its_own_salt(client, method, path, body) -> None:
    """Its own salt passes, and the route answers as usual."""
    response = client.request(method, path, headers=_bearer(ALICE_KEY), json=body)

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("PUT", f"/quota/{ALICE_SALT}", {"limit_gb": 1.0}),
        ("DELETE", f"/quota/{ALICE_SALT}", None),
        ("PUT", "/quota/config", {"default_limit_gb": 1.0}),
    ],
)
@pytest.mark.parametrize(("key", "status"), [(ALICE_KEY, 403), (ADMIN_KEY, 200)])
def test_only_admins_change_quotas(client, method, path, body, key, status) -> None:
    """A tenant may read its quota but not set it, its own included: the
    quota is the operator's limit on that tenant."""
    response = client.request(method, path, headers=_bearer(key), json=body)

    assert response.status_code == status, response.text


@pytest.mark.parametrize("path", ["/quota", "/cache/pins", "/directory/keys"])
@pytest.mark.parametrize(("key", "status"), [(ALICE_KEY, 403), (ADMIN_KEY, 200)])
def test_only_admins_list_every_salt(client, path, key, status) -> None:
    """A listing across every salt would show other tenants' salts, usage
    and keys, so a tenant key must name its own salt or not list."""
    response = client.get(path, headers=_bearer(key))

    assert response.status_code == status, response.text


def test_a_prefetch_is_polled_only_with_a_key_allowed_its_salt(client) -> None:
    """The first poll that sees a prefetch completed consumes it, so another
    tenant polling it would take the result from its owner."""
    _register_mock_mp_server(client)
    body = {**_prefetch_tokens(ALICE_SALT), "instance_id": "mp-1"}
    submitted = client.post("/cache/prefetches", headers=_bearer(ALICE_KEY), json=body)
    assert submitted.json()["request_id"] == "abc"

    def poll(key: str) -> int:
        return client.get(
            "/cache/prefetches/mp-1/abc", headers=_bearer(key)
        ).status_code

    assert poll(BOB_KEY) == 403
    assert poll(ALICE_KEY) == 200
    assert poll(ADMIN_KEY) == 200
    assert poll(FLEET_KEY) == 200


@pytest.mark.parametrize("key", [ALICE_KEY, ADMIN_KEY])
@pytest.mark.parametrize(("request_id", "status"), [("abc", 200), ("gone", 404)])
def test_a_prefetch_the_coordinator_is_not_tracking_is_left_to_the_server(
    client, key, request_id, status
) -> None:
    """After a restart, or once a long prefetch is forgotten as abandoned, the
    coordinator no longer knows whose it is. Its owner must still be able to
    poll it, so the server answers: only the submitter was given the id."""
    _register_mock_mp_server(client)

    response = client.get(f"/cache/prefetches/mp-1/{request_id}", headers=_bearer(key))

    assert response.status_code == status, response.text


# -- Fleet auth off ---------------------------------------------------------------


def test_with_a_provider_and_no_fleet_key_routes_are_open_and_it_warns(
    provider, monkeypatch
) -> None:
    """Without a fleet key the coordinator is open, as it always was; the
    provider still identifies its own keys, and startup says routes are
    unprotected."""
    warnings: list[str] = []
    # The module logger does not propagate (see ``lmcache.v1.common.logging``), so
    # record the call instead of relying on root-handler capture.
    monkeypatch.setattr(
        app_module.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    app = create_app(_config())
    with TestClient(app) as c:
        anonymous = c.get("/whoami")
        alice = c.get("/whoami", headers=_bearer(ALICE_KEY))
        foreign = c.post(
            "/directory/lookup",
            headers=_bearer(ALICE_KEY),
            json={"keys": [_key("t-bob")]},
        )

    assert anonymous.json() == {"kind": "fleet", "tenant_id": None}
    assert alice.json() == {"kind": "tenant", "tenant_id": "alice"}
    assert foreign.status_code == 403
    assert any("without a fleet key" in w for w in warnings)


# -- Wiring ------------------------------------------------------------------------


def test_two_providers_are_refused(provider, tmp_path, monkeypatch) -> None:
    """Two providers could answer the same key two ways, so startup stops."""
    other = tmp_path / "other"
    other.mkdir()
    _drop_in(other, monkeypatch, "other_tenants", _SECOND_PROVIDER)
    try:
        with pytest.raises(RuntimeError, match="only one AccessProvider"):
            create_app(_config(), http_authentication=_fleet_auth())
    finally:
        controllers_package.__path__.remove(str(other))
        sys.modules.pop(f"{controllers_package.__name__}.other_tenants", None)


def test_startup_stops_when_the_provider_cannot_start(tmp_path, monkeypatch) -> None:
    """Other controllers that fail are skipped, but the middleware would keep
    asking a provider that never started about every key, so the coordinator
    refuses to come up."""
    _drop_in(tmp_path, monkeypatch, "fake_tenants", _FAILING_PROVIDER)
    try:
        app = create_app(_config(), http_authentication=_fleet_auth())
        with pytest.raises(RuntimeError, match="registry did not load"):
            with TestClient(app):
                pass
    finally:
        controllers_package.__path__.remove(str(tmp_path))
        sys.modules.pop(f"{controllers_package.__name__}.fake_tenants", None)

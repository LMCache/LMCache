# SPDX-License-Identifier: Apache-2.0
"""Verify selected-row management through the real frontend HTTP API and DOM."""

# Standard
from collections.abc import Iterator
from copy import deepcopy
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

# Third Party
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.lmcache_frontend import app as frontend

if TYPE_CHECKING:
    # Third Party
    from playwright.sync_api import Route


@pytest.fixture
def management_client() -> Iterator[TestClient]:
    """Provide an authenticated API with a proxy and two same-named children.

    Yields:
        A client whose registry is isolated from other frontend tests.
    """
    frontend.target_nodes.clear()
    try:
        with TestClient(
            frontend.create_app(frontend.APIKeyVerifier(["test-key"])),
            headers={"Authorization": "Bearer test-key"},
        ) as client:
            for name, host in (
                ("parent one", "one.local"),
                ("shared", "proxy.local"),
                ("parent two", "two.local"),
            ):
                assert (
                    client.post(
                        "/api/proxies", json={"name": name, "host": host, "port": 8000}
                    ).status_code
                    == 200
                )
            for parent, host in (
                ("parent one", "child-one.local"),
                ("parent two", "child-two.local"),
            ):
                assert (
                    client.post(
                        f"/api/proxies/{parent}/nodes",
                        json={"name": "shared", "host": host, "port": 8085},
                    ).status_code
                    == 200
                )
            yield client
    finally:
        frontend.target_nodes.clear()


@pytest.mark.parametrize("parent", [None, "parent one", "parent two"])
@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_scoped_action_changes_only_selected_row(
    management_client: TestClient, parent: str | None, method: str
) -> None:
    """A scoped mutation must preserve every same-named row outside its scope."""
    before = management_client.get("/api/nodes").json()["nodes"]
    expected = deepcopy(before)
    selected = (
        expected
        if parent is None
        else expected[0 if parent == "parent one" else 2]["children"]
    )
    index = 1 if parent is None else 0
    params = {"is_proxy": str(parent is None).lower()}
    if parent is not None:
        params["proxy_id"] = parent
    if method == "PUT":
        payload = {"name": "renamed", "host": "changed.local", "port": 8086}
        selected[index].update(payload)
        selected[index]["id"] = "proxy_renamed" if parent is None else "node_renamed"
        response = management_client.put(
            "/api/nodes/shared", params=params, json=payload
        )
    else:
        del selected[index]
        response = management_client.delete("/api/nodes/shared", params=params)
    assert response.status_code == 200
    assert management_client.get("/api/nodes").json()["nodes"] == expected


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
@pytest.mark.parametrize(
    ("name", "params", "status"),
    [
        ("shared", {"is_proxy": "false"}, 400),
        ("shared", {"proxy_id": "parent one"}, 400),
        ("shared", {"is_proxy": "true", "proxy_id": "parent one"}, 400),
        ("shared", {"is_proxy": "false", "proxy_id": "missing"}, 404),
        ("parent one", {"is_proxy": "false", "proxy_id": "parent two"}, 404),
        ("missing", {"is_proxy": "true"}, 404),
    ],
)
def test_invalid_scope_never_falls_back_to_a_different_row(
    management_client: TestClient,
    method: str,
    name: str,
    params: dict[str, str],
    status: int,
) -> None:
    """Missing or conflicting identity must fail without changing the registry."""
    before = management_client.get("/api/nodes").json()
    response = management_client.request(
        method,
        f"/api/nodes/{name}",
        params=params,
        json={"name": "changed", "host": "changed.local", "port": 8086},
    )
    assert response.status_code == status
    assert management_client.get("/api/nodes").json() == before


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
@pytest.mark.parametrize("ambiguity", ["child", "parent", "proxy"])
def test_ambiguous_scope_is_rejected_without_mutation(
    management_client: TestClient, method: str, ambiguity: str
) -> None:
    """Legacy-created duplicate names must not select an arbitrary scoped row."""
    payload = {"name": "other", "host": "other.local", "port": 8086}
    create_path = (
        "/api/proxies/parent one/nodes" if ambiguity == "child" else "/api/proxies"
    )
    assert management_client.post(create_path, json=payload).status_code == 200
    payload["name"] = "shared" if ambiguity == "child" else "parent one"
    assert management_client.put("/api/nodes/other", json=payload).status_code == 200
    before = management_client.get("/api/nodes").json()
    response = management_client.request(
        method,
        "/api/nodes/parent one" if ambiguity == "proxy" else "/api/nodes/shared",
        params={"is_proxy": "true"}
        if ambiguity == "proxy"
        else {"is_proxy": "false", "proxy_id": "parent one"},
        json={"name": "changed", "host": "changed.local", "port": 8086},
    )
    assert response.status_code == 409
    assert management_client.get("/api/nodes").json() == before


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_unscoped_callers_keep_proxy_first_behavior(
    management_client: TestClient, method: str
) -> None:
    """Omitting the new selectors preserves the existing mutation contract."""
    response = management_client.request(
        method,
        "/api/nodes/shared",
        json={"name": "shared", "host": "legacy.local", "port": 8001},
    )
    assert response.status_code == 200
    nodes = management_client.get("/api/nodes").json()["nodes"]
    assert nodes[0]["children"][0]["name"] == "shared"
    assert nodes[-1]["children"][0]["name"] == "shared"
    if method == "PUT":
        assert nodes[1]["host"] == "legacy.local"
    else:
        assert [node["name"] for node in nodes] == ["parent one", "parent two"]


@pytest.mark.parametrize("parent", [None, "parent one"])
def test_scoped_rename_rejects_a_sibling_collision(
    management_client: TestClient, parent: str | None
) -> None:
    """A scoped rename cannot make another row in its namespace ambiguous."""
    payload = {"name": "other", "host": "other.local", "port": 8086}
    path = "/api/proxies" if parent is None else f"/api/proxies/{parent}/nodes"
    assert management_client.post(path, json=payload).status_code == 200
    before = management_client.get("/api/nodes").json()
    payload["name"] = "shared"
    params = {"is_proxy": str(parent is None).lower()}
    if parent is not None:
        params["proxy_id"] = parent
    response = management_client.put("/api/nodes/other", params=params, json=payload)
    assert response.status_code == 409
    assert management_client.get("/api/nodes").json() == before


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_scoped_actions_still_require_authentication(
    management_client: TestClient, method: str
) -> None:
    """Identity selectors do not bypass the existing authentication boundary."""
    before = management_client.get("/api/nodes").json()
    response = management_client.request(
        method,
        "/api/nodes/shared?is_proxy=false&proxy_id=parent%20one",
        headers={"Authorization": "Bearer wrong-key"},
        json={"name": "changed", "host": "changed.local", "port": 8086},
    )
    assert response.status_code == 401
    assert management_client.get("/api/nodes").json() == before


def test_browser_actions_mutate_only_the_selected_identity(
    management_client: TestClient,
) -> None:
    """Drive real browser controls through the real authenticated API handlers."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()

            def serve_frontend(route: "Route") -> None:
                """Bridge browser HTTP requests to the in-process frontend app."""
                request = route.request
                url = urlsplit(request.url)
                if url.netloc != "frontend.test":
                    route.fulfill(status=200, body="")
                    return
                response = management_client.request(
                    request.method,
                    url.path + (f"?{url.query}" if url.query else ""),
                    content=request.post_data_buffer,
                    headers={
                        key: value
                        for key, value in request.headers.items()
                        if key in {"authorization", "content-type"}
                    },
                )
                route.fulfill(
                    status=response.status_code,
                    body=response.content,
                    content_type=response.headers.get("content-type"),
                )

            page.route("**/*", serve_frontend)
            page.on("dialog", lambda dialog: dialog.accept())
            page.add_init_script(
                "sessionStorage.setItem('lmcacheFrontendApiKey', 'test-key')"
            )
            page.goto("http://frontend.test/")
            page.evaluate("loadNodeListForManagement()")
            rows = page.locator("#nodeListBody tr")
            rows.filter(has_text="proxy.local").locator(".edit-node").click()
            assert page.locator("#isProxyCheck").is_checked()
            rows.filter(has_text="child-one.local").locator(".edit-node").click()
            assert page.locator("#nodeHost").input_value() == "child-one.local"
            assert not page.locator("#isProxyCheck").is_checked()
            assert page.locator("#proxyIdInput").input_value() == "parent one"
            for name in ("renamed", "renamed-again"):
                page.locator("#nodeName").fill(name)
                with page.expect_response(
                    lambda response: response.request.method == "PUT"
                ) as updated:
                    page.locator("#updateNodeBtn").click()
                assert updated.value.status == 200
                page.wait_for_function(
                    "name => document.getElementById('nodeName').dataset.originalName "
                    "=== name",
                    arg=name,
                )
            with page.expect_response(
                lambda response: response.request.method == "DELETE"
            ) as deleted:
                rows.filter(has_text="child-two.local").locator(".delete-node").click()
            assert deleted.value.status == 200
            nodes = management_client.get("/api/nodes").json()["nodes"]
            assert nodes[1]["name"] == "shared" and nodes[1]["host"] == "proxy.local"
            assert nodes[0]["children"][0]["name"] == "renamed-again"
            assert nodes[2]["children"] == []
            assert page.locator("#nodeName").input_value() == "renamed-again"
        finally:
            browser.close()

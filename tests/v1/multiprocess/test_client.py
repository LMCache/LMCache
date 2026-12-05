# SPDX-License-Identifier: Apache-2.0
# Standard
import ast

# First Party
from lmcache.v1.client.transport.grpc_impl.client import (
    GrpcMultiprocessClient,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.request_client import RequestClient
from lmcache.v1.transport.rpc import get_rpc_specs
from tests.import_utils import repo_path


def test_all_rpc_contracts_have_explicit_named_methods() -> None:
    contract_names = {
        name for name, value in RequestClient.__dict__.items() if callable(value)
    }
    expected_names = set(get_rpc_specs())

    assert expected_names <= contract_names

    grpc_client = GrpcMultiprocessClient(  # type: ignore[abstract]
        "grpc://127.0.0.1:1"
    )
    try:
        generated_names = {
            client_method_name(method.name) for _, method in iter_methods()
        }
        assert generated_names <= set(dir(grpc_client))
        assert all(callable(getattr(grpc_client, name)) for name in generated_names)
        assert generated_names <= GrpcMultiprocessClient.__dict__.keys()
        assert "submit_request" not in GrpcMultiprocessClient.__dict__
    finally:
        grpc_client.close()


# test-import: allow -- AST contract check intentionally scans checkout sources.
def test_no_product_code_submits_raw_request_envelopes() -> None:
    """Business callers must use named methods instead of raw request envelopes."""
    repo_root = repo_path()
    violations: list[str] = []
    for path in (repo_root / "lmcache").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "submit_request":
                violations.append(f"{path.relative_to(repo_root)}:{node.lineno}")

    assert violations == []

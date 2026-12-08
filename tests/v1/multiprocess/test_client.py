# SPDX-License-Identifier: Apache-2.0
# Standard
import ast

# First Party
from lmcache.v1.client.transport.grpc_impl.client import (
    GrpcMultiprocessClient,
)
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.transport.grpc._proto_gen import peer as peer_services
from lmcache.v1.transport.grpc._proto_gen import worker as worker_services
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from tests.import_utils import repo_path


def test_generated_services_have_explicit_client_methods() -> None:
    for client_type, service_package in (
        (GrpcMultiprocessClient, worker_services),
        (P2PClient, peer_services),
    ):
        generated_names = {
            client_method_name(method.name)
            for _, method in iter_methods(service_package=service_package)
        }
        assert generated_names <= client_type.__dict__.keys()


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

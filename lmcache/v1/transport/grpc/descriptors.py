# SPDX-License-Identifier: Apache-2.0
"""Discover generated gRPC services from protobuf descriptors."""

# Standard
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
import importlib
import pkgutil
import re

# Third Party
from google.protobuf.descriptor import MethodDescriptor, ServiceDescriptor
from google.protobuf.message import Message
from google.protobuf.message_factory import GetMessageClass

# First Party
from lmcache.v1.transport.grpc import _proto_gen
from lmcache.v1.transport.rpc import get_rpc_specs


@dataclass(frozen=True)
class ServiceBinding:
    """Generated descriptor and gRPC module for one protobuf service."""

    descriptor: ServiceDescriptor
    grpc_module: ModuleType


def client_method_name(method_name: str) -> str:
    """Convert a protobuf RPC method name to the public client method name."""
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", method_name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return name.lower().replace("p2_p", "p2p")


def message_class(descriptor: object) -> type[Message]:
    """Return the generated message class for a protobuf descriptor."""
    return GetMessageClass(descriptor)  # type: ignore[arg-type, no-any-return]


@lru_cache(maxsize=None)
def get_service_bindings(rpc_client: type | None = None) -> dict[str, ServiceBinding]:
    """Load generated services matching the supplied RPC client contract."""
    package_prefix = f"{_proto_gen.__name__}."
    bindings: dict[str, ServiceBinding] = {}
    operations = get_rpc_specs(rpc_client)
    for module_info in pkgutil.walk_packages(_proto_gen.__path__, package_prefix):
        if not module_info.name.endswith("_service_pb2"):
            continue
        proto_module = importlib.import_module(module_info.name)
        grpc_module = importlib.import_module(f"{module_info.name}_grpc")
        for descriptor in proto_module.DESCRIPTOR.services_by_name.values():
            if not any(
                client_method_name(m.name) in operations for m in descriptor.methods
            ):
                continue
            if descriptor.name in bindings:
                raise RuntimeError(f"Duplicate gRPC service: {descriptor.name}")
            bindings[descriptor.name] = ServiceBinding(descriptor, grpc_module)
    if not bindings:
        raise RuntimeError(
            "No generated gRPC services found. From the repository root run "
            "`python lmcache/v1/transport/grpc/_proto_gen/_generate.py`."
        )
    return bindings


def iter_methods(
    rpc_client: type | None = None,
) -> list[tuple[ServiceBinding, MethodDescriptor]]:
    """Return all generated RPC methods in descriptor order."""
    return [
        (binding, method)
        for binding in get_service_bindings(rpc_client).values()
        for method in binding.descriptor.methods
    ]


@lru_cache(maxsize=None)
def iter_package_methods(
    service_package: ModuleType,
) -> list[tuple[ServiceBinding, MethodDescriptor]]:
    """Return the RPC methods generated in one package, in descriptor order.

    Args:
        service_package: Generated Python package for one caller of a server.

    Returns:
        Each method with the binding of the service that declares it.

    Raises:
        RuntimeError: If the package has no generated services or contains
            duplicate service names.
    """
    package_prefix = f"{service_package.__name__}."
    bindings: dict[str, ServiceBinding] = {}
    for module_info in pkgutil.iter_modules(service_package.__path__, package_prefix):
        if not module_info.name.endswith("_pb2"):
            continue
        proto_module = importlib.import_module(module_info.name)
        for descriptor in proto_module.DESCRIPTOR.services_by_name.values():
            if descriptor.name in bindings:
                raise RuntimeError(f"Duplicate gRPC service: {descriptor.name}")
            grpc_module = importlib.import_module(f"{module_info.name}_grpc")
            bindings[descriptor.name] = ServiceBinding(descriptor, grpc_module)
    if not bindings:
        raise RuntimeError(
            f"No generated gRPC services found in {service_package.__name__}. "
            "From the repository root run "
            "`python lmcache/v1/transport/grpc/_proto_gen/_generate.py`."
        )
    return [
        (binding, method)
        for binding in bindings.values()
        for method in binding.descriptor.methods
    ]

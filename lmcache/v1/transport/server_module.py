# SPDX-License-Identifier: Apache-2.0
"""Protobuf envelopes for out-of-tree server modules."""

# First Party
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    extension_service_pb2 as _extension_pb,
)

ServerModuleCallRequest = _extension_pb.ServerModuleCallRequest
ServerModuleCallResponse = _extension_pb.ServerModuleCallResponse

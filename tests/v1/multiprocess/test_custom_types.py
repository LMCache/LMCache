# SPDX-License-Identifier: Apache-2.0
# Standard
import subprocess
import sys
import textwrap

# Third Party
import msgspec

# First Party
from lmcache.v1.common.custom_types import BlockAllocationRecord, IPCCacheServerKey


def test_ipc_cache_engine_key_serialization():
    """Test encoding and decoding of IPCCacheServerKey using msgspec."""
    # Create a sample IPCCacheServerKey
    original_key = IPCCacheServerKey.from_token_ids(
        model_name="test_model",
        world_size=4,
        worker_id=1,
        token_ids=list(range(256)),
        start=0,
        end=256,
        request_id="test_request",
    )

    # Encode the key
    encoded = msgspec.msgpack.encode(original_key)

    # Decode the key
    decoded_key = msgspec.msgpack.decode(encoded, type=IPCCacheServerKey)

    # Verify correctness
    assert original_key == decoded_key, "IPCCacheServerKeys do not match!"


def test_ipc_cache_engine_key_serialization_with_cache_salt():
    """Roundtrip must carry ``cache_salt`` verbatim — it is part of
    cache identity so eq must hold after encode/decode."""
    original_key = IPCCacheServerKey.from_token_ids(
        model_name="test_model",
        world_size=4,
        worker_id=1,
        token_ids=list(range(256)),
        start=0,
        end=256,
        request_id="test_request",
        cache_salt="alice",
    )

    encoded = msgspec.msgpack.encode(original_key)
    decoded_key = msgspec.msgpack.decode(encoded, type=IPCCacheServerKey)

    assert original_key == decoded_key
    assert decoded_key.cache_salt == "alice"


def test_ipc_cache_server_key_roundtrip_preserves_request_configs():
    """Request configuration survives IPC serialization but is not identity."""
    original_key = IPCCacheServerKey.from_token_ids(
        model_name="test_model",
        world_size=4,
        worker_id=1,
        token_ids=list(range(256)),
        start=0,
        end=256,
        request_id="test_request",
        request_configs={"lmcache.skip_save": True, "lmcache.priority": "high"},
    )

    encoded = msgspec.msgpack.encode(original_key)
    decoded_key = msgspec.msgpack.decode(encoded, type=IPCCacheServerKey)
    key_without_configs = IPCCacheServerKey.from_token_ids(
        model_name="test_model",
        world_size=4,
        worker_id=1,
        token_ids=list(range(256)),
        start=0,
        end=256,
        request_id="test_request",
    )

    assert decoded_key == original_key
    assert decoded_key.request_configs == original_key.request_configs
    assert original_key == key_without_configs
    assert decoded_key.no_worker_id_version().request_configs == {
        "lmcache.skip_save": True,
        "lmcache.priority": "high",
    }


def test_block_allocation_record_serialization():
    """Test encoding and decoding of BlockAllocationRecord using msgspec."""
    original = BlockAllocationRecord(
        req_id="req-42",
        new_block_ids=[10, 20, 30],
        new_token_ids=[100, 200, 300, 400],
    )

    encoded = msgspec.msgpack.encode(original)
    decoded = msgspec.msgpack.decode(encoded, type=BlockAllocationRecord)

    assert decoded.req_id == original.req_id
    assert decoded.new_block_ids == original.new_block_ids
    assert decoded.new_token_ids == original.new_token_ids


def test_block_allocation_record_list_serialization():
    """Test encoding and decoding of a list of BlockAllocationRecord."""
    records = [
        BlockAllocationRecord(
            req_id="req-1",
            new_block_ids=[1, 2],
            new_token_ids=[10, 20, 30],
        ),
        BlockAllocationRecord(
            req_id="req-2",
            new_block_ids=[],
            new_token_ids=[40, 50],
        ),
    ]

    encoded = msgspec.msgpack.encode(records)
    decoded = msgspec.msgpack.decode(encoded, type=list[BlockAllocationRecord])

    assert len(decoded) == 2
    assert decoded[0].req_id == "req-1"
    assert decoded[0].new_block_ids == [1, 2]
    assert decoded[1].req_id == "req-2"
    assert decoded[1].new_block_ids == []
    assert decoded[1].new_token_ids == [40, 50]


def test_common_custom_types_loads_no_endpoint_or_platform_modules():
    script = textwrap.dedent(
        """
        import sys

        import lmcache

        prefixes = (
            "lmcache.v1.client",
            "lmcache.v1.distributed",
            "lmcache.v1.multiprocess",
            "lmcache.v1.platform",
        )
        before = set(sys.modules)

        import lmcache.v1.common.custom_types

        added = sorted(
            name for name in set(sys.modules) - before if name.startswith(prefixes)
        )
        assert added == [], added
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)

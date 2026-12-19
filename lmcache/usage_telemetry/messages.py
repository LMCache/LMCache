# SPDX-License-Identifier: Apache-2.0
"""Wire schema for the MP and shared usage-telemetry messages.

Every message that LMCache can phone home is defined protobuf-style: one
dataclass per message, whose

- **class name** is the wire ``message_type`` discriminator,
- ``ENDPOINT`` class attribute names the stats-server endpoint it POSTs to,
- fields are the payload keys (flat and JSON-serializable; join lists into
  delimited strings, since the stats backend stores flat key-value pairs).

The single-process (InProcess) engine only sends
:mod:`lmcache.inprocess.usage_telemetry.messages`, which lives in the
external LMCache_inprocess package; this module keeps the
MP-server messages and the messages shared by both modes, so that
MP-side code never imports InProcess types through the shared schema.

:data:`USAGE_SCHEMA_VERSION` is stamped on every payload; bump it only when
an *existing* field changes meaning — adding a message or field is not a
schema bump.

Identity fields (``session_id``, ``machine_id``) and ``deployment_mode``
are stamped by :func:`lmcache.usage_telemetry.transport.build_usage_payload`,
not declared here. See ``README.md`` for the full schema contract and
extension guide.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.config import StorageManagerConfig
    from lmcache.v1.multiprocess.config import MPServerConfig


USAGE_SCHEMA_VERSION = 1
"""Version stamped on every usage payload; bump when fields change meaning."""


class DeploymentMode(Enum):
    """Which LMCache deployment mode produced a payload.

    Stamped on every payload as the ``deployment_mode`` key.
    """

    SINGLE_PROCESS = "single_process"
    """LMCache runs inside the serving engine (vLLM/TRT-LLM integrations)."""

    MP_SERVER = "mp_server"
    """LMCache runs as a standalone multiprocess cache server."""


@dataclass
class UsageMessage:
    """Base class of every wire message.

    Subclasses set :attr:`ENDPOINT`; the wire ``message_type`` is the
    subclass name.
    """

    ENDPOINT: ClassVar[str] = "context"
    """Stats-server endpoint this message POSTs to."""


@dataclass
class EnvMessage(UsageMessage):
    """Hardware and platform environment of the reporting process.

    Sent once at startup by every reporter. Integer fields use ``0`` for
    "unknown" (e.g. CPU count unavailable).
    """

    provider: str
    num_cpu: int
    cpu_type: str
    cpu_family_model_stepping: str
    total_memory: int
    architecture: tuple[str, str]
    platforms: str
    gpu_count: int
    gpu_type: str
    gpu_memory_per_device: int
    source: str


@dataclass
class MPServerMessage(UsageMessage):
    """Configuration snapshot of a multiprocess (MP) cache server.

    Sent once at MP server startup.

    Note:
        The server's operator-facing ``instance_id`` is deliberately not
        included: it can be operator-chosen and therefore identifying.
        Usage messages are correlated through
        :class:`lmcache.usage_telemetry.identity.UsageIdentity` only.
    """

    lmcache_version: str
    chunk_size: int
    hash_algorithm: str
    engine_type: str
    enable_segmented_prefix: bool
    enable_dedup_content: bool
    supported_transfer_mode: str
    separate_object_groups: bool
    max_gpu_workers: int
    max_cpu_workers: int
    p2p_enabled: bool
    l1_size_bytes: int
    l1_medium: str
    l1_shm_enabled: bool
    eviction_policy: str
    l2_adapter_types: str
    l2_serde_types: str
    l2_store_policy: str
    l2_prefetch_policy: str

    @classmethod
    def from_configs(
        cls,
        mp_config: MPServerConfig,
        storage_manager_config: StorageManagerConfig,
    ) -> MPServerMessage:
        """Build the message from the MP server and storage configurations.

        Args:
            mp_config: The MP server configuration.
            storage_manager_config: The storage manager configuration.

        Returns:
            The populated message. ``l1_medium`` joins the distinct media of
            the configured L1s with ``+``, DRAM first: ``"dram"`` or ``"gds"``
            for one L1, ``"dram+devdax"`` for a DRAM L1 beside a Device-DAX
            L1; ``l2_adapter_types`` is a
            comma-joined list of adapter type names (empty when no L2 is
            configured); ``l2_serde_types`` is comma-joined and aligned
            with ``l2_adapter_types``, with an empty entry for adapters
            that have no serde configured. External L2 policy paths are
            reported as ``external`` to keep package names private.
        """
        # Import here to avoid pulling the distributed config stack into
        # every usage_telemetry import (single-process deployments never
        # load it).
        # First Party
        from lmcache import __version__
        from lmcache.v1.distributed.config import (
            get_configured_capacity_bytes,
            l1_medium_name,
        )
        from lmcache.v1.distributed.l2_adapters.config import (
            get_type_name_for_config,
        )

        l1_configs = storage_manager_config.l1_manager_configs
        l1_size_bytes = sum(get_configured_capacity_bytes(c) for c in l1_configs)
        media = {l1_medium_name(c) for c in l1_configs}
        l1_medium = "+".join(sorted(media, key=lambda n: (n != "dram", n)))
        memory_config = storage_manager_config.l1_manager_config.memory_config
        adapter_configs = storage_manager_config.l2_adapter_config.adapters
        l2_adapter_types = ",".join(
            get_type_name_for_config(adapter_config)
            for adapter_config in adapter_configs
        )
        l2_serde_types = ",".join(
            adapter_config.serde_config.type
            if adapter_config.serde_config is not None
            else ""
            for adapter_config in adapter_configs
        )
        return cls(
            lmcache_version=__version__,
            chunk_size=mp_config.chunk_size,
            hash_algorithm=mp_config.hash_algorithm,
            engine_type=mp_config.engine_type,
            enable_segmented_prefix=mp_config.enable_segmented_prefix,
            enable_dedup_content=mp_config.enable_dedup_content_fingerprint,
            supported_transfer_mode=mp_config.supported_transfer_mode,
            separate_object_groups=mp_config.separate_object_groups,
            max_gpu_workers=mp_config.max_gpu_workers,
            max_cpu_workers=mp_config.max_cpu_workers,
            p2p_enabled=mp_config.p2p_config.enabled,
            l1_size_bytes=l1_size_bytes,
            l1_medium=l1_medium,
            l1_shm_enabled=len(l1_configs) == 1 and bool(memory_config.shm_name),
            eviction_policy=",".join(
                c.eviction.eviction_policy for c in l1_configs if c.eviction is not None
            ),
            l2_adapter_types=l2_adapter_types,
            l2_serde_types=l2_serde_types,
            # Report the selection kind without sending operator package names.
            l2_store_policy=(
                "external"
                if ":" in storage_manager_config.store_policy
                else storage_manager_config.store_policy
            ),
            l2_prefetch_policy=(
                "external"
                if ":" in storage_manager_config.prefetch_policy
                else storage_manager_config.prefetch_policy
            ),
        )


@dataclass
class L2ConnectorUsageMessage(UsageMessage):
    """Interval usage of one L2 adapter type on an MP cache server.

    One message per active (or trafficked) adapter type per flush
    interval; all messages of a flush share a ``sequence_number``. Key
    counts are chunks, not tokens.
    """

    ENDPOINT: ClassVar[str] = "l2-usage"

    l2_name: str
    """Adapter type name from the factory registry (e.g. ``"dax"``)."""
    active_seconds: float
    """Seconds of this interval the type was active; sub-interval
    add/remove rounds to the full interval."""
    interval_stored_bytes: int
    interval_store_succeeded_keys: int
    interval_store_failed_keys: int
    interval_load_submitted_keys: int
    interval_load_submitted_bytes: int
    """Bytes *requested* from L2 (load completions carry no byte count)."""
    bytes_used: int
    """Occupancy probe: bytes held by this type; ``-1`` when the probe
    was unavailable for this type."""
    capacity_bytes: int
    """Summed capacity of the type's capacity-bounded adapters; ``0``
    when every adapter is unbounded/unknown."""
    unbounded_adapters: int
    """Adapters of this type without a known capacity; nonzero means
    ``bytes_used / capacity_bytes`` is not a meaningful ratio."""
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""


@dataclass
class L1UsageMessage(UsageMessage):
    """Interval occupancy of an MP cache server's L1 pool.

    One message per flush interval, probed at flush time.
    """

    ENDPOINT: ClassVar[str] = "l1-usage"

    active_seconds: float
    """Seconds covered by this interval."""
    bytes_used: int
    """Bytes currently held in L1; ``-1`` when the probe failed."""
    capacity_bytes: int
    """Total L1 pool capacity in bytes; ``0`` when the probe failed."""
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""


@dataclass
class ContinuousContextMessage(UsageMessage):
    """Interval counters flushed periodically by the continuous reporters.

    Sent by both deployment modes; distinguish by the ``deployment_mode``
    header. ``interval_num_hit_tokens`` counts tokens actually retrieved
    (served) from LMCache in the interval; ``interval_stored_kv_size`` is
    exact bytes in MP mode and a kv-bytes-per-token estimate in
    single-process mode.
    """

    ENDPOINT: ClassVar[str] = "cache-usage"

    interval_num_stored_tokens: int
    interval_num_hit_tokens: int
    interval_stored_kv_size: int
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""

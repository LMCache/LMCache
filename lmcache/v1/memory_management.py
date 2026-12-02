# SPDX-License-Identifier: Apache-2.0
"""Compatibility for external consumers of the shared memory implementation."""

# Standard
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.server_common.memory.memory_management import (
        AddressManager as AddressManager,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        BorrowedMemoryObj as BorrowedMemoryObj,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        BytesBufferMemoryObj as BytesBufferMemoryObj,
    )
    from lmcache.v1.server_common.memory.memory_management import FreeBlock as FreeBlock
    from lmcache.v1.server_common.memory.memory_management import (
        GDSMemoryObject as GDSMemoryObject,
    )
    from lmcache.v1.server_common.memory.memory_management import Lease as Lease
    from lmcache.v1.server_common.memory.memory_management import (
        MemoryAllocatorInterface as MemoryAllocatorInterface,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        MemoryFormat as MemoryFormat,
    )
    from lmcache.v1.server_common.memory.memory_management import MemoryObj as MemoryObj
    from lmcache.v1.server_common.memory.memory_management import (
        MemoryObjMetadata as MemoryObjMetadata,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        PendingRead as PendingRead,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        TensorMemoryObj as TensorMemoryObj,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        _allocate_cpu_memory as _allocate_cpu_memory,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        _allocate_gpu_memory as _allocate_gpu_memory,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        _free_cpu_memory as _free_cpu_memory,
    )
    from lmcache.v1.server_common.memory.memory_management import (
        torch_device_type as torch_device_type,
    )
else:
    # First Party
    from lmcache.v1.server_common.memory import memory_management

    # In-process allocators and their tests access helpers on the module itself.
    sys.modules[__name__] = memory_management

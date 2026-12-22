# SPDX-License-Identifier: Apache-2.0
"""File DMA for discrete GPUs: files read into registered GPU staging."""

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.file_reader import get_gpu_file_reader
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import NicDmaContext


class FileGpuDmaContext(NicDmaContext):
    """Reads borrowed files in waves, then queues each wave's kernels."""

    def _staging_align_bytes(self) -> int:
        return get_gpu_file_reader().align_bytes

    def _register_staging(self, buffer: torch.Tensor) -> int:
        return get_gpu_file_reader().register_region(buffer)

    def _deregister_staging(self) -> None:
        get_gpu_file_reader().deregister_region(self._region_id)

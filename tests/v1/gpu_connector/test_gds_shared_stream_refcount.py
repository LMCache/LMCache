# SPDX-License-Identifier: Apache-2.0
# Standard
from unittest.mock import MagicMock

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector import gds_context as gds_mod
from lmcache.v1.gpu_connector.gds_context import GDSContext


def test_gds_context_refcounts_shared_stream_across_multiple_buffers(monkeypatch):
    monkeypatch.setattr(gds_mod.platform_stream, "current_stream", lambda dev: "s11")
    monkeypatch.setattr(gds_mod.platform_stream, "stream_handle", lambda dev, s: 11)
    monkeypatch.setattr(
        gds_mod.platform_stream, "synchronize_stream", lambda dev, s: None
    )

    backend = MagicMock()
    real_ctx = GDSContext(backend=backend)
    real_ctx.initialized = True
    real_ctx._register_region_locked = MagicMock()
    real_ctx._deregister_region_locked = MagicMock()
    real_ctx._submissions[11] = ["inflight-dma"]

    buf1 = torch.zeros(16, dtype=torch.uint8)
    buf2 = torch.zeros(16, dtype=torch.uint8)
    real_ctx.register_gpu_buffer(buf1)
    real_ctx.register_gpu_buffer(buf2)
    assert backend.register_stream.call_count == 1

    real_ctx.deregister_gpu_buffer(buf1)
    assert backend.deregister_stream.call_count == 0
    assert 11 in real_ctx._submissions

    real_ctx.deregister_gpu_buffer(buf2)
    backend.deregister_stream.assert_called_once_with(11)
    assert 11 not in real_ctx._submissions

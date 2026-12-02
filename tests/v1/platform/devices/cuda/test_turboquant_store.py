# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest


def test_bf16_k8v4_store_compiles_on_ampere() -> None:
    """BF16 keys must compile through the Ampere FP8 conversion path."""
    triton = pytest.importorskip("triton")
    pytest.importorskip("triton.backends.nvidia.compiler")

    # Third Party
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    # First Party
    from lmcache.v1.distributed.serde.turboquant import TurboQuantSerdeConfig
    from lmcache.v1.distributed.serde.turboquant.store_kernel import _tq_fused_store_fp8

    config = TurboQuantSerdeConfig(
        preset="turboquant_k8v4",
        head_dim=64,
        block_size=16,
    )
    num_heads = 1
    slot_bytes = config.slot_size_aligned
    value_bytes = (config.head_dim * config.value_quant_bits + 7) // 8

    kernel_args = {
        "stride_cache_head": slot_bytes,
        "stride_cache_pos": num_heads * slot_bytes,
        "stride_cache_block": config.block_size * num_heads * slot_bytes,
        "D": config.head_dim,
        "H": num_heads,
        "BLOCK_SIZE": config.block_size,
        "BLOCK_D": triton.next_power_of_2(config.head_dim),
        "KPS": config.key_packed_size,
        "VQB": config.value_quant_bits,
        "VAL_DATA_BYTES": value_bytes,
        "BLOCK_VAL": triton.next_power_of_2(value_bytes),
        "BLOCK_GRP": triton.next_power_of_2(config.head_dim // 8),
        "FP8_E4B15": True,
    }

    pointer_types = {
        "Key_ptr": "*bf16",
        "Value_ptr": "*bf16",
        "KV_cache_ptr": "*u8",
        "Slot_mapping_ptr": "*i32",
    }
    source = ASTSource(
        fn=_tq_fused_store_fp8,
        signature={
            **pointer_types,
            **dict.fromkeys(kernel_args, "constexpr"),
        },
        constexprs=kernel_args,
    )

    # Compile for A100 regardless of which GPU is installed.
    triton.compile(
        source,
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 1},
    )


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_turboquant_fp8_store_compiles_sm80(dtype: str) -> None:
    """Compile the Ampere store path independently of the host GPU."""
    pytest.importorskip("triton.backends.nvidia.compiler")

    # Third Party
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import triton

    # First Party
    from lmcache.v1.distributed.serde.turboquant.store_kernel import _tq_fused_store_fp8

    constants = {
        "stride_cache_block": 16 * 8 * 196,
        "stride_cache_pos": 8 * 196,
        "stride_cache_head": 196,
        "D": 128,
        "H": 8,
        "BLOCK_SIZE": 16,
        "BLOCK_D": 128,
        "KPS": 128,
        "VQB": 4,
        "VAL_DATA_BYTES": 64,
        "BLOCK_VAL": 64,
        "BLOCK_GRP": 16,
        "FP8_E4B15": 1,
    }
    signature = {
        "Key_ptr": f"*{dtype}",
        "Value_ptr": f"*{dtype}",
        "KV_cache_ptr": "*u8",
        "Slot_mapping_ptr": "*i32",
        **{name: "constexpr" for name in constants},
    }
    triton.compile(
        ASTSource(_tq_fused_store_fp8, signature, constexprs=constants),
        target=GPUTarget("cuda", 80, 32),
        options={"num_warps": 4, "num_stages": 1},
    )

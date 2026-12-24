# SPDX-License-Identifier: Apache-2.0
"""Tests for the contiguous-view recovery of raw engine KV caches."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_format.contiguity import (
    attempt_permute_to_contiguous_view,
)

DT = torch.float16


@pytest.mark.parametrize(
    "shape",
    [
        (2, 7, 3, 2, 4),  # vLLM flash-attn NHD, per layer
        (7, 3, 512),  # MLA, per layer
        (3, 7, 2, 3, 2, 4),  # vLLM cross-layer, single tensor
    ],
)
def test_contiguous_leaf_is_returned_as_is(shape: tuple[int, ...]) -> None:
    """A contiguous leaf without size-1 dims needs no new view.

    Identity, not merely equality: a fresh view would also share
    ``data_ptr()`` and hide the shortcut this return enables.
    """
    tensor = torch.zeros(shape, dtype=DT)

    assert attempt_permute_to_contiguous_view(tensor) is tensor


def test_contiguous_layers_are_returned_as_is() -> None:
    """The per-layer list keeps its tensors, which is the per-transfer path."""
    layers = [torch.zeros(2, 7, 3, 2, 4, dtype=DT) for _ in range(2)]

    out = attempt_permute_to_contiguous_view(layers)

    assert out is not layers
    assert all(got is want for got, want in zip(out, layers, strict=True))


def test_size_one_dim_does_not_take_the_identity_return() -> None:
    """A size-1 dim ties on stride with its outer neighbour, so the tie-break
    has to look at the shape and the leaf must be re-viewed."""
    tensor = torch.zeros(2, 7, 1, 3, 4, dtype=DT)

    out = attempt_permute_to_contiguous_view(tensor)

    assert isinstance(out, torch.Tensor)
    assert out is not tensor
    assert tuple(out.shape) == (2, 7, 1, 3, 4)
    assert out.is_contiguous()


def test_collapsed_size_one_dims_still_move_innermost() -> None:
    """Unit dims on a slack stride have to be reordered, not returned as-is."""
    tensor = torch.empty(8 * 32, dtype=DT).as_strided((8, 1, 1, 32), (32, 1, 1, 1))

    out = attempt_permute_to_contiguous_view(tensor)

    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (8, 32, 1, 1)
    assert out.is_contiguous()


def test_tied_size_one_dim_moves_innermost() -> None:
    """A unit dim tying on stride with its neighbour goes innermost, so the
    resulting shape differs from the input."""
    tensor = torch.empty(4 * 196 * 128, dtype=DT).as_strided(
        (4, 1, 196, 128), (196 * 128, 128, 128, 1)
    )

    out = attempt_permute_to_contiguous_view(tensor)

    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (4, 196, 1, 128)
    assert out.is_contiguous()


def test_non_contiguous_hnd_leaf_is_permuted() -> None:
    """A permuted HND leaf without size-1 dims still recovers NHD order."""
    hnd = torch.arange(2 * 7 * 4 * 16 * 128, dtype=DT).reshape(2, 7, 4, 16, 128)
    nhd = hnd.permute(0, 1, 3, 2, 4)

    out = attempt_permute_to_contiguous_view(nhd)

    assert isinstance(out, torch.Tensor)
    assert out is not nhd
    assert out.data_ptr() == nhd.data_ptr()
    assert tuple(out.shape) == (2, 7, 4, 16, 128)
    assert out.is_contiguous()
    assert torch.equal(out, hnd)


def test_zero_element_leaf_keeps_existing_normalization() -> None:
    """PyTorch reports empty strided tensors as contiguous, so they must not
    take the identity return and skip the stride sort."""
    tensor = torch.zeros(0, 3, 4, dtype=DT).transpose(1, 2)

    out = attempt_permute_to_contiguous_view(tensor)

    assert isinstance(out, torch.Tensor)
    assert out is not tensor
    assert tuple(out.shape) == (0, 3, 4)
    assert tuple(out.stride()) == (12, 4, 1)

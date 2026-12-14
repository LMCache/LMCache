// SPDX-License-Identifier: Apache-2.0

/// Round up to nearest multiple of alignment (required for O_DIRECT).
#[allow(clippy::manual_div_ceil)]
// Small helper used to align sizes for O_DIRECT I/O.
pub(crate) fn round_up(x: usize, align: usize) -> usize {
    (x + align - 1) / align * align
}

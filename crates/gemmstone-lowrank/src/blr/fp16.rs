//! Pure-safe IEEE-754 `f32` <-> binary16 (`u16`) conversion and tile-partitioning helpers
//! for [`super::BlrMatrix`].
#![forbid(unsafe_code)]

use crate::hmatrix::ClusterTree;
use alloc::vec::Vec;
use core::ops::Range;

/// Extract leaf index ranges and cluster node indices in ascending index order from a
/// [`ClusterTree`].
pub(crate) fn extract_leaf_clusters(tree: &ClusterTree) -> (Vec<Range<usize>>, Vec<usize>) {
    let mut leaves: Vec<(Range<usize>, usize)> = Vec::new();

    for (idx, node) in tree.nodes().iter().enumerate() {
        if node.is_leaf() && !node.is_empty() {
            leaves.push((node.range.clone(), idx));
        }
    }

    leaves.sort_by_key(|(r, _)| r.start);

    let mut ranges = Vec::with_capacity(leaves.len());
    let mut node_ids = Vec::with_capacity(leaves.len());

    for (r, id) in leaves {
        ranges.push(r);
        node_ids.push(id);
    }

    (ranges, node_ids)
}

/// Partition `0..n` into contiguous ranges of length at most `tile_size`.
pub(crate) fn uniform_tile_ranges(n: usize, tile_size: usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0usize;

    while start < n {
        let end = (start + tile_size).min(n);
        ranges.push(start..end);
        start = end;
    }

    ranges
}

/// Pure-safe IEEE-754 round-to-nearest-even `f32` -> binary16 (`u16`) conversion matching
/// Apple Metal's `half` format bit-for-bit.
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }

        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_mant;
    }

    let new_exp = exp - 112;

    if new_exp >= 31 {
        // Clamp finite values that overflow half range to max finite half (`65504.0`).
        return sign | 0x7BFF;
    }

    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }

        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_mant = full_mant >> shift;
        let half_bit = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round_up = rem > half_bit || (rem == half_bit && (half_mant & 1) != 0);
        let rounded = half_mant + u32::from(round_up);

        return sign | (rounded as u16);
    }

    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    let rounded = half_mant + u32::from(round_up);

    if rounded >= 0x0400 {
        let carried_exp = new_exp + 1;

        if carried_exp >= 31 {
            return sign | 0x7BFF;
        }

        return sign | ((carried_exp as u16) << 10);
    }

    sign | ((new_exp as u16) << 10) | (rounded as u16)
}

/// Pure-safe IEEE-754 binary16 (`u16`) -> `f32` conversion matching Apple Metal's `float(half)`
/// bit-for-bit.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }

        let mut m = mant;
        let mut e = 1i32;

        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }

        m &= 0x03FF;
        let f32_exp = ((e + 112) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }

    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }

    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

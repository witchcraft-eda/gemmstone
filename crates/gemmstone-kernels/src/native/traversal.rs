//! Choose direct panel sizes and estimate the traffic traded by retaining C
//! versus reusing packed B.
//! All arithmetic saturates: read-only broadcast views can have very large K.

/// Blocking for the SME kernel that writes directly to C. A is always
/// packed. B can be read in place or packed once per strip of columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DirectBlocks {
    pub depth: usize,
    pub rows: usize,
    pub packed_cols: Option<usize>,
}

impl DirectBlocks {
    const fn direct(depth: usize, rows: usize) -> Self {
        Self {
            depth,
            rows,
            packed_cols: None,
        }
    }

    pub fn preferred(
        rows: usize,
        depth: usize,
        cols: usize,
        b_stride: usize,
        double: bool,
    ) -> Self {
        let elem_bytes = if double {
            size_of::<f64>()
        } else {
            size_of::<f32>()
        };
        let b_stride_bytes = b_stride.saturating_mul(elem_bytes);
        // Power-of-2 row strides >= 2 KiB alias L1D/L2 sets on Apple Silicon when reading B directly.
        let aliasing_b_stride = b_stride_bytes >= 2048 && (b_stride_bytes & 2047) == 0;

        if double {
            // Deeper f64 panels save passes over C and A repacking while staying inside
            // Apple M6's 9 MiB L2 working-set cap (`kc * span * 8 <= 9 MiB`).
            if depth > 512 {
                const F64_B_ELEMENTS: usize = 9 * 1024 * 1024 / size_of::<f64>();
                let span = b_stride.max(cols).max(1);
                let kc = F64_B_ELEMENTS / span / 256 * 256;
                return Self::direct(depth.min(kc.clamp(512, 1024)), 64);
            }
        } else if aliasing_b_stride && rows >= 512 && (512..=1024).contains(&depth) && cols >= 512 {
            // Avoid L1D/L2 set-associativity conflict aliasing on power-of-2 FP32 row strides
            // (512/1024) by packing contiguous B strips once per (pc, jc) tile.
            let nc = cols.min(512).div_ceil(32) * 32;

            return Self {
                depth,
                rows: 64,
                packed_cols: Some(nc),
            };
        }

        match depth {
            0..=32 => Self::direct(32, 32),
            33..=64 => Self::direct(64, 64),
            65..=128 => Self::direct(128, 128),
            129..=256 => Self::direct(256, 128),
            _ if double || depth <= 512 => Self::direct(512, 64),
            // Amortize packing a 4 MiB strip of B across at least 16 row
            // blocks. Striding through B directly becomes costly at this size.
            _ if rows >= 1024 && depth >= 2048 && cols >= 2048 => Self {
                depth: 2048,
                rows: 64,
                packed_cols: Some(512),
            },
            _ => {
                // Deeper f32 panels save passes over C, but each row block
                // revisits the same strided rows of B. Target a 9 MiB span
                // (measured on M6) and keep packed A within 384 KiB.
                const B_ELEMENTS: usize = 9 * 1024 * 1024 / size_of::<f32>();
                let span = b_stride.max(cols).max(1);
                let kc = B_ELEMENTS / span / 256 * 256;
                Self::direct(depth.min(kc.clamp(512, 1536)), 64)
            }
        }
    }

    /// Both scratch regions consist of whole, aligned 32-lane panels.
    pub fn panels(self) -> usize {
        self.depth * ((self.rows + self.packed_cols.unwrap_or(0)) / 32)
    }

    pub fn fitting(self, fits: impl Fn(usize) -> bool) -> Option<Self> {
        if fits(self.panels()) {
            Some(self)
        } else if (self.depth > 512 || self.packed_cols.is_some()) && fits(512 * 2) {
            Some(Self::direct(512, 64))
        } else if fits(32) {
            Some(Self::direct(32, 32))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Traffic {
    pub rows: usize,
    pub depth: usize,
    pub cols: usize,
    pub row_blocks: usize,
    pub depth_blocks: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub input_bytes: usize,
    pub scalar_bytes: usize,
    pub b_strides: (usize, usize),
    pub c_strides: (usize, usize),
    pub direct_b: bool,
}

fn product(values: &[usize]) -> u128 {
    values
        .iter()
        .fold(1u128, |n, &v| n.saturating_mul(v as u128))
}

// Unit strides in either axis describe contiguous columns or rows. Strided
// cache lines can cover gaps, but row padding itself is never explicitly read.
fn footprint(rows: usize, cols: usize, strides: (usize, usize), bytes: usize) -> u128 {
    let (rs, cs) = strides;
    let rows = if rs == 0 {
        usize::from(rows != 0)
    } else {
        rows
    };
    let cols = if cs == 0 {
        usize::from(cols != 0)
    } else {
        cols
    };
    let step = match (rs, cs) {
        (0, 0) => 1,
        (0, cs) => cs,
        (rs, 0) => rs,
        (rs, cs) => rs.min(cs),
    };
    let amplification = step.clamp(1, (128 / bytes.max(1)).max(1));
    product(&[rows, cols, bytes, amplification])
}

pub(super) fn retain_c(t: Traffic) -> bool {
    if t.depth_blocks <= 1 {
        return false;
    }
    if t.row_blocks <= 1 || t.direct_b {
        return true;
    }
    let packed_b = product(&[t.depth, t.cols, t.scalar_bytes]);
    let read_b = footprint(t.depth, t.cols, t.b_strides, t.input_bytes);
    let extra_b = packed_b
        .saturating_add(read_b)
        .saturating_mul(t.row_blocks.saturating_sub(1) as u128);
    let sparse_c = footprint(t.rows, t.cols, t.c_strides, t.scalar_bytes);
    let private_c = product(&[t.padded_rows, t.padded_cols, t.scalar_bytes]);
    // Streaming partial sums reads and writes sparse C. Retention instead
    // adds one dense private-tile read per subsequent depth block.
    let saved_c = sparse_c
        .saturating_mul(2)
        .saturating_sub(private_c)
        .saturating_mul(t.depth_blocks.saturating_sub(1) as u128);
    saved_c >= extra_b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_depth_accounts_for_row_padding_and_precision() {
        let depth = |k, stride| DirectBlocks::preferred(64, k, 1024, stride, false).depth;
        assert_eq!(depth(512, 1024), 512);
        assert_eq!(depth(1025, 1024), 1025);
        assert_eq!(depth(1536, 1536), 1536);
        assert_eq!(depth(1536, 2048), 1024);
        assert_eq!(depth(3072, 3072), 768);
        assert_eq!(depth(2048, usize::MAX), 512);
        assert_eq!(depth(usize::MAX, 0), 1536);
        assert_eq!(
            DirectBlocks::preferred(1024, 1024, 1024, 1024, true),
            DirectBlocks::direct(1024, 64)
        );
        assert_eq!(
            DirectBlocks::preferred(4096, 4096, 4096, 4096, true),
            DirectBlocks::direct(512, 64)
        );
    }

    #[test]
    fn large_f32_can_reuse_b_or_fall_back_to_direct_reads() {
        let blocks = DirectBlocks::preferred(1024, 2048, 2048, 2048, false);
        assert_eq!(blocks.packed_cols, Some(512));
        assert_eq!(blocks.panels() * 32, 2048 * (64 + 512));
        let with_space = |capacity| blocks.fitting(|panels| panels <= capacity);
        assert_eq!(with_space(blocks.panels()), Some(blocks));
        assert_eq!(with_space(1024), Some(DirectBlocks::direct(512, 64)));
        assert_eq!(with_space(32), Some(DirectBlocks::direct(32, 32)));
        assert_eq!(with_space(31), None);

        let aliased = DirectBlocks::preferred(512, 512, 512, 512, false);
        assert_eq!(aliased.packed_cols, Some(512));
        assert_eq!(
            aliased.fitting(|panels| panels <= 1024),
            Some(DirectBlocks::direct(512, 64))
        );
    }

    fn case() -> Traffic {
        Traffic {
            rows: 1024,
            depth: 256,
            cols: 256,
            row_blocks: 4,
            depth_blocks: 2,
            padded_rows: 1024,
            padded_cols: 256,
            input_bytes: 8,
            scalar_bytes: 8,
            b_strides: (256, 1),
            c_strides: (256, 1),
            direct_b: false,
        }
    }

    #[test]
    fn weighs_sparse_output_against_repacking() {
        let t = case();
        assert!(!retain_c(t));
        assert!(retain_c(Traffic {
            c_strides: (1600, 3),
            ..t
        }));
        assert!(retain_c(Traffic {
            direct_b: true,
            ..t
        }));
        assert!(!retain_c(Traffic {
            depth_blocks: 1,
            ..t
        }));
        assert!(retain_c(Traffic { row_blocks: 1, ..t }));
    }

    #[test]
    fn column_storage_and_broadcasts_have_bounded_read_cost() {
        assert_eq!(footprint(128, 64, (1, 140), 8), 128 * 64 * 8);
        assert_eq!(footprint(128, 64, (0, 3), 8), 64 * 3 * 8);
        assert_eq!(footprint(128, 64, (5, 0), 8), 128 * 5 * 8);
        assert_eq!(footprint(128, 64, (0, 0), 8), 8);
        assert_eq!(footprint(0, 64, (0, 3), 8), 0);
    }

    #[test]
    fn huge_read_only_shapes_do_not_overflow() {
        let t = Traffic {
            rows: usize::MAX,
            depth: usize::MAX,
            cols: usize::MAX,
            row_blocks: usize::MAX,
            depth_blocks: usize::MAX,
            ..case()
        };
        let _ = retain_c(t);
    }
}

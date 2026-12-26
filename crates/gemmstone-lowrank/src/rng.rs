//! Deterministic SplitMix64 + Xoshiro256** PRNG and Box–Muller Gaussian sampler.
#![forbid(unsafe_code)]

use gemmstone_core::{Elementary, Float, KernelScalar, SolveError};
use gemmstone_matrix::Mat;

/// Default deterministic seed used by randomized algorithms in this crate.
pub const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic pseudo-random number generator (`SplitMix64` seeding + `Xoshiro256**`)
/// with Box–Muller real (`N(0, 1)`) and complex (`CN(0, 1)`) Gaussian sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct DeterministicRng {
    state: [u64; 4],
    spare: Option<f64>,
}

impl Default for DeterministicRng {
    #[inline]
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl DeterministicRng {
    /// Construct a new deterministic generator seeded via `SplitMix64`.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];

        if state == [0, 0, 0, 0] {
            state[0] = 1;
        }

        Self { state, spare: None }
    }

    /// Generate the next raw 64-bit unsigned integer (`Xoshiro256**`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Draw a uniform double-precision sample strictly in `(0, 1]`.
    #[inline]
    pub fn next_uniform_open01(&mut self) -> f64 {
        const INV_TWO_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);

        let bits = (self.next_u64() >> 11) + 1;

        (bits as f64) * INV_TWO_POW_53
    }

    /// Draw a standard real normal sample `N(0, 1)` via the Box–Muller transform.
    pub fn next_normal_f64(&mut self) -> f64 {
        if let Some(cached) = self.spare.take() {
            return cached;
        }

        let u1 = self.next_uniform_open01();
        let u2 = self.next_uniform_open01();

        let radius = Elementary::sqrt(-2.0 * Elementary::ln(u1));
        let angle = core::f64::consts::TAU * u2;
        let (sin_a, cos_a) = Elementary::sin_cos(angle);

        self.spare = Some(radius * sin_a);

        radius * cos_a
    }

    /// Draw a standard Gaussian scalar for `T`:
    /// - Real (`f32`, `f64`): standard normal `N(0, 1)`.
    /// - Complex (`Complex32`, `Complex64`): circularly symmetric complex normal
    ///   `CN(0, 1)` with independent `N(0, 1/2)` real and imaginary components.
    pub fn next_gaussian<T: KernelScalar>(&mut self) -> T {
        if T::IS_REAL {
            let re = T::Real::from_f64(self.next_normal_f64());
            T::from_real(re)
        } else {
            let scale = core::f64::consts::FRAC_1_SQRT_2;
            let re = T::Real::from_f64(self.next_normal_f64() * scale);
            let im = T::Real::from_f64(self.next_normal_f64() * scale);
            T::from_real_imag(re, im)
        }
    }

    /// Generate an `nrows × ncols` dense matrix with i.i.d. standard Gaussian entries.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the requested dimensions overflow or allocation fails.
    pub fn gaussian_matrix<T: KernelScalar>(
        &mut self,
        nrows: usize,
        ncols: usize,
    ) -> Result<Mat<T>, SolveError> {
        let mat = Mat::try_from_fn(nrows, ncols, |_, _| self.next_gaussian::<T>())?;

        Ok(mat)
    }
}

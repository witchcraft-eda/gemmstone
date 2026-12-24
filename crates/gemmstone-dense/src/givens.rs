//! Shared givens routines.
#[cfg(test)]
use gemmstone_core::Magnitude;
pub use gemmstone_core::givens::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::Mat;
    use gemmstone_core::{Arithmetic, Complex};

    #[test]
    fn lartg_handles_subnormals_near_max_and_complex_phases() {
        // Subnormal real
        let sub = f64::from_bits(1);
        let (g_sub, r_sub) = Givens::lartg(3.0 * sub, 4.0 * sub);
        assert!((g_sub.c - 0.6).abs() < 1e-12);
        assert!((g_sub.s - 0.8).abs() < 1e-12);
        assert_eq!(r_sub, 5.0 * sub);
        let (r0, r1) = g_sub.apply_2(3.0 * sub, 4.0 * sub);
        assert_eq!(r0, 5.0 * sub);
        assert!(r1.abs() <= sub);

        // Near-MAX complex where |f| > f64::MAX even though Re(f), Im(f) < f64::MAX
        let big = 0.75 * f64::MAX;
        let fc = Complex::from_cartesian(big, -big);
        let gc = Complex::from_cartesian(0.25 * big, 0.25 * big);
        let (rot, r) = Givens::lartg(fc, gc);
        assert!(rot.c.is_finite() && rot.s.is_finite() && r.is_finite());
        assert!((rot.c * rot.c + rot.s.abs_sq() - 1.0).abs() < 1e-14);
        let (y0, y1) = rot.apply_2(fc, gc);
        assert!((y0 - r).abs() / big < 1e-14);
        assert!(y1.abs() / big < 1e-14);

        // Right elimination helpers on a 2x2 complex matrix
        let mut m = Mat::from_row_major_vec(
            2,
            2,
            vec![
                Complex::from_cartesian(1.0_f64, 2.0),
                Complex::from_cartesian(-3.0, 1.5),
                Complex::from_cartesian(2.5, -0.5),
                Complex::from_cartesian(4.0, 1.0),
            ],
        )
        .unwrap();
        let (gr1, rr1) = Givens::lartg_eliminate_first_col(m[(1, 0)], m[(1, 1)]);
        gr1.apply_cols(m.view_mut(), 0, 1, 0..2);
        assert!(m[(1, 0)].abs() < 1e-14);
        assert!((m[(1, 1)] - rr1).abs() < 1e-14);
    }
}

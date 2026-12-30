#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod contract;
pub mod cp;
pub mod tensor;
pub mod tt;
pub mod tucker;
mod util;

pub use contract::{
    TensorContractWorkspace, contract, contract_into, contract_tt_cores_into,
    contract_tt_cores_par, fold_par, mode_product_into, mode_product_par, unfold_into_par,
    unfold_par,
};
pub use cp::{CpAlsOptions, CpAlsReport, CpDecomp, cp_als};
pub use tensor::{Tensor, khatri_rao};
pub use tt::{TensorTrain, TtOptions, TtRandRoundOptions, TtSketchKind, tt_rand_round, tt_svd};
pub use tucker::{
    RandomizedTuckerOptions, TuckerDecomp, TuckerOptions, hooi, hosvd, randomized_st_hosvd,
    st_hosvd,
};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use gemmstone_core::Complex64;

    #[test]
    fn miri_smoke_unfold_fold_and_mode_product() {
        let shape = [2, 3, 2];
        let tensor = Tensor::from_fn(&shape, |idx| {
            Complex64::new(
                (idx[0] * 6 + idx[1] * 2 + idx[2] + 1) as f64,
                -((idx[1] + 2 * idx[2]) as f64),
            )
        });

        for mode in 0..3 {
            let unfolded = tensor.unfold(mode).unwrap();
            let folded = Tensor::fold(unfolded.view(), mode, &shape).unwrap();

            assert_eq!(tensor, folded);
        }

        let u = gemmstone_matrix::Mat::from_fn(2, 3, |r, c| {
            Complex64::new((r + c + 1) as f64, (r as f64) - (c as f64))
        });
        let prod = tensor.mode_product(1, u.view()).unwrap();

        assert_eq!(prod.shape(), &[2, 2, 2]);
        assert!(prod.frobenius_norm() > 0.0);
    }

    #[test]
    fn miri_smoke_tucker_cp_tt() {
        let tensor = Tensor::from_fn(&[2, 2, 2], |idx| {
            1.0_f64 / (1.0 + (idx[0] + idx[1] + idx[2]) as f64)
        });

        let tucker = st_hosvd(&tensor, TuckerOptions::default().with_tolerance(1e-12)).unwrap();
        let tucker_recon = tucker.reconstruct().unwrap();

        let (cp, report) = cp_als(
            &tensor,
            CpAlsOptions::new(2).with_max_iters(10).with_rtol(1e-8),
        )
        .unwrap();
        let cp_recon = cp.reconstruct().unwrap();

        let tt = tt_svd(&tensor, TtOptions::default().with_tolerance(1e-12)).unwrap();
        let doubled = tt.add(&tt).unwrap();
        let rounded = doubled
            .round(TtOptions::default().with_tolerance(1e-12))
            .unwrap();
        let tt_val = rounded.eval(&[1, 0, 1]).unwrap();
        let tt_norm = rounded.frobenius_norm().unwrap();
        let tt_dot = tt.dot(&rounded).unwrap();

        assert!(tensor.relative_error(&tucker_recon).unwrap() <= 1e-11);
        assert!(report.relative_error.is_finite());
        assert_eq!(cp_recon.shape(), tensor.shape());
        assert!((tt_val - 2.0 * tensor[&[1, 0, 1][..]]).abs() < 1e-11);
        assert!((tt_norm - 2.0 * tensor.frobenius_norm()).abs() < 1e-11);
        assert!((tt_dot - 2.0 * tensor.inner_product(&tensor).unwrap()).abs() < 1e-11);
        assert!(rounded.internal_ranks().iter().all(|&r| r <= 2));
        assert_eq!(tt.shape(), vec![2, 2, 2]);
    }
}

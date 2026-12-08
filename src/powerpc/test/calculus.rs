//! The AltiVec calculus kernels against the portable path, bit for bit, plus
//! the subnormal guard.

use super::*;
use std::vec::Vec;

fn tiers() -> Vec<Option<Altivec>> {
    std::vec![None, Altivec::detect()]
}

crate::calculus::test_arch::calculus_arch_tests!(tiers());

/// Values that AltiVec may flush (subnormal products, zero arguments,
/// subnormal coefficients) still give the scalar bits.
#[test]
fn poly_f32_keeps_the_scalar_bits_near_the_subnormal_range() {
    let x: Vec<f32> = (0..37)
        .map(|i| [0.0, 1e-20, -3e-25, 0.5, 2.0][i % 5])
        .collect();
    for c in [
        &[1e-20f32, 1e-20, 1e-20][..],
        &[1.0, 1e-39, 2.0],
        &[0.5, 1.5, -2.0],
    ] {
        let (mut wp, mut wd) = (std::vec![0f32; x.len()], std::vec![0f32; x.len()]);
        let (mut p, mut d) = (std::vec![0f32; x.len()], std::vec![0f32; x.len()]);
        for fused in [false, true] {
            if fused {
                crate::calculus::poly_eval_deriv_f32_fma(c, &x, &mut wp, &mut wd);
                poly_eval_deriv_f32_fma_with(hw(), c, &x, &mut p, &mut d);
            } else {
                crate::calculus::poly_eval_deriv_f32(c, &x, &mut wp, &mut wd);
                poly_eval_deriv_f32_with(hw(), c, &x, &mut p, &mut d);
            }
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                (bits(&p), bits(&d)),
                (bits(&wp), bits(&wd)),
                "{c:?} fused={fused}"
            );
        }
    }
}

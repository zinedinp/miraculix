//! AArch64 kernels for `crate::calculus`: polynomial values on slices (Neon
//! `f32x4` / `f64x2`, unfused `fmul`+`fadd` or fused `fmla`) and the 16-lane
//! integration sums (8 `f64x2` vectors), behind
//! `aarch64::reduce::{poly_eval_f64, .., simpson_f32}`. `None` runs the
//! scalar path (software `fma` for the fused family).

use super::ops::neon::neon::Neon;
use crate::calculus::integrate::{
    Sums, cumulative_scalar, cumulative_scan, lane_sums, sums_scalar,
};
use crate::calculus::slices::poly_slices;
use crate::lanes::Elem;

macro_rules! poly_kernels {
    ($with:ident, $t:ty, $neon:ident, $s:ident, $sf:ident) => {
        pub(crate) fn $with<const F: bool, const D: bool>(
            neon: Option<Neon>,
            c: &[$t],
            x: &[$t],
            p: &mut [$t],
            d: &mut [$t],
        ) {
            #[target_feature(enable = "neon")]
            fn k<const F: bool, const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                if F {
                    poly_slices!(crate::aarch64::poly::$neon; fused, D; c, x, p, d);
                } else {
                    poly_slices!(crate::aarch64::poly::$neon; plain, D; c, x, p, d);
                }
            }
            match (F, neon) {
                // SAFETY: `Some` only with a `Neon` token.
                (_, Some(_)) => unsafe { k::<F, D>(c, x, p, d) },
                (true, None) => poly_slices!(crate::poly::$sf; fused, D; c, x, p, d),
                (false, None) => poly_slices!(crate::poly::$s; plain, D; c, x, p, d),
            }
        }
    };
}
poly_kernels!(poly_with_f64, f64, neon_f64, f64s, f64s_fma);
poly_kernels!(poly_with_f32, f32, neon_f32, f32s, f32s_fma);

/// The 16-lane sums (`f64` lanes).
pub(crate) fn sums_with<T: Elem, const COMP: bool>(neon: Option<Neon>, a: &[T]) -> Sums {
    #[target_feature(enable = "neon")]
    fn k<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
        lane_sums!(crate::aarch64::poly::neon_f64; COMP; a)
    }
    match neon {
        // SAFETY: as above.
        Some(_) => unsafe { k::<T, COMP>(a) },
        None => sums_scalar::<T, COMP>(a),
    }
}

/// `shift_up` (see `cumulative_scan!`) over `neon_f64`.
#[allow(dead_code, reason = "a binding is a complete op set")]
mod scan {
    pub(crate) use crate::aarch64::poly::neon_f64::*;
    use core::arch::aarch64::*;
    /// `s` = 1: `[prev[1], v[0]]` (`ext`).
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn shift_up(prev: float64x2_t, v: float64x2_t, _s: usize) -> float64x2_t {
        vextq_f64::<1>(prev, v)
    }
}

/// The cumulative trapezoid (`crate::calculus::integrate::cumulative_scan!`).
pub(crate) fn cumulative_with<T: Elem, const COMP: bool>(
    neon: Option<Neon>,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    #[target_feature(enable = "neon")]
    fn k<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan; COMP; y, h, out);
    }
    match neon {
        // SAFETY: as above.
        Some(_) => unsafe { k::<T, COMP>(y, h, out) },
        None => cumulative_scalar::<T, COMP>(y, h, out),
    }
}

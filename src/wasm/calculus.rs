//! wasm kernels for `crate::calculus`: polynomial values on slices (simd128
//! `f32x4` / `f64x2`; unfused `mul` + `add`, fused with the software `fma` in
//! lanes), the 16-lane integration sums and the cumulative trapezoid (8
//! `f64x2` vectors), behind `wasm::reduce::{poly_eval_f64, ..}`. `None`
//! runs the scalar path.

use core::arch::wasm32::*;

use super::ops::simd128::Simd128;
use crate::calculus::integrate::{
    Sums, cumulative_scalar, cumulative_scan, lane_sums, sums_scalar,
};
use crate::calculus::slices::poly_slices;
use crate::lanes::Elem;

macro_rules! poly_kernels {
    ($with:ident, $t:ty, $plain:ident, $soft:ident, $s:ident, $sf:ident) => {
        pub(crate) fn $with<const F: bool, const D: bool>(
            simd: Option<Simd128>,
            c: &[$t],
            x: &[$t],
            p: &mut [$t],
            d: &mut [$t],
        ) {
            #[target_feature(enable = "simd128")]
            fn k<const F: bool, const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                if F {
                    poly_slices!(crate::wasm::poly::$soft; fused, D; c, x, p, d);
                } else {
                    poly_slices!(crate::wasm::poly::$plain; plain, D; c, x, p, d);
                }
            }
            match (F, simd) {
                // `Some` only with a `Simd128` token (safe to call on wasm).
                (_, Some(_)) => k::<F, D>(c, x, p, d),
                (true, None) => poly_slices!(crate::poly::$sf; fused, D; c, x, p, d),
                (false, None) => poly_slices!(crate::poly::$s; plain, D; c, x, p, d),
            }
        }
    };
}
poly_kernels!(
    poly_with_f64,
    f64,
    simd128_f64,
    simd128_f64_soft,
    f64s,
    f64s_fma
);
poly_kernels!(
    poly_with_f32,
    f32,
    simd128_f32,
    simd128_f32_soft,
    f32s,
    f32s_fma
);

/// The 16-lane sums (`f64` lanes).
pub(crate) fn sums_with<T: Elem, const COMP: bool>(simd: Option<Simd128>, a: &[T]) -> Sums {
    #[target_feature(enable = "simd128")]
    fn k<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
        lane_sums!(crate::wasm::poly::simd128_f64; COMP; a)
    }
    match simd {
        Some(_) => k::<T, COMP>(a),
        None => sums_scalar::<T, COMP>(a),
    }
}

/// `shift_up` (see `cumulative_scan!`) over `simd128_f64`.
#[allow(dead_code, reason = "a binding is a complete op set")]
mod scan {
    use super::*;
    pub(crate) use crate::wasm::poly::simd128_f64::*;
    /// `s` = 1: `[prev[1], v[0]]`.
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn shift_up(prev: v128, v: v128, _s: usize) -> v128 {
        i64x2_shuffle::<1, 2>(prev, v)
    }
}

/// The cumulative trapezoid (`crate::calculus::integrate::cumulative_scan!`).
pub(crate) fn cumulative_with<T: Elem, const COMP: bool>(
    simd: Option<Simd128>,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    #[target_feature(enable = "simd128")]
    fn k<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan; COMP; y, h, out);
    }
    match simd {
        Some(_) => k::<T, COMP>(y, h, out),
        None => cumulative_scalar::<T, COMP>(y, h, out),
    }
}

//! wasm bindings for the circle functions (`crate::circle`): simd128 lane
//! ops over `wasm::poly::simd128_f64`, the kernels, and the dispatchers
//! behind `wasm::reduce::{sin_f64, .., wrap_f32}`.
//!
//! The unfused family runs on `f64x2` with `f64x2_mul` / `f64x2_add`; the
//! fused family on `f64x2` with the software `fma` in lanes
//! (`wasm::softfma`; relaxed-simd's `relaxed_madd` may or may not fuse, so
//! it cannot give the fused bits). Without simd128 (`None`) the scalar path
//! runs. `f32` slices run in `f64` lanes (`trig_eval_f32!`).

use core::arch::wasm32::*;

use super::ops::simd128::Simd128;
use crate::circle::Angle;
use crate::circle::scalar::{self, Elem};
use crate::circle::slices::{trig_slices, wrap_slices};

/// Lane ops (see `crate::circle::scalar::lanes`) over a simd128 `f64x2`
/// binding; masks are `v128` (all ones or zero per lane).
macro_rules! lanes_simd128 {
    ($name:ident, $base:ident) => {
        #[allow(dead_code, reason = "a binding is a complete op set")]
        mod $name {
            use super::*;
            #[allow(unused_imports, reason = "the full op set")]
            pub(crate) use crate::wasm::poly::$base::*;
            crate::lanes::part_io!("simd128");
            pub(crate) type M = v128;
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn abs(v: v128) -> v128 {
                f64x2_abs(v)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn neg(v: v128) -> v128 {
                f64x2_neg(v)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn and_sign(v: v128) -> v128 {
                v128_and(v, f64x2_splat(-0.0))
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn eq(a: v128, b: v128) -> M {
                f64x2_eq(a, b)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn ge(a: v128, b: v128) -> M {
                f64x2_ge(a, b)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn lt(a: v128, b: v128) -> M {
                f64x2_lt(a, b)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn not_lt(a: v128, b: v128) -> M {
                v128_not(f64x2_lt(a, b))
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn mand(a: M, b: M) -> M {
                v128_and(a, b)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn mxor(a: M, b: M) -> M {
                v128_xor(a, b)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn select(m: M, yes: v128, no: v128) -> v128 {
                v128_bitselect(yes, no, m)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn any(m: M) -> bool {
                v128_any_true(m)
            }
            #[inline]
            #[target_feature(enable = "simd128")]
            pub(crate) fn quad(big: v128) -> (M, M) {
                let zero = i64x2_splat(0);
                (
                    i64x2_ne(v128_and(big, i64x2_splat(1)), zero),
                    i64x2_ne(v128_and(big, i64x2_splat(2)), zero),
                )
            }
            #[inline]
            pub(crate) fn rem_pow2(_: v128, _: f64) -> Option<v128> {
                None
            }
        }
    };
}
lanes_simd128!(plain_lanes, simd128_f64);
lanes_simd128!(soft_lanes, simd128_f64_soft);

#[target_feature(enable = "simd128")]
fn trig_simd128<T: Elem, const F: bool, const S: bool, const C: bool, const RAD: bool>(
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    if F {
        trig_slices!(soft_lanes; fused, F, S, C, RAD; a, unit, sin, cos);
    } else {
        trig_slices!(plain_lanes; plain, F, S, C, RAD; a, unit, sin, cos);
    }
}

#[target_feature(enable = "simd128")]
fn wrap_simd128<T: Elem, const RAD: bool>(a: &[T], unit: Angle, out: &mut [T]) {
    wrap_slices!(plain_lanes; RAD; a, unit, out);
}

/// sin / cos dispatcher (lengths checked by the caller).
pub(crate) fn trig_with<T: Elem, const F: bool, const S: bool, const C: bool>(
    simd: Option<Simd128>,
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    match simd {
        // `Some` only with a `Simd128` token: simd128 compiled in or switched
        // on by the host for an engine that runs it. (wasm `target_feature`
        // functions are safe to call.)
        Some(_) if unit == Angle::Radians => trig_simd128::<T, F, S, C, true>(a, unit, sin, cos),
        Some(_) => trig_simd128::<T, F, S, C, false>(a, unit, sin, cos),
        None => scalar::trig_slice::<T, F, S, C>(a, unit, sin, cos),
    }
}

/// `wrap` dispatcher.
pub(crate) fn wrap_with<T: Elem>(simd: Option<Simd128>, a: &[T], unit: Angle, out: &mut [T]) {
    match simd {
        Some(_) if unit == Angle::Radians => wrap_simd128::<T, true>(a, unit, out),
        Some(_) => wrap_simd128::<T, false>(a, unit, out),
        None => scalar::wrap_slice(a, unit, out),
    }
}

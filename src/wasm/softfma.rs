//! The software `fma` in simd128 lanes (see `crate::poly::softfma`): the
//! `fma` of the `wasm::poly` bindings `simd128_*_soft`, which serve the
//! `fused` families (wasm has no FMA: relaxed-simd's `relaxed_madd` may or
//! may not fuse). Bit-identical to the scalar software `fma` and `mul_add`.

use core::arch::wasm32::*;

use crate::poly::softfma::{fma_lanes, soft_fma_f32_wide, soft_fma_f64};

/// The ops `soft_fma_f64!` needs, on `f64x2` (masks are full lanes).
#[allow(dead_code, reason = "a binding is a complete op set")]
mod ops {
    use super::*;
    pub(crate) use crate::wasm::poly::simd128_f64::*;
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn abs(v: v128) -> v128 {
        f64x2_abs(v)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn min(a: v128, b: v128) -> v128 {
        f64x2_min(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn max(a: v128, b: v128) -> v128 {
        f64x2_max(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn eq(a: v128, b: v128) -> v128 {
        f64x2_eq(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn lt(a: v128, b: v128) -> v128 {
        f64x2_lt(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn gt(a: v128, b: v128) -> v128 {
        f64x2_gt(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn le(a: v128, b: v128) -> v128 {
        f64x2_le(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn ge(a: v128, b: v128) -> v128 {
        f64x2_ge(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn or(a: v128, b: v128) -> v128 {
        v128_or(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn xor(a: v128, b: v128) -> v128 {
        v128_xor(a, b)
    }
    /// `!a & b` (wasm's `v128_andnot(x, y)` is `x & !y`).
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn andnot(a: v128, b: v128) -> v128 {
        v128_andnot(b, a)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn select(m: v128, yes: v128, no: v128) -> v128 {
        v128_bitselect(yes, no, m)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn all(m: v128) -> bool {
        i64x2_all_true(m)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn iadd(a: v128, b: v128) -> v128 {
        i64x2_add(a, b)
    }
    #[inline]
    #[target_feature(enable = "simd128")]
    pub(crate) fn isub(a: v128, b: v128) -> v128 {
        i64x2_sub(a, b)
    }
    #[target_feature(enable = "simd128")]
    pub(crate) fn fallback(a: v128, b: v128, c: v128) -> v128 {
        load(&fma_lanes(store(a), store(b), store(c)))
    }
}

/// `fma(a, b, c)` in two `f64` lanes, correctly rounded.
#[inline]
#[target_feature(enable = "simd128")]
pub(crate) fn fma_f64(a: v128, b: v128, c: v128) -> v128 {
    soft_fma_f64!(ops; ops::fallback; a, b, c)
}

/// `fma(a, b, c)` in four `f32` lanes (two `f64` halves), correctly rounded.
#[inline]
#[target_feature(enable = "simd128")]
pub(crate) fn fma_f32(a: v128, b: v128, c: v128) -> v128 {
    let rl = soft_fma_f32_wide!(ops;
        f64x2_promote_low_f32x4(a), f64x2_promote_low_f32x4(b), f64x2_promote_low_f32x4(c));
    let (a, b, c) = (
        i32x4_shuffle::<2, 3, 2, 3>(a, a),
        i32x4_shuffle::<2, 3, 2, 3>(b, b),
        i32x4_shuffle::<2, 3, 2, 3>(c, c),
    );
    let rh = soft_fma_f32_wide!(ops;
        f64x2_promote_low_f32x4(a), f64x2_promote_low_f32x4(b), f64x2_promote_low_f32x4(c));
    i32x4_shuffle::<0, 1, 4, 5>(f32x4_demote_f64x2_zero(rl), f32x4_demote_f64x2_zero(rh))
}

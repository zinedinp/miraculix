//! AArch64 bindings for [`crate::poly::poly!`]: Neon `f32x4` and `f64x2`,
//! both with `fused` (`fmla`, one rounding).

use core::arch::aarch64::*;

#[cfg(test)]
use super::ops::neon::neon::Neon;

crate::poly::poly_binding! {
    mod neon_f32: float32x4_t, f32, 4, "neon";
    splat = vdupq_n_f32, add = vaddq_f32, sub = vsubq_f32, mul = vmulq_f32,
    load = |p| vld1q_f32(p), store = |p, v| vst1q_f32(p, v),
    available = Neon::detect().is_some(),
    fma = |a, b, c| vfmaq_f32(c, a, b),
}
crate::poly::poly_binding! {
    mod neon_f64: float64x2_t, f64, 2, "neon";
    splat = vdupq_n_f64, add = vaddq_f64, sub = vsubq_f64, mul = vmulq_f64,
    load = |p| vld1q_f64(p), store = |p, v| vst1q_f64(p, v),
    available = Neon::detect().is_some(),
    fma = |a, b, c| vfmaq_f64(c, a, b),
}

#[cfg(test)]
#[path = "test/poly.rs"]
mod tests;

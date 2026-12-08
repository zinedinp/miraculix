//! AArch32 bindings for [`crate::poly::poly!`]: Neon `f32x4` (`neon_f32`)
//! and Neon + VFPv4 with `fused` (`neon_vfp4_f32`, `vfma.f32`). ARMv7 Neon
//! has no `f64` vectors, so `f64` polynomials use the scalar `crate::poly::f64s`.
//!
//! ARMv7 Neon float arithmetic always flushes subnormals to zero (and rounds
//! to nearest only), so these bindings match the scalar forms bit for bit
//! only while no input, coefficient or intermediate is subnormal.
//!
//! Same gate as `ops::neon`: `nightly-arm-neon` and a `v7` baseline.

use crate::arm_shared::simd_arch::*;

#[cfg(test)]
use super::ops::neon::Neon;
#[cfg(test)]
use super::ops::vfpv4neon::Vfpv4Neon;

crate::poly::poly_binding! {
    mod neon_f32: float32x4_t, f32, 4, "neon,v7";
    splat = vdupq_n_f32, add = vaddq_f32, sub = vsubq_f32, mul = vmulq_f32,
    load = |p| vld1q_f32(p), store = |p, v| vst1q_f32(p, v),
    available = Neon::detect().is_some(),
}
crate::poly::poly_binding! {
    mod neon_vfp4_f32: float32x4_t, f32, 4, "neon,v7,vfp4";
    splat = vdupq_n_f32, add = vaddq_f32, sub = vsubq_f32, mul = vmulq_f32,
    load = |p| vld1q_f32(p), store = |p, v| vst1q_f32(p, v),
    available = Vfpv4Neon::detect().is_some(),
    fma = |a, b, c| vfmaq_f32(c, a, b),
}

#[cfg(test)]
#[path = "test/poly.rs"]
mod tests;

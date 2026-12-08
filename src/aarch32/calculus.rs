//! `crate::calculus` on ARMv7 Neon, with `_with(tier, ..)` forms taking
//! `Option<Neon>` (`None`: the portable scalar path). The same bits as
//! `crate::calculus` on every tier.
//!
//! | Kernel | Neon |
//! |---|---|
//! | `poly_eval_f32*`, unfused | `f32x4` `vmul` + `vadd` |
//! | `poly_eval_f32*_fma` | `f32x4` `vfma` with VFPv4 (`Vfpv4Neon`), else the scalar software `fma` |
//! | `poly_eval_f64*`, trapezoid, Simpson, cumulative | scalar |
//!
//! ARMv7 Neon has no `f64` vectors, and the sums and the cumulative trapezoid
//! run in `f64` lanes, so those stay scalar; so do `sin` / `cos` / `wrap`
//! (`crate::circle`), which need `f64` lanes for `f32` too. Neon flushes
//! subnormals to zero, so the `f32` kernels are guarded
//! (`poly_slices_ftz!`): a vector that meets a value below `f32::MIN_POSITIVE`
//! (including zero) or a NaN is redone in scalar, and a subnormal
//! coefficient sends the whole call to the scalar path.

use super::ops::neon::Neon;
use super::ops::vfpv4neon::Vfpv4Neon;
use crate::calculus::integrate::{Sums, cumulative_scalar, sums_scalar};
use crate::calculus::slices::{poly_slices, poly_slices_ftz};
use crate::lanes::Elem;

/// The tracker of `poly_slices_ftz!` over an `aarch32::poly` binding: the
/// lane-wise minimum of `|v|`. `vminq_f32` makes a lane NaN once a NaN
/// meets it, which would hide an earlier flushed value (a subnormal `x`
/// flushed to 0, then `inf * 0`: NaN where the scalar path has an
/// infinity), so `flagged` treats NaN as flagged: any lane not `>=
/// MIN_POSITIVE`. A vector with a NaN anywhere is redone in scalar.
macro_rules! ftz_ops {
    ($name:ident, $base:ident, $feat:literal) => {
        #[allow(dead_code, reason = "a binding is a complete op set")]
        mod $name {
            pub(crate) use crate::aarch32::poly::$base::*;
            use crate::arm_shared::simd_arch::*;
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) fn track_init(v: float32x4_t) -> float32x4_t {
                vabsq_f32(v)
            }
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) fn track(lo: float32x4_t, v: float32x4_t) -> float32x4_t {
                vminq_f32(lo, vabsq_f32(v))
            }
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) fn flagged(lo: float32x4_t) -> bool {
                // All ones in the lanes that are fine; a NaN compares false.
                let m = vcgeq_f32(lo, vdupq_n_f32(f32::MIN_POSITIVE));
                let p = vpmin_u32(vget_low_u32(m), vget_high_u32(m));
                vget_lane_u32::<0>(vpmin_u32(p, p)) == 0
            }
        }
    };
}
ftz_ops!(plain_ops, neon_f32, "neon,v7");
ftz_ops!(fused_ops, neon_vfp4_f32, "neon,v7,vfp4");

/// `f32` polynomial values (see the module docs).
pub(crate) fn poly_with_f32<const F: bool, const D: bool>(
    neon: Option<Neon>,
    c: &[f32],
    x: &[f32],
    p: &mut [f32],
    d: &mut [f32],
) {
    #[target_feature(enable = "neon,v7")]
    fn kp<const D: bool>(c: &[f32], x: &[f32], p: &mut [f32], d: &mut [f32]) {
        poly_slices_ftz!(plain_ops, crate::poly::f32s; plain, D; c, x, p, d);
    }
    #[target_feature(enable = "neon,v7,vfp4")]
    fn kf<const D: bool>(c: &[f32], x: &[f32], p: &mut [f32], d: &mut [f32]) {
        poly_slices_ftz!(fused_ops, crate::poly::f32s_fma; fused, D; c, x, p, d);
    }
    match (F, neon) {
        // SAFETY: `Some` only with a `Neon` token (and `Vfpv4Neon` checked
        // for the fused kernel).
        (false, Some(_)) => unsafe { kp::<D>(c, x, p, d) },
        (true, Some(_)) if Vfpv4Neon::detect().is_some() => unsafe { kf::<D>(c, x, p, d) },
        (true, _) => poly_slices!(crate::poly::f32s_fma; fused, D; c, x, p, d),
        (false, None) => poly_slices!(crate::poly::f32s; plain, D; c, x, p, d),
    }
}

/// `f64` polynomial values: scalar (no `f64` vectors).
pub(crate) fn poly_with_f64<const F: bool, const D: bool>(
    _: Option<Neon>,
    c: &[f64],
    x: &[f64],
    p: &mut [f64],
    d: &mut [f64],
) {
    if F {
        poly_slices!(crate::poly::f64s_fma; fused, D; c, x, p, d);
    } else {
        poly_slices!(crate::poly::f64s; plain, D; c, x, p, d);
    }
}

/// The 16-lane sums: scalar (`f64` lanes).
pub(crate) fn sums_with<T: Elem, const COMP: bool>(_: Option<Neon>, a: &[T]) -> Sums {
    sums_scalar::<T, COMP>(a)
}

/// The cumulative trapezoid: scalar (`f64` lanes).
pub(crate) fn cumulative_with<T: Elem, const COMP: bool>(
    _: Option<Neon>,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    cumulative_scalar::<T, COMP>(y, h, out);
}

fn hw() -> Option<Neon> {
    Neon::detect()
}

crate::calculus::slices::calculus_api!(
    tier = Option<Neon>,
    best = hw(),
    poly64 = poly_with_f64,
    poly32 = poly_with_f32,
    sums = sums_with,
    cumulative = cumulative_with,
    fused_tiers = "VFPv4 `vfma` for `f32`"
);

#[cfg(test)]
#[path = "test/calculus.rs"]
mod tests;

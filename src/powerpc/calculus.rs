//! `crate::calculus` on AltiVec, with `_with(tier, ..)` forms taking
//! `Option<Altivec>` (`None`: the portable scalar path). The same bits as
//! `crate::calculus` on every tier.
//!
//! | Kernel | AltiVec |
//! |---|---|
//! | `poly_eval_f32*`, unfused | `f32x4` `vec_mul` + `vec_add` |
//! | `poly_eval_f32*_fma` | `f32x4` `vmaddfp` (one rounding) |
//! | `poly_eval_f64*`, trapezoid, Simpson, cumulative | scalar |
//!
//! `core::arch` has no `f64` vector arithmetic for PowerPC (VSX `f64` is
//! not exposed), and the sums and the cumulative trapezoid run in `f64`
//! lanes, so those stay scalar; so do `sin` / `cos` / `wrap`
//! (`crate::circle`), which need `f64` lanes for `f32` too. AltiVec flushes
//! subnormals when `VSCR[NJ] = 1`, so the `f32` kernels are guarded
//! (`poly_slices_ftz!`): a vector that meets a value below `f32::MIN_POSITIVE`
//! (including zero) is redone in scalar, and a subnormal coefficient sends
//! the whole call to the scalar path. The bits then do not depend on `NJ`.

use super::ops::altivec::Altivec;
use crate::calculus::integrate::{Sums, cumulative_scalar, sums_scalar};
use crate::calculus::slices::{poly_slices, poly_slices_ftz};
use crate::lanes::Elem;

/// The tracker of `poly_slices_ftz!` over `altivec_f32`: a flag, set by a
/// predicate compare (`vcmpgtfp.`) per value (`core::arch` has no float
/// `vec_min` / `vec_cmpgt` for PowerPC).
#[allow(dead_code, reason = "a binding is a complete op set")]
mod ops {
    pub(crate) use crate::powerpc::poly::altivec_f32::*;
    use core::arch::powerpc64::{vec_abs, vec_any_lt, vec_splats, vector_float};
    #[inline]
    #[target_feature(enable = "altivec")]
    pub(crate) fn track_init(v: vector_float) -> bool {
        track(false, v)
    }
    #[inline]
    #[target_feature(enable = "altivec")]
    pub(crate) fn track(lo: bool, v: vector_float) -> bool {
        // SAFETY: AltiVec is enabled on this function.
        lo | unsafe { vec_any_lt(vec_abs(v), vec_splats(f32::MIN_POSITIVE)) }
    }
    #[inline]
    pub(crate) fn flagged(lo: bool) -> bool {
        lo
    }
}

/// `f32` polynomial values (see the module docs).
pub(crate) fn poly_with_f32<const F: bool, const D: bool>(
    altivec: Option<Altivec>,
    c: &[f32],
    x: &[f32],
    p: &mut [f32],
    d: &mut [f32],
) {
    #[target_feature(enable = "altivec")]
    fn k<const F: bool, const D: bool>(c: &[f32], x: &[f32], p: &mut [f32], d: &mut [f32]) {
        if F {
            poly_slices_ftz!(ops, crate::poly::f32s_fma; fused, D; c, x, p, d);
        } else {
            poly_slices_ftz!(ops, crate::poly::f32s; plain, D; c, x, p, d);
        }
    }
    match (F, altivec) {
        // SAFETY: `Some` only with an `Altivec` token.
        (_, Some(_)) => unsafe { k::<F, D>(c, x, p, d) },
        (true, None) => poly_slices!(crate::poly::f32s_fma; fused, D; c, x, p, d),
        (false, None) => poly_slices!(crate::poly::f32s; plain, D; c, x, p, d),
    }
}

/// `f64` polynomial values: scalar (no `f64` vectors).
pub(crate) fn poly_with_f64<const F: bool, const D: bool>(
    _: Option<Altivec>,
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
pub(crate) fn sums_with<T: Elem, const COMP: bool>(_: Option<Altivec>, a: &[T]) -> Sums {
    sums_scalar::<T, COMP>(a)
}

/// The cumulative trapezoid: scalar (`f64` lanes).
pub(crate) fn cumulative_with<T: Elem, const COMP: bool>(
    _: Option<Altivec>,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    cumulative_scalar::<T, COMP>(y, h, out);
}

fn hw() -> Option<Altivec> {
    Altivec::detect()
}

crate::calculus::slices::calculus_api!(
    tier = Option<Altivec>,
    best = hw(),
    poly64 = poly_with_f64,
    poly32 = poly_with_f32,
    sums = sums_with,
    cumulative = cumulative_with,
    fused_tiers = "AltiVec `vmaddfp` for `f32`"
);

#[cfg(test)]
#[path = "test/calculus.rs"]
mod tests;

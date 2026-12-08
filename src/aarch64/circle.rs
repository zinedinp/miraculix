//! AArch64 bindings for the circle functions (`crate::circle`): Neon lane
//! ops over `x86::poly`'s sibling `aarch64::poly::neon_f64`, the kernels, and
//! the dispatchers behind `aarch64::reduce::{sin_f64, .., wrap_f32}`.
//!
//! Both families run on Neon (2 lanes): unfused with `fmul`/`fadd`, fused
//! with `fmla`. Without Neon (`*-softfloat` targets, `None`) the scalar path
//! runs, with the software `fma` for the fused family. `f32` slices run the
//! `f64` kernels.
//!
//! TODO(sve): SVE has trig helpers, `FTSMUL` / `FTSSEL` / `FTMAD`
//! (`svtsmul`, `svtssel`, `svtmad`): `FTMAD` evaluates sin/cos polynomials
//! with coefficients built into the instruction, `FTSSEL` picks sin or cos
//! per quadrant. Those coefficients are not fdlibm's, so the bits differ:
//! that is a separate fast family (own names, own accuracy bound), not a
//! tier of these functions. The plumbing would go under
//! `src/aarch64/ops/sve` (SVE intrinsics, `Sve` token) with its own kernel
//! and dispatch arm here.

use core::arch::aarch64::*;

use super::ops::neon::neon::Neon;
use crate::circle::Angle;
use crate::circle::scalar::{self, Elem};
use crate::circle::slices::{trig_slices, wrap_slices};

/// Lane ops (see `crate::circle::scalar::lanes`) over `neon_f64`; masks are
/// `uint64x2_t` (all ones or zero per lane).
#[allow(dead_code, reason = "a binding is a complete op set")]
mod neon {
    use super::*;
    #[allow(unused_imports, reason = "the full op set")]
    pub(crate) use crate::aarch64::poly::neon_f64::*;
    pub(crate) type M = uint64x2_t;
    crate::lanes::part_io!("neon");
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn abs(v: float64x2_t) -> float64x2_t {
        vabsq_f64(v)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn neg(v: float64x2_t) -> float64x2_t {
        vnegq_f64(v)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn and_sign(v: float64x2_t) -> float64x2_t {
        vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(v), vdupq_n_u64(1 << 63)))
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn eq(a: float64x2_t, b: float64x2_t) -> M {
        vceqq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn ge(a: float64x2_t, b: float64x2_t) -> M {
        vcgeq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn lt(a: float64x2_t, b: float64x2_t) -> M {
        vcltq_f64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn not_lt(a: float64x2_t, b: float64x2_t) -> M {
        veorq_u64(vcltq_f64(a, b), vdupq_n_u64(u64::MAX))
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn mand(a: M, b: M) -> M {
        vandq_u64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn mxor(a: M, b: M) -> M {
        veorq_u64(a, b)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn select(m: M, yes: float64x2_t, no: float64x2_t) -> float64x2_t {
        vbslq_f64(m, yes, no)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn any(m: M) -> bool {
        vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0
    }
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn quad(big: float64x2_t) -> (M, M) {
        let q = vreinterpretq_u64_f64(big);
        (vtstq_u64(q, vdupq_n_u64(1)), vtstq_u64(q, vdupq_n_u64(2)))
    }
    #[inline]
    pub(crate) fn rem_pow2(_: float64x2_t, _: f64) -> Option<float64x2_t> {
        None
    }
}

#[target_feature(enable = "neon")]
fn trig_neon<T: Elem, const F: bool, const S: bool, const C: bool, const RAD: bool>(
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    // TODO(sve): an `FTSMUL`/`FTSSEL`/`FTMAD` kernel would sit next to this
    // one as a separate family (other coefficients, other bits); see the
    // module docs.
    if F {
        trig_slices!(neon; fused, F, S, C, RAD; a, unit, sin, cos);
    } else {
        trig_slices!(neon; plain, F, S, C, RAD; a, unit, sin, cos);
    }
}

#[target_feature(enable = "neon")]
fn wrap_neon<T: Elem, const RAD: bool>(a: &[T], unit: Angle, out: &mut [T]) {
    wrap_slices!(neon; RAD; a, unit, out);
}

/// sin / cos dispatcher (lengths checked by the caller).
pub(crate) fn trig_with<T: Elem, const F: bool, const S: bool, const C: bool>(
    neon: Option<Neon>,
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    // TODO(sve): dispatch to the SVE trig family here once it exists; it
    // must stay a separate entry point (different bits), not replace `trig_neon`.
    match neon {
        // SAFETY: `Some` only with a `Neon` token, which only detection
        // (or the `neon` target feature) hands out.
        Some(_) if unit == Angle::Radians => unsafe {
            trig_neon::<T, F, S, C, true>(a, unit, sin, cos)
        },
        Some(_) => unsafe { trig_neon::<T, F, S, C, false>(a, unit, sin, cos) },
        None => scalar::trig_slice::<T, F, S, C>(a, unit, sin, cos),
    }
}

/// `wrap` dispatcher.
pub(crate) fn wrap_with<T: Elem>(neon: Option<Neon>, a: &[T], unit: Angle, out: &mut [T]) {
    match neon {
        // SAFETY: as in `trig_with`.
        Some(_) if unit == Angle::Radians => unsafe { wrap_neon::<T, true>(a, unit, out) },
        Some(_) => unsafe { wrap_neon::<T, false>(a, unit, out) },
        None => scalar::wrap_slice(a, unit, out),
    }
}

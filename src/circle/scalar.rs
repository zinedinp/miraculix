//! The scalar paths: one element at a time through the same macros the SIMD
//! kernels expand, the slow cases (`|x| >= lim`, inf, NaN) every kernel hands
//! back, and the slice loops for CPUs without a vector tier.

use super::Angle;
use super::units::{UNITS, exact_rem};

/// Lane ops beyond `crate::poly`'s arithmetic, which `trig_eval!` and
/// `wrap_eval!` need from a binding: `M` is a lane mask, and
///
/// - `abs`, `neg` (sign flip), `and_sign` (`+-0` with the sign of the lane),
/// - `eq`, `ge`, `lt` (ordered, false for NaN), `not_lt` (true for NaN),
/// - `mand`, `mxor`, `select(m, yes, no)`, `any`,
/// - `quad(big)`: bits 0 and 1 of the integer in `big`'s low mantissa,
/// - `rem_pow2(x, step)`: `Some(x - rint(x / step) * step)` (ties to even)
///   from one instruction for a power-of-two `step`, or `None` (every
///   binding but AVX-512DQ's), see `unit_rem!`,
///
/// Each arch module that has a SIMD tier (`x86::circle`, `aarch64::circle`)
/// implements these on its vectors; here they are on `f64` with `bool` masks.
pub(crate) mod lanes {
    macro_rules! scalar_lanes {
        ($(#[$meta:meta])* $name:ident, $base:path) => {
            $(#[$meta])*
            #[allow(dead_code, reason = "a binding is a complete op set; callers use part of it")]
            pub(crate) mod $name {
                #[allow(unused_imports, reason = "the full op set, used per caller")]
                pub(crate) use $base::*;
                pub(crate) type M = bool;
                #[inline]
                pub(crate) fn abs(v: f64) -> f64 {
                    v.abs()
                }
                #[inline]
                pub(crate) fn neg(v: f64) -> f64 {
                    -v
                }
                #[inline]
                pub(crate) fn and_sign(v: f64) -> f64 {
                    f64::from_bits(v.to_bits() & $crate::circle::reduce::SIGN)
                }
                #[inline]
                pub(crate) fn eq(a: f64, b: f64) -> bool {
                    a == b
                }
                #[inline]
                pub(crate) fn ge(a: f64, b: f64) -> bool {
                    a >= b
                }
                #[inline]
                pub(crate) fn lt(a: f64, b: f64) -> bool {
                    a < b
                }
                #[inline]
                pub(crate) fn not_lt(a: f64, b: f64) -> bool {
                    a.partial_cmp(&b) != Some(core::cmp::Ordering::Less)
                }
                #[inline]
                pub(crate) fn mand(a: bool, b: bool) -> bool {
                    a & b
                }
                #[inline]
                pub(crate) fn mxor(a: bool, b: bool) -> bool {
                    a ^ b
                }
                #[inline]
                pub(crate) fn select(m: bool, yes: f64, no: f64) -> f64 {
                    if m { yes } else { no }
                }
                #[inline]
                pub(crate) fn any(m: bool) -> bool {
                    m
                }
                #[inline]
                pub(crate) fn quad(big: f64) -> (bool, bool) {
                    let q = big.to_bits();
                    (q & 1 == 1, q & 2 == 2)
                }
                #[inline]
                pub(crate) fn rem_pow2(_: f64, _: f64) -> Option<f64> {
                    None
                }
            }
        };
    }
    scalar_lanes!(
        /// Plain `f64`.
        plain,
        crate::poly::f64s
    );
    scalar_lanes!(
        /// `f64` with the software `fma`.
        fused,
        crate::poly::f64s_fma
    );
}

pub(crate) use crate::lanes::Elem;

/// `(sin, cos)` of `x` in `unit` below the unit's limit (finite).
#[inline]
fn trig_fast<const F: bool>(x: f64, unit: Angle) -> (f64, f64) {
    let (rad, u) = (unit == Angle::Radians, UNITS[unit as usize]);
    if F {
        super::kernel::trig_eval!(lanes::fused; fused; rad, u, x)
    } else {
        super::kernel::trig_eval!(lanes::plain; plain; rad, u, x)
    }
}

/// `(sin, cos)` of one element; `F` picks the fused family.
#[inline]
pub(crate) fn trig1<const F: bool>(x: f64, unit: Angle) -> (f64, f64) {
    if x.abs() < UNITS[unit as usize].lim {
        trig_fast::<F>(x, unit)
    } else {
        trig_slow::<F>(x, unit)
    }
}

/// [`trig1`] for an `f32` argument (the `f32` paths, `trig_eval_f32!`):
/// round the result to `f32`.
#[inline]
pub(crate) fn trig1_f32<const F: bool>(x: f64, unit: Angle) -> (f64, f64) {
    let u = UNITS[unit as usize];
    if x.abs() < u.lim {
        let rad = unit == Angle::Radians;
        if F {
            super::kernel::trig_eval_f32!(lanes::fused; fused; rad, u, x)
        } else {
            super::kernel::trig_eval_f32!(lanes::plain; plain; rad, u, x)
        }
    } else {
        trig_slow::<F>(x, unit)
    }
}

/// `|x| >= lim`, inf or NaN.
#[cold]
#[inline(never)]
pub(crate) fn trig_slow<const F: bool>(x: f64, unit: Angle) -> (f64, f64) {
    if !x.is_finite() {
        // inf * 0 = NaN; a NaN comes back (quieted).
        let nan = x * 0.0;
        return (nan, nan);
    }
    if unit == Angle::Radians {
        let (y0, y1, q) = super::reduce::reduce_large(x);
        let big = f64::from_bits(super::reduce::MAGIC.to_bits() + (q & 3));
        if F {
            super::kernel::circle_finish!(lanes::fused; fused; x, y0, y1, big)
        } else {
            super::kernel::circle_finish!(lanes::plain; plain; x, y0, y1, big)
        }
    } else {
        trig_fast::<F>(exact_rem(x, UNITS[unit as usize].period), unit)
    }
}

/// `wrap` of one element.
#[inline]
pub(crate) fn wrap1(x: f64, unit: Angle) -> f64 {
    let u = UNITS[unit as usize];
    if x.abs() < u.lim {
        super::wrap::wrap_eval!(lanes::plain; unit == Angle::Radians, u, x)
    } else {
        wrap_slow(x, unit)
    }
}

/// `|x| >= lim`, inf or NaN.
#[cold]
#[inline(never)]
pub(crate) fn wrap_slow(x: f64, unit: Angle) -> f64 {
    if !x.is_finite() {
        return x * 0.0;
    }
    let u = UNITS[unit as usize];
    if unit == Angle::Radians {
        let (y0, y1, q) = super::reduce::reduce_large(x);
        let big = f64::from_bits(super::reduce::MAGIC.to_bits() + (q & 3));
        super::wrap::wrap_rad_finish!(lanes::plain; x, y0, y1, big)
    } else {
        let r = exact_rem(x, u.period);
        super::wrap::wrap_eval!(lanes::plain; false, u, r)
    }
}

/// Writes `sin[i]` if `S`, `cos[i]` if `C`, for every `i` (the other output
/// may be empty).
pub(crate) fn trig_slice<T: Elem, const F: bool, const S: bool, const C: bool>(
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    for i in 0..a.len() {
        let (s, c) = if T::NARROW {
            trig1_f32::<F>(a[i].get(), unit)
        } else {
            trig1::<F>(a[i].get(), unit)
        };
        if S {
            sin[i] = T::put(s);
        }
        if C {
            cos[i] = T::put(c);
        }
    }
}

/// `out[i] = wrap(a[i])`.
pub(crate) fn wrap_slice<T: Elem>(a: &[T], unit: Angle, out: &mut [T]) {
    for (o, &x) in out.iter_mut().zip(a) {
        *o = T::put(wrap1(x.get(), unit));
    }
}

/// Redoes the lanes `i..i + n` that a SIMD kernel cannot handle (`|x| >=
/// lim`, inf, NaN). Cold: called only when a vector holds such a lane.
#[cold]
#[inline(never)]
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, reason = "called by the SIMD kernels")
)]
pub(crate) fn trig_fixup<T: Elem, const F: bool, const S: bool, const C: bool>(
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
    i: usize,
    n: usize,
) {
    let lim = UNITS[unit as usize].lim;
    for j in i..i + n {
        let x = a[j].get();
        if x.abs() >= lim || x.is_nan() {
            let (s, c) = trig_slow::<F>(x, unit);
            if S {
                sin[j] = T::put(s);
            }
            if C {
                cos[j] = T::put(c);
            }
        }
    }
}

/// [`trig_fixup`] for `wrap`.
#[cold]
#[inline(never)]
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, reason = "called by the SIMD kernels")
)]
pub(crate) fn wrap_fixup<T: Elem>(a: &[T], unit: Angle, out: &mut [T], i: usize, n: usize) {
    let lim = UNITS[unit as usize].lim;
    for j in i..i + n {
        let x = a[j].get();
        if x.abs() >= lim || x.is_nan() {
            out[j] = T::put(wrap_slow(x, unit));
        }
    }
}

//! Circle functions: angle units and constants, `sin` / `cos` / `sin_cos`
//! and `wrap` on slices.
//!
//! One file per concern:
//!
//! | File | Holds |
//! |---|---|
//! | `circle/consts.rs` | [`consts`]: π fractions and unit factors, correctly rounded, `f32` and `f64` |
//! | `circle/units.rs` | [`Angle`], [`convert_f64`] / [`convert_f32`], the exact reduction in a unit |
//! | `circle/wrap.rs` | `wrap` into `[-T/2, T/2)` |
//! | `circle/reduce.rs` | argument reduction by π/2: Cody-Waite, Payne-Hanek and its table |
//! | `circle/kernel.rs` | the fdlibm sin/cos kernels, quadrant and zero rules |
//! | `circle/scalar.rs` | the scalar paths and slow cases |
//! | `circle/slices.rs` | the slice loops and API generator the SIMD modules share |
//!
//! The SIMD versions live with their architecture (`x86::reduce`,
//! `aarch64::reduce`, built in `x86/circle.rs` and `aarch64/circle.rs` from
//! the macros here). The functions in this module are the portable scalar
//! path, available on every target, and give **the same bits** as the SIMD
//! ones (same operations, same order; the `_fma` ones use a correctly rounded
//! software `fma`, so they are slow but match the hardware FMA tiers).
//!
//! ```
//! use miraculix::circle::{self, Angle};
//! let deg = [0.0, 30.0, 90.0, 180.0, -180.0, 1e300];
//! let (mut s, mut c) = ([0.0; 6], [0.0; 6]);
//! circle::sin_cos_f64(&deg, Angle::Degrees, &mut s, &mut c);
//! assert_eq!((s[2], c[2]), (1.0, 0.0)); // exact at quarter turns
//! assert_eq!(s[3].to_bits(), 0f64.to_bits()); // sin(+180 deg) = +0
//! assert_eq!(s[4].to_bits(), (-0f64).to_bits()); // sin(-180 deg) = -0
//! let mut w = [0.0; 6];
//! circle::wrap_f64(&deg, Angle::Degrees, &mut w);
//! assert_eq!(&w[..5], &[0.0, 30.0, 90.0, -180.0, -180.0]);
//! ```

pub mod consts;
pub(crate) mod kernel;
pub(crate) mod reduce;
pub(crate) mod scalar;
pub(crate) mod slices;
pub(crate) mod units;
pub(crate) mod wrap;

pub use units::{Angle, convert_f32, convert_f64};

// The portable functions: the scalar path, and the only one on RISC-V,
// LoongArch, ARMv7 and PowerPC. TODO(rvv), TODO(lsx): a vector tier there
// needs the bindings and lane ops listed in `riscv/poly.rs` /
// `loongarch/poly.rs`. ARMv7 Neon and AltiVec have no `f64` vectors, and
// every circle kernel (the `f32` ones too) computes in `f64` lanes, so
// those stay scalar.
macro_rules! portable {
    ($t:ty, $f:literal, $note:literal, $sin:ident, $cos:ident, $sc:ident) => {
        #[doc = concat!("`out[i] = sin(a[i])` in `", stringify!($t), "`, the angle in `unit`; ",
                    $note, " Portable scalar code, the same bits as the SIMD version in ",
                    "`x86::reduce` / `aarch64::reduce`.\n\n# Panics\nIf `a.len() != out.len()`.")]
        pub fn $sin(a: &[$t], unit: Angle, out: &mut [$t]) {
            assert_eq!(a.len(), out.len());
            scalar::trig_slice::<$t, $f, true, false>(a, unit, out, &mut []);
        }
        #[doc = concat!("`out[i] = cos(a[i])` in `", stringify!($t), "`, the angle in `unit`; ",
                    $note, " Portable scalar code.\n\n# Panics\nIf `a.len() != out.len()`.")]
        pub fn $cos(a: &[$t], unit: Angle, out: &mut [$t]) {
            assert_eq!(a.len(), out.len());
            scalar::trig_slice::<$t, $f, false, true>(a, unit, &mut [], out);
        }
        #[doc = concat!("`sin[i]`, `cos[i]` of `a[i]` (`", stringify!($t), "`) in one pass; ",
                    $note, "\n\n# Panics\nIf `sin.len()` or `cos.len()` differs from `a.len()`.")]
        pub fn $sc(a: &[$t], unit: Angle, sin: &mut [$t], cos: &mut [$t]) {
            assert!(
                a.len() == sin.len() && a.len() == cos.len(),
                concat!(stringify!($sc), ": lengths {} {} {}"),
                a.len(),
                sin.len(),
                cos.len()
            );
            scalar::trig_slice::<$t, $f, true, true>(a, unit, sin, cos);
        }
    };
}

portable!(
    f64,
    false,
    "unfused, error < 1 ulp.",
    sin_f64,
    cos_f64,
    sin_cos_f64
);
portable!(
    f64,
    true,
    "fused family (software `fma`, slow).",
    sin_f64_fma,
    cos_f64_fma,
    sin_cos_f64_fma
);
portable!(
    f32,
    false,
    "computed in `f64`, error <= 0.5 + 2^-28 ulp.",
    sin_f32,
    cos_f32,
    sin_cos_f32
);
portable!(
    f32,
    true,
    "fused family (software `fma`, slow).",
    sin_f32_fma,
    cos_f32_fma,
    sin_cos_f32_fma
);

/// `out[i]` = `a[i]` wrapped into `[-T/2, T/2)` for the turn `T` of `unit`
/// (degrees `[-180, 180)`, radians `[-pi, pi)`, ...): exact for every unit
/// but radians, which round once. Portable scalar code; see
/// `x86::reduce::wrap_f64` for the full contract.
///
/// # Panics
/// If `a.len() != out.len()`.
pub fn wrap_f64(a: &[f64], unit: Angle, out: &mut [f64]) {
    assert_eq!(a.len(), out.len());
    scalar::wrap_slice(a, unit, out);
}

/// [`wrap_f64`] for `f32` (exact for every unit but radians).
///
/// # Panics
/// If `a.len() != out.len()`.
pub fn wrap_f32(a: &[f32], unit: Angle, out: &mut [f32]) {
    assert_eq!(a.len(), out.len());
    scalar::wrap_slice(a, unit, out);
}

#[cfg(test)]
#[path = "circle/test/arch.rs"]
pub(crate) mod test_arch;
#[cfg(test)]
#[path = "circle/test/trig.rs"]
pub(crate) mod trig_tests;
#[cfg(test)]
#[path = "circle/test/wrap.rs"]
mod wrap_tests;

//! Calculus kernels on slices, SIMD-shaped and nothing more: polynomial
//! values (and derivatives) at many points, coefficient differentiation and
//! integration, and integrals of sampled data (trapezoid, Simpson,
//! cumulative trapezoid). No symbolic math, adaptive quadrature, root
//! finding or ODEs.
//!
//! | File | Holds |
//! |---|---|
//! | `calculus/polynomial.rs` | coefficient derivative / antiderivative, scalar polynomial kernels |
//! | `calculus/integrate.rs` | the 16-lane sums, trapezoid, Simpson, cumulative trapezoid |
//! | `calculus/slices.rs` | the slice loop and API generator the SIMD modules share |
//!
//! The functions here are the portable scalar path (every target); the SIMD
//! versions with `_with(tier, ..)` forms are in `x86::reduce`,
//! `aarch64::reduce`, `wasm::reduce` (built in `<arch>/calculus.rs`),
//! `aarch32::calculus` and `powerpc::calculus`, and give the same bits. Polynomial evaluation uses `crate::poly`'s run-time
//! Horner forms (`horner_dyn`, `horner_dyn_d`), so the public functions live
//! here rather than next to the crate-internal macro.
//!
//! **Accuracy.** Horner's rule: `|p - p(x)| <= 2n u sum |c_k| |x|^k`
//! (`u = 2^-53` / `2^-24`; the fused form halves the rounding steps). The
//! derivative from `horner_dyn_d` obeys the same kind of bound with `n^2`.
//! Integration sums are bit-identical on every tier (fixed 16-lane order, see
//! `integrate.rs`), plain within `(n/16 + 16) u sum |y|` (times `h`),
//! compensated within about `2u |S|`. The cumulative trapezoid adds in one
//! fixed blocked order (16-element Hillis-Steele tree plus a carry, see
//! `integrate.rs`): bit-identical on every tier, `out[i]` within
//! `(i/16 + 5) u sum |d|` plain.
//!
//! ```
//! use miraculix::calculus::{self, Summation};
//! // p(x) = 1 + 2x + 3x^2 at three points, with p'.
//! let c = [1.0, 2.0, 3.0];
//! let (mut p, mut d) = ([0.0; 3], [0.0; 3]);
//! calculus::poly_eval_deriv_f64(&c, &[0.0, 1.0, 2.0], &mut p, &mut d);
//! assert_eq!((p, d), ([1.0, 6.0, 17.0], [2.0, 8.0, 14.0]));
//! // x^3 on [0, 1], 11 samples: Simpson is exact for cubics.
//! let y: Vec<f64> = (0..=10).map(|i| (i as f64 / 10.0).powi(3)).collect();
//! let s = calculus::simpson_f64(&y, 0.1, Summation::Compensated);
//! assert!((s - 0.25).abs() < 1e-15);
//! ```

pub(crate) mod integrate;
mod polynomial;
pub(crate) mod slices;

pub use polynomial::{
    poly_derivative_f32, poly_derivative_f64, poly_integral_f32, poly_integral_f64,
};

/// How the integration sums add: [`Plain`](Summation::Plain) (one add per
/// sample) or [`Compensated`](Summation::Compensated) (two-sum, the rounding
/// errors carried and added back; about 3x the additions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Summation {
    /// One rounding per addition.
    #[default]
    Plain,
    /// Knuth two-sum per addition, errors summed separately.
    Compensated,
}

/// The portable "tier": the scalar kernels. On RISC-V and LoongArch these
/// are the only kernels: TODO(rvv), TODO(lsx), see `riscv/poly.rs` and
/// `loongarch/poly.rs` for what a vector tier needs.
#[derive(Debug, Clone, Copy)]
struct Portable;

fn poly64<const F: bool, const D: bool>(
    _: Portable,
    c: &[f64],
    x: &[f64],
    p: &mut [f64],
    d: &mut [f64],
) {
    if F {
        polynomial::scalar_f64_fma::<D>(c, x, p, d);
    } else {
        polynomial::scalar_f64::<D>(c, x, p, d);
    }
}

fn poly32<const F: bool, const D: bool>(
    _: Portable,
    c: &[f32],
    x: &[f32],
    p: &mut [f32],
    d: &mut [f32],
) {
    if F {
        polynomial::scalar_f32_fma::<D>(c, x, p, d);
    } else {
        polynomial::scalar_f32::<D>(c, x, p, d);
    }
}

fn sums<T: crate::lanes::Elem, const COMP: bool>(_: Portable, a: &[T]) -> integrate::Sums {
    integrate::sums_scalar::<T, COMP>(a)
}

fn cumulative<T: crate::lanes::Elem, const COMP: bool>(
    _: Portable,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    integrate::cumulative_scalar::<T, COMP>(y, h, out);
}

mod portable {
    use super::{Portable, cumulative, poly32, poly64, sums};
    slices::calculus_api!(
        tier = Portable,
        best = Portable,
        poly64 = poly64,
        poly32 = poly32,
        sums = sums,
        cumulative = cumulative,
        fused_tiers = "software `fma` here"
    );
    use super::slices;
}

pub use portable::{
    cumulative_trapezoid_f32, cumulative_trapezoid_f64, poly_eval_deriv_f32,
    poly_eval_deriv_f32_fma, poly_eval_deriv_f64, poly_eval_deriv_f64_fma, poly_eval_f32,
    poly_eval_f32_fma, poly_eval_f64, poly_eval_f64_fma, simpson_f32, simpson_f64, trapezoid_f32,
    trapezoid_f64,
};

#[cfg(test)]
#[path = "calculus/test/arch.rs"]
pub(crate) mod test_arch;
#[cfg(test)]
#[path = "calculus/test/calculus.rs"]
mod tests;

//! Polynomials with coefficients known at run time: evaluation on slices
//! (`poly!`'s `horner_dyn` / `horner_dyn_d` forms, so every binding runs the
//! same operations), and differentiation / integration of the coefficients.
//!
//! Coefficients are lowest degree first: `c = [c0, c1, .., cn]` is
//! `c0 + c1 x + .. + cn x^n`.
//!
//! Differentiation and integration are plain loops: the arrays are short (a
//! few dozen coefficients at most), so a vector loop would not pay for its
//! setup, and integration divides, which is slow in vectors too. Each output
//! rounds once: `k * c[k]` (`k` is exact as a float below `2^53` / `2^24`) and
//! `c[k] / (k + 1)` (an IEEE division, correctly rounded; no reciprocal table,
//! which would round twice).

use crate::cast::Cast;

/// The plain-loop scalar slice kernel `poly_slices!` with binding `$b`.
macro_rules! scalar_poly {
    ($name:ident, $t:ty, $($b:ident)::+, $fam:ident) => {
        /// Scalar `poly_slices!` (value, and the derivative if `D`).
        pub(crate) fn $name<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
            super::slices::poly_slices!($($b)::+; $fam, D; c, x, p, d);
        }
    };
}
scalar_poly!(scalar_f64, f64, crate::poly::f64s, plain);
scalar_poly!(scalar_f64_fma, f64, crate::poly::f64s_fma, fused);
scalar_poly!(scalar_f32, f32, crate::poly::f32s, plain);
scalar_poly!(scalar_f32_fma, f32, crate::poly::f32s_fma, fused);

macro_rules! coeffs {
    ($t:ty, $deriv:ident, $integ:ident) => {
        #[doc = concat!("Coefficients of the derivative: `out[k] = (k + 1) * c[k + 1]` (`",
                            stringify!($t), "`), each rounded once.\n\n# Panics\n",
                            "If `out.len() != c.len().saturating_sub(1)`.")]
        pub fn $deriv(c: &[$t], out: &mut [$t]) {
            assert_eq!(
                out.len(),
                c.len().saturating_sub(1),
                concat!(stringify!($deriv), ": lengths")
            );
            for (k, o) in out.iter_mut().enumerate() {
                *o = (k + 1).nearest_as::<$t>() * c[k + 1];
            }
        }

        #[doc = concat!("Coefficients of the antiderivative with constant term `constant`: ",
                            "`out[0] = constant`, `out[k + 1] = c[k] / (k + 1)` (`", stringify!($t),
                            "`), each rounded once.\n\n# Panics\nIf `out.len() != c.len() + 1`.")]
        pub fn $integ(c: &[$t], constant: $t, out: &mut [$t]) {
            assert_eq!(
                out.len(),
                c.len() + 1,
                concat!(stringify!($integ), ": lengths")
            );
            out[0] = constant;
            for (k, &ck) in c.iter().enumerate() {
                out[k + 1] = ck / (k + 1).nearest_as::<$t>();
            }
        }
    };
}
coeffs!(f64, poly_derivative_f64, poly_integral_f64);
coeffs!(f32, poly_derivative_f32, poly_integral_f32);

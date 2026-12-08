//! `wrap`: an angle mapped into the half-open turn centred on zero,
//! `[-T/2, T/2)` (degrees `[-180, 180)`, turns `[-0.5, 0.5)`, half turns
//! `[-1, 1)`, gon `[-200, 200)`, radians `[-pi, pi)`).
//!
//! The definition is `fmod(x, T)` (sign of `x`) followed by one correction
//! of `+-T` into the range; so the upper end maps to the lower one
//! (`180 -> -180`, `-180` stays), `-0` stays `-0` (a zero result takes the
//! sign of `x`, as `fmod` does), NaN and `+-inf` give NaN.
//!
//! - **Degrees, turns, half turns, gon: exact.** The result is the exact
//!   value `x - k*T`, which is a double: `unit_rem!` with the step `T` (the
//!   same macro sin and cos use with `T/4`, proof in `circle::units`), and
//!   `exact_rem` (integers) above the vector range. Tested bit for bit
//!   against `fmod` (`%`) plus the correction.
//! - **Radians: one rounding.** `2pi` is not a double, so the result is `x`
//!   minus the nearest multiple of `2pi`, from the sin/cos reduction
//!   (`x = n*pi/2 + y0 + y1`): with `k = n mod 4` moved into `[-2, 1]` and
//!   `k = 2` taken as `-2` for `y >= 0`, the result is `k*pi/2 + y0 + y1`
//!   (as a double-double, `pi/2` = `FRAC_PI_2 + FRAC_PI_2_LO`) rounded once.
//!   Error: the reduction is good to `~2^-100 |x|` absolute (Cody-Waite) or
//!   `2^-120` relative (Payne-Hanek) and the double-double sum to
//!   `2^-104` relative, so the result is within `0.5 + 2^-20` ulp of the
//!   exact `x - 2*pi*m` (measured: correctly rounded on every sample, see
//!   the tests). The range holds as doubles: `[-PI, PI]` with
//!   `PI < pi`, so `-PI` and `PI` (the double just below pi) both occur.

/// Wraps `$x` (`|x| < lim` of the unit) in the lane ops of binding `B`.
macro_rules! wrap_eval {
    ($($b:ident)::+ ; $rad:expr, $u:expr, $x:expr) => {{
        use $($b)::+ as b;
        let x = $x;
        if $rad {
            let (y0, y1, big) = $crate::circle::reduce::sincos_reduce!(b; x);
            $crate::circle::wrap::wrap_rad_finish!(b; x, y0, y1, big)
        } else {
            let u: $crate::circle::units::UnitK = $u;
            // Turns (step 1) take `vreducepd` where the binding has it (see
            // `unit_rem!`). Half turns (step 2) do not: `vreducepd` steps
            // are `2^-M` with `M >= 0`, and halving `x` first is inexact
            // for subnormals.
            let (r, _) = $crate::circle::units::unit_rem!(b; x, u.q * 4.0, u.inv_q * 0.25);
            b::select(b::eq(r, b::splat(0.0)), b::and_sign(x), r)
        }
    }};
}
pub(crate) use wrap_eval;

/// Radians: `x - 2pi*m` from the reduction `x = n*pi/2 + y0 + y1` (`big`
/// holds `n mod 4`).
macro_rules! wrap_rad_finish {
    ($($b:ident)::+ ; $x:expr, $y0:expr, $y1:expr, $big:expr) => {{
        use $($b)::+ as b;
        use $crate::circle::consts::f64 as d;
        let (x, y0, y1) = ($x, $y0, $y1);
        let zero = b::splat(0.0);
        let (b0, b1) = b::quad($big);
        // n mod 4 as -1, 0, 1, 2; then 2 -> -2 where y >= 0 (pi + y >= pi).
        let k = b::select(
            b1,
            b::select(b0, b::splat(-1.0), b::splat(2.0)),
            b::select(b0, b::splat(1.0), zero),
        );
        let k = b::select(b::mand(b::eq(k, b::splat(2.0)), b::ge(y0, zero)), b::splat(-2.0), k);
        // k*pi/2 + y0 + y1: k*FRAC_PI_2 is exact, the first sum a two-sum.
        let hi = b::mul(k, b::splat(d::FRAC_PI_2));
        let s = b::add(hi, y0);
        let bb = b::sub(s, hi);
        let e = b::add(b::sub(hi, b::sub(s, bb)), b::sub(y0, bb));
        let lo = b::add(e, b::add(b::mul(k, b::splat(d::FRAC_PI_2_LO)), y1));
        let r = b::add(s, lo);
        b::select(b::eq(r, zero), b::and_sign(x), r)
    }};
}
pub(crate) use wrap_rad_finish;

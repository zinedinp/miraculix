//! Angle units: the [`Angle`] enum, exact conversion between units, and the
//! exact reduction by a quarter or full turn that the trig functions and
//! `wrap` share.
//!
//! # Exact reduction in a unit (`unit_rem!`)
//!
//! For a unit whose turn `T` is a whole number of units (degrees 360, turns
//! 1, half turns 2, gon 400) and a step `P` (a quarter turn `T/4` for sin and
//! cos, `T` for wrap), `unit_rem!` returns `r = x - n*P` with `r` in
//! `[-P/2, P/2)`, computed **exactly**:
//!
//! 1. `n = rint(x * (1/P))` (the `MAGIC` trick). `1/P` may be inexact (1/90),
//!    so `n` can be one off the nearest integer, but never more for
//!    `|x| <` [`UnitK::lim`] (the product's relative error is `<= 2^-52`).
//! 2. `n * P` is exact: `P` is 90, 0.25, 0.5, 100, 360, 1, 2 or 400, i.e. at
//!    most 7 significant bits, and `|n * P| <= 2^53` below the limit.
//! 3. `x - n*P` is exact: both are multiples of `u = min(ulp(x), 1)` (a
//!    `P` here is a multiple of 1/4 and `ulp(x) <= 1/4` wherever `n != 0` and
//!    `P < 1`), and `|x - n*P| <= |x|` when `n` is the nearest integer (`= x` when
//!    `n = 0`; when `n` is one off, `|x| > 2P` and `|x - n*P| <= P`), so the
//!    difference lies below the top of `x`'s binade: 53 significant bits.
//! 4. The one correction (`r >= P/2`: `r - P`, `r < -P/2`: `r + P`) is
//!    exact by Sterbenz (`r` is within a factor 2 of `P`), and moves `n` by one
//!    (`big` keeps `n` in its low mantissa bits, so `big +- 1` is exact).
//!
//! Above the limit the scalar [`exact_rem`] takes `x mod T` with integers
//! first (also exact), so no magnitude loses a bit. The tests compare every
//! path with `fmod` (`%`, exact in IEEE 754) bit for bit.

use crate::cast::Cast;

/// An angle unit. `Radians` is what `f64::sin` takes; the others reduce
/// exactly in their own unit first (a quarter turn is 90, 0.25, 0.5 or 100,
/// all exact), so `sin(180 deg)` is exactly 0 and `cos(90 deg)` exactly 0.
///
/// | Unit | Full turn | Matches |
/// |---|---|---|
/// | `Radians` | 2π | `f64::sin` |
/// | `Degrees` | 360 | |
/// | `Turns` | 1 | `sin(2πx)` |
/// | `HalfTurns` | 2 | IEEE 754-2019 `sinPi` / `cosPi` |
/// | `Gon` | 400 | |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Angle {
    /// 2π per turn.
    #[default]
    Radians = 0,
    /// 360 per turn.
    Degrees = 1,
    /// 1 per turn.
    Turns = 2,
    /// 2 per turn (`sinPi`, `cosPi`).
    HalfTurns = 3,
    /// 400 per turn (gradians).
    Gon = 4,
}

impl Angle {
    /// Every unit, in declaration order.
    pub const ALL: [Angle; 5] = [
        Angle::Radians,
        Angle::Degrees,
        Angle::Turns,
        Angle::HalfTurns,
        Angle::Gon,
    ];
}

/// `to`-per-`from` factor as a double-double, `[from][to]`, in [`Angle`] order.
const RATIO: [[(f64, f64); 5]; 5] = {
    use super::consts::f64 as d;
    let one = (1.0, 0.0);
    [
        // from radians
        [
            one,
            (d::RAD_TO_DEG, d::RAD_TO_DEG_LO),
            (d::RAD_TO_TURN, d::RAD_TO_TURN_LO),
            (d::RAD_TO_HALF_TURN, d::RAD_TO_HALF_TURN_LO),
            (d::RAD_TO_GON, d::RAD_TO_GON_LO),
        ],
        // from degrees: 1/360, 1/180, 10/9
        [
            (d::DEG_TO_RAD, d::DEG_TO_RAD_LO),
            one,
            (
                f64::from_bits(0x3F66_C16C_16C1_6C17),
                f64::from_bits(0xBBFF_49F4_9F49_F49F),
            ),
            (
                f64::from_bits(0x3F76_C16C_16C1_6C17),
                f64::from_bits(0xBC0F_49F4_9F49_F49F),
            ),
            (
                f64::from_bits(0x3FF1_C71C_71C7_1C72),
                f64::from_bits(0xBC8C_71C7_1C71_C71C),
            ),
        ],
        // from turns: exact
        [
            (d::TURN_TO_RAD, d::TURN_TO_RAD_LO),
            (360.0, 0.0),
            one,
            (2.0, 0.0),
            (400.0, 0.0),
        ],
        // from half turns: exact
        [
            (d::HALF_TURN_TO_RAD, d::HALF_TURN_TO_RAD_LO),
            (180.0, 0.0),
            (0.5, 0.0),
            one,
            (200.0, 0.0),
        ],
        // from gon: 9/10, 1/400, 1/200
        [
            (d::GON_TO_RAD, d::GON_TO_RAD_LO),
            (
                f64::from_bits(0x3FEC_CCCC_CCCC_CCCD),
                f64::from_bits(0xBC79_9999_9999_999A),
            ),
            (
                f64::from_bits(0x3F64_7AE1_47AE_147B),
                f64::from_bits(0xBBEE_B851_EB85_1EB8),
            ),
            (
                f64::from_bits(0x3F74_7AE1_47AE_147B),
                f64::from_bits(0xBBFE_B851_EB85_1EB8),
            ),
            one,
        ],
    ]
};

/// `x * (hi + lo)` with the product `x * hi` exact (Dekker, no FMA needed):
/// one rounding of a value within `~2^-100` relative of the exact product.
fn mul_dd(x: f64, (hi, lo): (f64, f64)) -> f64 {
    if lo == 0.0 {
        // Exact factor: one rounding of the exact product.
        return x * hi;
    }
    let a = x.abs();
    if !a.is_finite() || a == 0.0 {
        return x * hi;
    }
    // Keep Dekker's split and error term in range.
    if a > 1e290 {
        return mul_dd(x * 2f64.powi_const(-64), (hi, lo)) * 2f64.powi_const(64);
    }
    if a < 1e-280 {
        // Scaled up, rounded, scaled back: the last step rounds again, but
        // only for results near the subnormal range.
        return mul_dd(x * 2f64.powi_const(64), (hi, lo)) * 2f64.powi_const(-64);
    }
    let p = x * hi;
    let e = crate::poly::two_prod_err(x, hi, p);
    p + (e + x * lo)
}

trait Pow2 {
    fn powi_const(self, k: i32) -> f64;
}
impl Pow2 for f64 {
    /// `2^k` for `|k| <= 1000` (no `powi` in `core`).
    fn powi_const(self, k: i32) -> f64 {
        f64::from_bits(u64::from((k + 1023).cast_unsigned()) << 52)
    }
}

/// Converts `a` from one unit to another: `out[i] = a[i] * to / from`, with
/// the factor as a double-double and the product formed exactly, so the
/// result is the exact product rounded once except when it lies within
/// about `2^-100` of a rounding boundary (measured: correctly rounded on
/// every tested input, see `doc/modules.md#circle`). Exact factors (turns, half
/// turns to degrees or gon, ...) round once. NaN and infinities pass through.
///
/// # Panics
/// If `a.len() != out.len()`.
pub fn convert_f64(a: &[f64], from: Angle, to: Angle, out: &mut [f64]) {
    assert_eq!(a.len(), out.len());
    let k = RATIO[from as usize][to as usize];
    if from == to {
        out.copy_from_slice(a);
        return;
    }
    for (o, &x) in out.iter_mut().zip(a) {
        *o = mul_dd(x, k);
    }
}

/// [`convert_f64`] for `f32`: each value converted in `f64` (as above) and
/// rounded to `f32` once more, so the error is at most 0.5 ulp plus `2^-29`
/// ulp (two roundings).
///
/// # Panics
/// If `a.len() != out.len()`.
pub fn convert_f32(a: &[f32], from: Angle, to: Angle, out: &mut [f32]) {
    assert_eq!(a.len(), out.len());
    let k = RATIO[from as usize][to as usize];
    if from == to {
        out.copy_from_slice(a);
        return;
    }
    for (o, &x) in out.iter_mut().zip(a) {
        *o = mul_dd(f64::from(x), k).nearest_as::<f32>();
    }
}

/// Constants of one unit for the trig and wrap kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UnitK {
    /// A quarter turn in the unit (90, 0.25, 0.5, 100; radians: unused).
    pub(crate) q: f64,
    /// `1/q`, rounded.
    pub(crate) inv_q: f64,
    /// Radians per unit as a double-double, and `c_hi` split in two 26-bit
    /// halves for Dekker's exact product.
    pub(crate) c_hi: f64,
    pub(crate) c_lo: f64,
    pub(crate) c_h: f64,
    pub(crate) c_l: f64,
    /// `|x|` from here on takes the scalar path (Payne-Hanek for radians,
    /// [`exact_rem`] for the others), as do inf and NaN.
    pub(crate) lim: f64,
    /// Units per turn (radians: 0).
    pub(crate) period: u32,
}

const fn unit_k(q: f64, (c_hi, c_lo): (f64, f64), lim: f64, period: u32) -> UnitK {
    let (c_h, c_l) = crate::poly::split(c_hi);
    UnitK {
        q,
        inv_q: 1.0 / q,
        c_hi,
        c_lo,
        c_h,
        c_l,
        lim,
        period,
    }
}

/// [`UnitK`] per [`Angle`], in declaration order.
pub(crate) const UNITS: [UnitK; 5] = {
    use super::consts::f64 as d;
    [
        unit_k(d::FRAC_PI_2, (1.0, 0.0), super::reduce::MEDIUM_MAX, 0),
        unit_k(
            90.0,
            (d::DEG_TO_RAD, d::DEG_TO_RAD_LO),
            4_503_599_627_370_496.0,
            360,
        ), // 2^52
        unit_k(0.25, (d::TAU, d::TAU_LO), 562_949_953_421_312.0, 1), // 2^49
        unit_k(0.5, (d::PI, d::PI_LO), 1_125_899_906_842_624.0, 2),  // 2^50
        unit_k(
            100.0,
            (d::GON_TO_RAD, d::GON_TO_RAD_LO),
            4_503_599_627_370_496.0,
            400,
        ), // 2^52
    ]
};

/// `r = x - n*step` in `[-step/2, step/2)`, exactly (see the module docs),
/// with `big` holding `n` in its low mantissa bits like `sincos_reduce!`.
/// Needs `|x| < lim` of the unit; `step` is a quarter or a full turn.
/// Evaluates to `(r, big)`. A binding whose `rem_pow2` gives the remainder
/// in one instruction (AVX-512DQ `vreducepd` for steps 1/4, 1/2 and 1: turns,
/// half turns, and the turn of `wrap`) skips steps 1 to 3.
macro_rules! unit_rem {
    ($($b:ident)::+ ; $x:expr, $step:expr, $inv:expr) => {{
        use $($b)::+ as b;
        let x = $x;
        let (step, inv): (f64, f64) = ($step, $inv);
        let magic = b::splat($crate::circle::reduce::MAGIC);
        let big = b::add(b::mul(x, b::splat(inv)), magic);
        if let Some(r) = b::rem_pow2(x, step) {
            // `vreducepd` (AVX-512DQ) for a power-of-two step: `x - n*step`
            // with the same `n` (both round to nearest even, `x * inv` is
            // exact here), so the same value; only a zero may carry the
            // other sign, which no caller reads (sin and wrap take a zero's
            // sign from `x`, cos is `+0`). Ties give `|r| = step/2`, so
            // only the upper end moves.
            let up = b::ge(r, b::splat(step * 0.5));
            (
                b::select(up, b::sub(r, b::splat(step)), r),
                b::select(up, b::add(big, b::splat(1.0)), big),
            )
        } else {
            let r = b::sub(x, b::mul(b::sub(big, magic), b::splat(step)));
            let up = b::ge(r, b::splat(step * 0.5));
            let r = b::select(up, b::sub(r, b::splat(step)), r);
            let big = b::select(up, b::add(big, b::splat(1.0)), big);
            let down = b::lt(r, b::splat(step * -0.5));
            let r = b::select(down, b::add(r, b::splat(step)), r);
            let big = b::select(down, b::sub(big, b::splat(1.0)), big);
            (r, big)
        }
    }};
}
pub(crate) use unit_rem;

/// `r * (c_hi + c_lo)` as a double-double `(y0, y1)`: the reduced angle
/// in radians. `r * c_hi` is split exactly (Dekker, the same in every family:
/// for `|r| <= 50` the product and its error stay clear of underflow except
/// for `|r| < 2^-960`, where the tail no longer matters).
macro_rules! unit_to_rad {
    ($($b:ident)::+ ; $r:expr, $u:expr) => {{
        use $($b)::+ as b;
        let (r, u) = ($r, $u);
        let hi = b::mul(r, b::splat(u.c_hi));
        let t = b::mul(r, b::splat(134_217_729.0)); // 2^27 + 1
        let rh = b::sub(t, b::sub(t, r));
        let rl = b::sub(r, rh);
        let (ch, cl) = (b::splat(u.c_h), b::splat(u.c_l));
        let err = b::add(
            b::add(b::add(b::sub(b::mul(rh, ch), hi), b::mul(rh, cl)), b::mul(rl, ch)),
            b::mul(rl, cl),
        );
        let lo = b::add(err, b::mul(r, b::splat(u.c_lo)));
        let y0 = b::add(hi, lo);
        (y0, b::sub(lo, b::sub(y0, hi)))
    }};
}
pub(crate) use unit_to_rad;

/// `x mod period` with the sign of `x` (as `fmod`), exactly, for finite
/// `|x| >= 2^40` (smaller `x` are returned unchanged if `|x| < period`;
/// callers only pass `|x| >= lim`). Integer arithmetic: `x = m * 2^e`.
pub(crate) fn exact_rem(x: f64, period: u32) -> f64 {
    let a = x.abs();
    if a < f64::from(period) {
        return x;
    }
    let bits = a.to_bits();
    let m = (bits & ((1 << 52) - 1)) | (1 << 52);
    let e = ((bits >> 52) & 0x7ff).wrapping_as::<i32>() - 1075;
    debug_assert!(e >= -12, "exact_rem: {x:e} is below its range");
    // In units of 2^-k the value is the integer m * 2^(e + k).
    let k = (-e).max(0).cast_unsigned();
    let p = u128::from(period) << k;
    let r = u128::from(m) % p * pow2_mod((e + k.cast_signed()).cast_unsigned(), p) % p;
    // r < period * 2^k <= 400 * 2^12: exact in f64, and so is the scaling.
    let rem = r.nearest_as::<f64>() * f64::from_bits(u64::from(1023 - k) << 52);
    rem.copysign(x)
}

/// `2^e mod p` for `p < 2^63`.
fn pow2_mod(mut e: u32, p: u128) -> u128 {
    let (mut acc, mut base) = (1 % p, 2 % p);
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base % p;
        }
        base = base * base % p;
        e >>= 1;
    }
    acc
}

#[cfg(test)]
#[path = "test/units.rs"]
pub(crate) mod tests;

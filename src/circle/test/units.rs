//! Every constant against π computed here with big integers (Machin's
//! formula), and the unit conversions against the correctly rounded result.

use super::*;
use crate::circle::consts::{f32 as c32, f64 as c64};
use std::vec;
use std::vec::Vec;

// ---- just enough unsigned big-integer arithmetic (little-endian u32 limbs)

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Big(pub(crate) Vec<u32>);

impl Big {
    pub(crate) fn from_u128(mut v: u128) -> Big {
        let mut l = Vec::new();
        while v != 0 {
            l.push(v as u32);
            v >>= 32;
        }
        Big(l)
    }
    fn trim(mut self) -> Big {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
        self
    }
    fn is_zero(&self) -> bool {
        self.0.iter().all(|&l| l == 0)
    }
    pub(crate) fn shl(&self, n: u32) -> Big {
        let (w, b) = ((n / 32) as usize, n % 32);
        let mut l = vec![0u32; w];
        let mut carry = 0u32;
        for &x in &self.0 {
            l.push(if b == 0 { x } else { (x << b) | carry });
            carry = if b == 0 { 0 } else { x >> (32 - b) };
        }
        l.push(carry);
        Big(l).trim()
    }
    pub(crate) fn add(&self, o: &Big) -> Big {
        let n = self.0.len().max(o.0.len());
        let (mut l, mut c) = (Vec::with_capacity(n + 1), 0u64);
        for i in 0..n {
            let s =
                u64::from(*self.0.get(i).unwrap_or(&0)) + u64::from(*o.0.get(i).unwrap_or(&0)) + c;
            l.push(s as u32);
            c = s >> 32;
        }
        l.push(c as u32);
        Big(l).trim()
    }
    /// `self - o`, requires `self >= o`.
    pub(crate) fn sub(&self, o: &Big) -> Big {
        let (mut l, mut borrow) = (Vec::with_capacity(self.0.len()), 0i64);
        for (i, &a) in self.0.iter().enumerate() {
            let mut d = i64::from(a) - i64::from(*o.0.get(i).unwrap_or(&0)) - borrow;
            borrow = i64::from(d < 0);
            if d < 0 {
                d += 1 << 32;
            }
            l.push(d as u32);
        }
        assert_eq!(borrow, 0, "negative difference");
        Big(l).trim()
    }
    pub(crate) fn mul(&self, o: &Big) -> Big {
        let mut l = vec![0u32; self.0.len() + o.0.len() + 1];
        for (i, &a) in self.0.iter().enumerate() {
            let mut c = 0u64;
            for (j, &b) in o.0.iter().enumerate() {
                let t = u64::from(a) * u64::from(b) + u64::from(l[i + j]) + c;
                l[i + j] = t as u32;
                c = t >> 32;
            }
            l[i + o.0.len()] = c as u32;
        }
        Big(l).trim()
    }
    fn div_small(&self, d: u32) -> Big {
        let mut l = vec![0u32; self.0.len()];
        let mut r = 0u64;
        for i in (0..self.0.len()).rev() {
            let t = (r << 32) | u64::from(self.0[i]);
            l[i] = (t / u64::from(d)) as u32;
            r = t % u64::from(d);
        }
        Big(l).trim()
    }
    pub(crate) fn cmp(&self, o: &Big) -> core::cmp::Ordering {
        let (a, b) = (self.clone().trim(), o.clone().trim());
        a.0.len()
            .cmp(&b.0.len())
            .then_with(|| a.0.iter().rev().cmp(b.0.iter().rev()))
    }
    /// `|self - o|`.
    pub(crate) fn abs_diff(&self, o: &Big) -> Big {
        if self.cmp(o).is_ge() {
            self.sub(o)
        } else {
            o.sub(self)
        }
    }
    /// `(m, e)` with `self ~= m * 2^e`, `m` the top 64 bits.
    fn approx(&self) -> (f64, i32) {
        let t = self.clone().trim();
        let bits = t.0.len() as u32 * 32 - t.0.last().map_or(32, |x| x.leading_zeros());
        if bits <= 64 {
            let mut v = 0u64;
            for (i, &x) in t.0.iter().enumerate() {
                v |= u64::from(x) << (32 * i);
            }
            return (v as f64, 0);
        }
        let sh = bits - 64;
        let top = t.shr(sh);
        (top.approx().0, sh as i32)
    }
    fn shr(&self, n: u32) -> Big {
        let (w, b) = ((n / 32) as usize, n % 32);
        let src = &self.0[w.min(self.0.len())..];
        let mut l = Vec::with_capacity(src.len());
        for i in 0..src.len() {
            let lo = src[i] >> b;
            let hi = if b == 0 {
                0
            } else {
                src.get(i + 1).map_or(0, |&x| x << (32 - b))
            };
            l.push(lo | hi);
        }
        Big(l).trim()
    }
}

/// `a / b` as an `f64` (for reporting errors).
pub(crate) fn ratio(a: &Big, b: &Big) -> f64 {
    if a.is_zero() {
        return 0.0;
    }
    let ((ma, ea), (mb, eb)) = (a.approx(), b.approx());
    ma / mb * 2f64.powi(ea - eb)
}

/// Fraction bits of the π approximation.
pub(crate) const F: u32 = 640;
/// `2^S * c` is an integer for every value tested.
pub(crate) const S: u32 = 1100;

/// `atan(1/x) * 2^F`, truncated (error a few units).
fn atan_inv(x: u32) -> Big {
    let x2 = x * x;
    let mut term = Big::from_u128(1).shl(F).div_small(x);
    let mut sum = term.clone();
    let mut k = 1u32;
    loop {
        term = term.div_small(x2);
        if term.is_zero() {
            return sum;
        }
        let t = term.div_small(2 * k + 1);
        sum = if k % 2 == 1 { sum.sub(&t) } else { sum.add(&t) };
        k += 1;
    }
}

/// `π * 2^F`, to within a few units (Machin: π = 16 atan(1/5) - 4 atan(1/239)).
pub(crate) fn pi() -> Big {
    use std::sync::OnceLock;
    static PI: OnceLock<Big> = OnceLock::new();
    PI.get_or_init(|| atan_inv(5).shl(4).sub(&atan_inv(239).shl(2)))
        .clone()
}

#[test]
fn machin_pi_starts_right() {
    // π/4 = 0x0.C90FDAA22168C234C4C6628B80DC1CD1..., so π * 2^126 truncates to:
    let top = pi().shr(F - 126);
    assert_eq!(
        top,
        Big::from_u128(0xC90F_DAA2_2168_C234_C4C6_628B_80DC_1CD1)
    );
}

/// `|c| * 2^S` as an integer (`c` finite, `|c| * 2^S` integral).
pub(crate) fn scaled(c: f64) -> Big {
    let bits = c.abs().to_bits();
    let (exp, frac) = ((bits >> 52) as i32, bits & ((1 << 52) - 1));
    let (m, e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1 << 52), exp - 1075)
    };
    let sh = e + S as i32;
    assert!(sh >= 0, "{c:e} is too small for the scale");
    Big::from_u128(u128::from(m)).shl(sh as u32)
}

/// An exact value `num * π^p / den`, `p` in -1..=1, and `|c| * 2^S` for a
/// candidate `c > 0`: returns `(A, B, K)` with `v - c = (A - B) / K`.
fn terms(num: &Big, den: &Big, p: i32, x: &Big) -> (Big, Big, Big) {
    let one = Big::from_u128(1);
    match p {
        1 => (num.mul(&pi()).shl(S), den.mul(x).shl(F), den.shl(S + F)),
        0 => (num.shl(S), den.mul(x), den.shl(S)),
        -1 => (num.shl(S + F), den.mul(&pi()).mul(x), den.mul(&pi()).shl(S)),
        _ => (one.clone(), one.clone(), one),
    }
}

/// The ulp of `c` (`|c|` normal or subnormal, finite), scaled by `2^S`, and
/// the ulp below it when `c` is a power of two.
pub(crate) fn ulp_scaled(c: f64, is_f32: bool) -> Big {
    let c = c.abs();
    let (mant_bits, min_exp) = if is_f32 { (23, -149) } else { (52, -1074) };
    let e = (c.log2().floor() as i32 - mant_bits).max(min_exp);
    let mut e = e;
    // `log2` may round up just below a power of two.
    if 2f64.powi(e + mant_bits) > c && e > min_exp {
        e -= 1;
    }
    Big::from_u128(1).shl((e + S as i32) as u32)
}

/// Error of `c` against `num * π^p / den` in ulps of `c`, and the relative
/// error, for `c > 0`.
fn error(c: f64, cs: &Big, num: u128, den: u128, p: i32, is_f32: bool) -> (f64, f64) {
    let (num, den) = (Big::from_u128(num), Big::from_u128(den));
    let (a, b, k) = terms(&num, &den, p, cs);
    let d = a.abs_diff(&b);
    // |v - c| / ulp = d / (K * ulp / 2^S)
    let u = ulp_scaled(c, is_f32);
    let ulps = ratio(&d.shl(S), &k.mul(&u));
    let rel = ratio(&d, &a);
    (ulps, rel)
}

/// `hi + lo` exactly, scaled (`hi > 0`, `|lo| < hi`).
fn scaled_dd(hi: f64, lo: f64) -> Big {
    if lo >= 0.0 {
        scaled(hi).add(&scaled(lo))
    } else {
        scaled(hi).sub(&scaled(lo))
    }
}

macro_rules! table {
    ($m:ident, $t:ty) => {{
        use $m as k;
        let t: [(&str, $t, $t, u128, u128, i32); 17] = [
            ("PI", k::PI, k::PI_LO, 1, 1, 1),
            ("TAU", k::TAU, k::TAU_LO, 2, 1, 1),
            ("FRAC_PI_2", k::FRAC_PI_2, k::FRAC_PI_2_LO, 1, 2, 1),
            ("FRAC_PI_3", k::FRAC_PI_3, k::FRAC_PI_3_LO, 1, 3, 1),
            ("FRAC_PI_4", k::FRAC_PI_4, k::FRAC_PI_4_LO, 1, 4, 1),
            ("FRAC_PI_6", k::FRAC_PI_6, k::FRAC_PI_6_LO, 1, 6, 1),
            ("FRAC_PI_8", k::FRAC_PI_8, k::FRAC_PI_8_LO, 1, 8, 1),
            ("FRAC_1_PI", k::FRAC_1_PI, k::FRAC_1_PI_LO, 1, 1, -1),
            ("FRAC_2_PI", k::FRAC_2_PI, k::FRAC_2_PI_LO, 2, 1, -1),
            ("DEG_TO_RAD", k::DEG_TO_RAD, k::DEG_TO_RAD_LO, 1, 180, 1),
            ("RAD_TO_DEG", k::RAD_TO_DEG, k::RAD_TO_DEG_LO, 180, 1, -1),
            ("TURN_TO_RAD", k::TURN_TO_RAD, k::TURN_TO_RAD_LO, 2, 1, 1),
            ("RAD_TO_TURN", k::RAD_TO_TURN, k::RAD_TO_TURN_LO, 1, 2, -1),
            (
                "HALF_TURN_TO_RAD",
                k::HALF_TURN_TO_RAD,
                k::HALF_TURN_TO_RAD_LO,
                1,
                1,
                1,
            ),
            (
                "RAD_TO_HALF_TURN",
                k::RAD_TO_HALF_TURN,
                k::RAD_TO_HALF_TURN_LO,
                1,
                1,
                -1,
            ),
            ("GON_TO_RAD", k::GON_TO_RAD, k::GON_TO_RAD_LO, 1, 200, 1),
            ("RAD_TO_GON", k::RAD_TO_GON, k::RAD_TO_GON_LO, 200, 1, -1),
        ];
        t
    }};
}

/// Checks `hi` is the value rounded to nearest, `lo` the remainder rounded
/// to nearest, and `hi + lo` within `2^-min_bits` relative.
#[allow(clippy::too_many_arguments, reason = "one row of the constant table")]
fn check_constant(
    name: &str,
    hi: f64,
    lo: f64,
    num: u128,
    den: u128,
    p: i32,
    is_f32: bool,
    min_bits: f64,
) {
    let (ulps, _) = error(hi, &scaled(hi), num, den, p, is_f32);
    assert!(
        ulps < 0.5,
        "{name}: hi is {ulps} ulp off, not correctly rounded"
    );
    let dd = scaled_dd(hi, lo);
    let (lo_ulps, rel) = error(hi, &dd, num, den, p, is_f32);
    // ulps of hi -> ulps of lo
    let lo_ulps = lo_ulps * ulp_ratio(hi, lo, is_f32);
    assert!(
        lo_ulps < 0.5,
        "{name}: lo is {lo_ulps} ulp off, not the rounded remainder"
    );
    let bits = -rel.log2();
    assert!(
        bits >= min_bits,
        "{name}: hi + lo good to only {bits:.1} bits"
    );
    std::println!("{name:>18}: hi {ulps:.3} ulp, lo {lo_ulps:.3} ulp, hi+lo 2^-{bits:.1}");
}

/// `ulp(hi) / ulp(lo)`.
fn ulp_ratio(hi: f64, lo: f64, is_f32: bool) -> f64 {
    let (a, b) = (ulp_scaled(hi, is_f32), ulp_scaled(lo, is_f32));
    ratio(&a, &b)
}

#[test]
fn f64_constants_are_correctly_rounded() {
    for (name, hi, lo, num, den, p) in table!(c64, f64) {
        check_constant(name, hi, lo, num, den, p, false, 104.0);
    }
}

#[test]
fn f32_constants_are_correctly_rounded() {
    for (name, hi, lo, num, den, p) in table!(c32, f32) {
        check_constant(name, f64::from(hi), f64::from(lo), num, den, p, true, 46.0);
    }
}

#[test]
fn std_agrees_where_it_has_the_constant() {
    use core::f64::consts as s;
    for (a, b) in [
        (c64::PI, s::PI),
        (c64::TAU, s::TAU),
        (c64::FRAC_PI_2, s::FRAC_PI_2),
        (c64::FRAC_PI_3, s::FRAC_PI_3),
        (c64::FRAC_PI_4, s::FRAC_PI_4),
        (c64::FRAC_PI_6, s::FRAC_PI_6),
        (c64::FRAC_PI_8, s::FRAC_PI_8),
        (c64::FRAC_1_PI, s::FRAC_1_PI),
        (c64::FRAC_2_PI, s::FRAC_2_PI),
    ] {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    use core::f32::consts as t;
    for (a, b) in [
        (c32::PI, t::PI),
        (c32::TAU, t::TAU),
        (c32::FRAC_PI_2, t::FRAC_PI_2),
        (c32::FRAC_PI_3, t::FRAC_PI_3),
        (c32::FRAC_PI_4, t::FRAC_PI_4),
        (c32::FRAC_PI_6, t::FRAC_PI_6),
        (c32::FRAC_PI_8, t::FRAC_PI_8),
        (c32::FRAC_1_PI, t::FRAC_1_PI),
        (c32::FRAC_2_PI, t::FRAC_2_PI),
    ] {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // The narrow-type pitfall the module docs mention.
    assert_eq!((180.0 / t::PI).to_bits(), 0x4265_2EE0);
    assert_eq!(c32::RAD_TO_DEG.to_bits(), 0x4265_2EE1);
}

fn significant_bits(x: f64) -> u32 {
    let m = (x.to_bits() & ((1 << 52) - 1)) | (1 << 52);
    53 - m.trailing_zeros()
}

/// `|sum(parts) - π/2|` relative to π/2.
fn split_error(parts: &[f64]) -> f64 {
    // All parts as signed scaled integers.
    let (mut pos, mut neg) = (Big::from_u128(0), Big::from_u128(0));
    for &p in parts {
        if p >= 0.0 {
            pos = pos.add(&scaled(p));
        } else {
            neg = neg.add(&scaled(p));
        }
    }
    let x = pos.sub(&neg);
    let (a, b, _) = terms(&Big::from_u128(1), &Big::from_u128(2), 1, &x);
    ratio(&a.abs_diff(&b), &a)
}

#[test]
fn reduction_splits() {
    let s = c64::PIO2_SPLIT;
    assert_eq!(s[0].to_bits(), c64::PIO2_HI.to_bits());
    for &p in &s[..3] {
        assert!(
            significant_bits(p) <= 32,
            "{p:e}: {} bits",
            significant_bits(p)
        );
    }
    let rel = split_error(&s);
    assert!(
        rel * core::f64::consts::FRAC_PI_2 < 7.4e-49,
        "f64 split: {rel:e}"
    );
    let rel = split_error(&[c64::PIO2_HI, c64::PIO2_LO]);
    assert!(rel < 2f64.powi(-86), "PIO2_HI + PIO2_LO: {rel:e}");

    let s = c64::PIO2_SPLIT24;
    for &p in &s[..3] {
        assert!(
            significant_bits(p) <= 24,
            "{p:e}: {} bits",
            significant_bits(p)
        );
    }
    let rel = split_error(&s);
    assert!(
        rel * core::f64::consts::FRAC_PI_2 < 5.3e-40,
        "f64 split for f32: {rel:e}"
    );

    let s = c32::PIO2_SPLIT.map(f64::from);
    for &p in &s[..3] {
        assert!(
            significant_bits(p) <= 12,
            "{p:e}: {} bits",
            significant_bits(p)
        );
    }
    let rel = split_error(&s);
    assert!(
        rel * core::f64::consts::FRAC_PI_2 < 2.1e-21,
        "f32 split: {rel:e}"
    );
    // The kernels' copy is this one.
    assert_eq!(
        crate::circle::reduce::PIO2_1.to_bits(),
        c64::PIO2_SPLIT[0].to_bits()
    );
}

/// `(num, den, p)` with `to / from = num * π^p / den`, in `Angle` order.
fn exact_ratio(from: Angle, to: Angle) -> (u128, u128, i32) {
    // Per turn: radians 2π, degrees 360, turns 1, half turns 2, gon 400.
    let per_turn = |a: Angle| -> (u128, i32) {
        match a {
            Angle::Radians => (2, 1),
            Angle::Degrees => (360, 0),
            Angle::Turns => (1, 0),
            Angle::HalfTurns => (2, 0),
            Angle::Gon => (400, 0),
        }
    };
    let ((nt, pt), (nf, pf)) = (per_turn(to), per_turn(from));
    (nt, nf, pt - pf)
}

#[test]
fn ratio_table_is_correctly_rounded() {
    for from in Angle::ALL {
        for to in Angle::ALL {
            let (hi, lo) = RATIO[from as usize][to as usize];
            let (num, den, p) = exact_ratio(from, to);
            let name = std::format!("{from:?}->{to:?}");
            if lo == 0.0 {
                let (ulps, _) = error(hi, &scaled(hi), num, den, p, false);
                assert!(ulps == 0.0, "{name}: exact factor {hi} is {ulps} ulp off");
            } else {
                check_constant(&name, hi, lo, num, den, p, false, 104.0);
            }
        }
    }
}

/// Converts random positive values with `convert_*` and returns the largest
/// error in ulps against the exact product, per unit pair.
fn conversion_errors(is_f32: bool, n: usize) -> Vec<(Angle, Angle, f64)> {
    let mut r = crate::poly::tests::rng(0xA6);
    let xs: Vec<f64> = (0..n)
        .map(|i| {
            let x = match i % 4 {
                0 => (r() % 100_000) as f64 * 0.25, // many exact quarter values
                1 => (r() % 1000) as f64,
                _ => {
                    f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12))
                        * 2f64.powi((r() % 80) as i32 - 40)
                }
            };
            if is_f32 { f64::from(x as f32) } else { x }
        })
        .filter(|&x| x > 0.0)
        .collect();
    let mut out = Vec::new();
    for from in Angle::ALL {
        for to in Angle::ALL {
            let got: Vec<f64> = if is_f32 {
                let a: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
                let mut o = vec![0f32; a.len()];
                convert_f32(&a, from, to, &mut o);
                o.into_iter().map(f64::from).collect()
            } else {
                let mut o = vec![0f64; xs.len()];
                convert_f64(&xs, from, to, &mut o);
                o
            };
            let (num, den, p) = exact_ratio(from, to);
            let mut worst = 0f64;
            for (&x, &g) in xs.iter().zip(&got) {
                // v = x * num * π^p / den: fold x = m * 2^-S into num and den.
                let xm = scaled(x);
                let (num_b, den_b) = (xm.mul(&Big::from_u128(num)), Big::from_u128(den).shl(S));
                let (a, b, k) = terms(&num_b, &den_b, p, &scaled(g));
                let d = a.abs_diff(&b);
                let e = ratio(&d.shl(S), &k.mul(&ulp_scaled(g, is_f32)));
                worst = worst.max(e);
            }
            out.push((from, to, worst));
        }
    }
    out
}

#[test]
fn f64_conversions_are_correctly_rounded() {
    // Exactly 0.5 only for a tie, which the single rounding breaks to even.
    for (from, to, e) in conversion_errors(false, 3000) {
        std::println!("{from:?} -> {to:?}: {e:.6} ulp");
        assert!(e <= 0.5, "{from:?} -> {to:?}: {e} ulp");
    }
}

#[test]
fn f32_conversions_are_within_half_an_ulp_plus_a_hair() {
    for (from, to, e) in conversion_errors(true, 3000) {
        std::println!("{from:?} -> {to:?}: {e:.6} ulp");
        assert!(e < 0.5 + 2f64.powi(-28), "{from:?} -> {to:?}: {e} ulp");
    }
}

#[test]
fn conversion_specials() {
    let a = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        90.0,
        -180.0,
        1e300,
        1e-300,
        5e-324,
    ];
    let mut o = [0.0; 10];
    convert_f64(&a, Angle::Degrees, Angle::Turns, &mut o);
    assert!(o[0].is_nan());
    assert_eq!(o[1], f64::INFINITY);
    assert_eq!(o[2], f64::NEG_INFINITY);
    assert_eq!(o[3].to_bits(), 0f64.to_bits());
    assert_eq!(o[4].to_bits(), (-0f64).to_bits());
    assert_eq!(o[5], 0.25);
    assert_eq!(o[6], -0.5);
    assert_eq!(o[7], 1e300 / 360.0);
    convert_f64(&a, Angle::Degrees, Angle::Radians, &mut o);
    assert_eq!(o[5], c64::FRAC_PI_2);
    assert_eq!(o[6], -c64::PI);
    let mut o32 = [0f32; 3];
    convert_f32(
        &[90.0, 180.0, 1.0],
        Angle::Degrees,
        Angle::Radians,
        &mut o32,
    );
    assert_eq!(o32, [c32::FRAC_PI_2, c32::PI, c32::DEG_TO_RAD]);
}

#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
#[should_panic(expected = "assertion")]
fn conversion_length_mismatch_panics() {
    convert_f64(&[1.0], Angle::Degrees, Angle::Turns, &mut [0.0; 2]);
}

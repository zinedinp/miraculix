//! sin / cos against an independent double-double reference and `std`: the
//! scalar paths (which every SIMD lane reproduces bit for bit, see the arch
//! tests), both families, every unit, `f64` and `f32`.

use super::Angle;
use super::reduce::{MEDIUM_MAX, TWO_OVER_PI, reduce_large};
use super::scalar::trig1;
use std::vec::Vec;

fn sin_cos(x: f64) -> (f64, f64) {
    trig1::<false>(x, Angle::Radians)
}

fn sin_cos_fma(x: f64) -> (f64, f64) {
    trig1::<true>(x, Angle::Radians)
}

// ---------------------------------------------------------------- reference

/// Unevaluated sum `hi + lo`, `|lo| <= ulp(hi) / 2`.
pub(crate) type Dd = (f64, f64);

pub(crate) fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn fast_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    (s, b - (s - a))
}

pub(crate) fn dd_add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = fast_two_sum(s, e + t);
    fast_two_sum(s, e + f)
}

pub(crate) fn dd_neg(a: Dd) -> Dd {
    (-a.0, -a.1)
}

pub(crate) fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = a.0 * b.0;
    let e = a.0.mul_add(b.0, -p) + (a.0 * b.1 + a.1 * b.0);
    fast_two_sum(p, e)
}

fn dd_div(a: Dd, d: f64) -> Dd {
    let q1 = a.0 / d;
    let r = (-q1).mul_add(d, a.0) + a.1;
    fast_two_sum(q1, r / d)
}

/// `pi/2` as four non-overlapping doubles (exact integer arithmetic).
const REF_PIO2: [f64; 4] = [
    f64::from_bits(0x3FF9_21FB_5444_2D18),
    f64::from_bits(0x3C91_A626_3314_5C07),
    f64::from_bits(0xB91F_1976_B7ED_8FBC),
    f64::from_bits(0x35B4_CF98_E804_177D),
];

/// `x = n * pi/2 + r` for `|x| < 2^30`, with FMA-exact products.
pub(crate) fn ref_reduce(x: f64) -> (i64, Dd) {
    let n = (x * (2.0 / std::f64::consts::PI)).round();
    let mut r: Dd = (x, 0.0);
    for &p in &REF_PIO2 {
        let hi = n * p;
        let lo = n.mul_add(p, -hi);
        r = dd_add(r, (-hi, -lo));
    }
    (n as i64, r)
}

/// `(sin r, cos r)` by Taylor series in double-double, `|r| <= ~0.8`.
pub(crate) fn ref_kernel(r: Dd) -> (Dd, Dd) {
    let r2 = dd_mul(r, r);
    let (mut s, mut ts) = (r, r);
    let (mut c, mut tc) = ((1.0, 0.0), (1.0, 0.0));
    for k in 1..40 {
        let k = f64::from(k);
        ts = dd_neg(dd_div(dd_mul(ts, r2), (2.0 * k) * (2.0 * k + 1.0)));
        tc = dd_neg(dd_div(dd_mul(tc, r2), (2.0 * k - 1.0) * (2.0 * k)));
        s = dd_add(s, ts);
        c = dd_add(c, tc);
    }
    (s, c)
}

pub(crate) fn ref_sin_cos(x: f64) -> (Dd, Dd) {
    let (n, r) = ref_reduce(x);
    let (s, c) = ref_kernel(r);
    match n.rem_euclid(4) {
        0 => (s, c),
        1 => (c, dd_neg(s)),
        2 => (dd_neg(s), dd_neg(c)),
        _ => (dd_neg(c), s),
    }
}

pub(crate) fn ulp(v: f64) -> f64 {
    let e = (v.to_bits() >> 52) & 0x7ff;
    if e > 52 {
        f64::from_bits((e - 52) << 52)
    } else {
        f64::from_bits(1 << (e.max(1) - 1))
    }
}

/// Error of `got` in ulps of the correctly rounded `want` (fractional).
pub(crate) fn ulp_err(got: f64, want: Dd) -> f64 {
    ((got - want.0) - want.1).abs() / ulp(want.0)
}

/// Integer ulp distance between two finite doubles of the same sign class.
pub(crate) fn ulp_dist(a: f64, b: f64) -> u64 {
    let key = |v: f64| {
        let b = v.to_bits() as i64;
        if b < 0 { i64::MIN - b } else { b }
    };
    key(a).abs_diff(key(b))
}

pub(crate) fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Uniform in `(-lim, lim)`.
pub(crate) fn uniform(r: &mut impl FnMut() -> u64, lim: f64) -> f64 {
    ((r() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * lim
}

/// Random sign, mantissa and exponent with `2^lo <= |x| < 2^hi`.
pub(crate) fn log_uniform(r: &mut impl FnMut() -> u64, lo: i32, hi: i32) -> f64 {
    let e = lo + (r() % (hi - lo) as u64) as i32;
    let m = f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12));
    let s = if r() & 1 == 0 { 1.0 } else { -1.0 };
    s * m * 2f64.powi(e)
}

pub(crate) fn samples() -> usize {
    std::env::var("MIRACULIX_SINCOS_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(50_000)
}

// -------------------------------------------------------------------- tests

#[test]
fn table_starts_like_fdlibm_ipio2() {
    // fdlibm `ipio2[0..4]` = 0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1.
    assert_eq!(TWO_OVER_PI[0], 0xA2F9_836E_4E44_1529);
    assert_eq!(TWO_OVER_PI[1] >> 40, 0xFC_2757);
}

#[test]
fn medium_range_is_within_one_ulp_of_the_reference() {
    let n = samples();
    let ranges = [
        ("|x| < pi/4", core::f64::consts::FRAC_PI_4),
        ("|x| < 2pi", core::f64::consts::TAU),
        ("|x| < 1e4", 1e4),
        ("|x| < 1e6", 1e6),
        ("|x| < 2^21", MEDIUM_MAX),
    ];
    for (k, (name, lim)) in ranges.into_iter().enumerate() {
        let mut r = rng(0x9E37_79B9 + k as u64);
        let (mut ws, mut wc) = (0f64, 0f64);
        for i in 0..n {
            let x = if i % 4 == 3 {
                // Near a multiple of pi/2, where sin or cos is small.
                let m = (uniform(&mut r, lim) * (2.0 / core::f64::consts::PI)).round();
                let x = m * core::f64::consts::FRAC_PI_2;
                f64::from_bits(x.to_bits().wrapping_add(r() % 9).wrapping_sub(4))
            } else {
                uniform(&mut r, lim)
            };
            if x.is_nan() || x.abs() >= lim {
                continue;
            }
            let (s, c) = sin_cos(x);
            let (rs, rc) = ref_sin_cos(x);
            let (es, ec) = (ulp_err(s, rs), ulp_err(c, rc));
            assert!(es < 1.0, "sin({x:e}) = {s:e}, want {rs:?}, {es} ulp");
            assert!(ec < 1.0, "cos({x:e}) = {c:e}, want {rc:?}, {ec} ulp");
            ws = ws.max(es);
            wc = wc.max(ec);
        }
        eprintln!("{name}: max error sin {ws:.4} ulp, cos {wc:.4} ulp ({n} samples)");
    }
}

#[test]
fn payne_hanek_agrees_with_the_reference_where_both_apply() {
    // `reduce_large` is only called from 2^21 up, but its arithmetic holds
    // from 2^-8; compare it with the FMA double-double reduction there.
    let mut r = rng(77);
    for _ in 0..samples() {
        let x = log_uniform(&mut r, -8, 30);
        let (y0, y1, q) = reduce_large(x);
        let (n, rr) = ref_reduce(x);
        assert!(
            y0.abs() <= core::f64::consts::FRAC_PI_4 * (1.0 + 1e-15),
            "{x:e}"
        );
        // Halfway cases may round n the other way.
        if q & 3 != n.rem_euclid(4) as u64 {
            assert!(
                (y0.abs() - core::f64::consts::FRAC_PI_4).abs() < 1e-12,
                "{x:e}: q {q} vs n {n}"
            );
            continue;
        }
        let d = dd_add((y0, y1), dd_neg(rr));
        assert!(
            d.0.abs() <= rr.0.abs() * 2f64.powi(-90),
            "{x:e}: ({y0:e}, {y1:e}) vs {rr:?}"
        );
    }
}

#[test]
fn every_range_is_within_one_ulp_of_std() {
    // std (glibc / the platform libm) reduces exactly at every magnitude, so
    // this checks the Payne-Hanek table up to f64::MAX.
    let n = samples();
    let mut r = rng(4242);
    let mut dist = [0usize; 3];
    for i in 0..n {
        let x = match i % 3 {
            0 => log_uniform(&mut r, 21, 1024),
            1 => log_uniform(&mut r, -1074 + 52, 21),
            _ => uniform(&mut r, 1e4),
        };
        let (s, c) = sin_cos(x);
        for (got, want, f) in [(s, x.sin(), "sin"), (c, x.cos(), "cos")] {
            let d = ulp_dist(got, want);
            assert!(d <= 1, "{f}({x:e}) = {got:e}, std {want:e}");
            dist[d as usize] += 1;
        }
    }
    eprintln!("vs std: {} equal, {} one ulp apart", dist[0], dist[1]);
}

#[test]
fn special_values() {
    let nan = sin_cos(f64::NAN);
    assert!(nan.0.is_nan() && nan.1.is_nan());
    for x in [f64::INFINITY, f64::NEG_INFINITY] {
        let (s, c) = sin_cos(x);
        assert!(s.is_nan() && c.is_nan(), "{x}");
    }
    let (s, c) = sin_cos(0.0);
    assert_eq!((s.to_bits(), c), (0, 1.0));
    let (s, c) = sin_cos(-0.0);
    assert_eq!((s.to_bits(), c), ((-0.0f64).to_bits(), 1.0));
    for x in [
        5e-324,
        -5e-324,
        1e-310,
        -2.2e-308,
        f64::MIN_POSITIVE,
        1e-200,
        -1e-20,
    ] {
        let (s, c) = sin_cos(x);
        assert_eq!(s.to_bits(), x.to_bits(), "sin({x:e})");
        assert_eq!(c, 1.0, "cos({x:e})");
    }
    // Hard cases for the reduction, compared with std.
    for x in [
        f64::MAX,
        -f64::MAX,
        1e22,
        f64::from_bits(0x7FE0_0000_0000_0000),    // 2^1023
        6_381_956_970_095_103.0 * 2f64.powi(797), // closest double to a multiple of pi/2
        MEDIUM_MAX,
        -MEDIUM_MAX,
        f64::from_bits(MEDIUM_MAX.to_bits() - 1),
        core::f64::consts::FRAC_PI_2,
        core::f64::consts::PI,
        core::f64::consts::FRAC_PI_4,
        -core::f64::consts::FRAC_PI_4,
        1e6 * core::f64::consts::PI,
    ] {
        let (s, c) = sin_cos(x);
        assert!(
            ulp_dist(s, x.sin()) <= 1,
            "sin({x:e}) = {s:e}, std {:e}",
            x.sin()
        );
        assert!(
            ulp_dist(c, x.cos()) <= 1,
            "cos({x:e}) = {c:e}, std {:e}",
            x.cos()
        );
    }
    assert_eq!(sin_cos(1e22).0, -0.852_200_849_767_188_8);
}

#[test]
fn fused_family_is_within_one_ulp_too() {
    let n = samples();
    let mut r = rng(0xF00D);
    let (mut w, mut differ) = (0f64, 0usize);
    for i in 0..n {
        let x = if i % 2 == 0 {
            uniform(&mut r, 1e4)
        } else {
            log_uniform(&mut r, -30, 21)
        };
        let (s, c) = sin_cos_fma(x);
        let (rs, rc) = ref_sin_cos(x);
        let (es, ec) = (ulp_err(s, rs), ulp_err(c, rc));
        assert!(
            es < 1.0 && ec < 1.0,
            "fma sin_cos({x:e}) = ({s:e}, {c:e}): {es} {ec} ulp"
        );
        w = w.max(es).max(ec);
        let (ps, pc) = sin_cos(x);
        differ +=
            usize::from(ps.to_bits() != s.to_bits()) + usize::from(pc.to_bits() != c.to_bits());
    }
    // Huge arguments: Payne-Hanek then the fused kernel.
    for _ in 0..n / 10 {
        let x = log_uniform(&mut r, 21, 1024);
        let (s, c) = sin_cos_fma(x);
        assert!(
            ulp_dist(s, x.sin()) <= 1 && ulp_dist(c, x.cos()) <= 1,
            "{x:e}"
        );
    }
    // The kernels add the polynomial as a small correction, so fusing it
    // changes the rounded result rarely (about 6 in 100 000 on [-pi/4, pi/4]).
    let mut kernel_differ = 0usize;
    for _ in 0..300_000 {
        let x = uniform(&mut r, core::f64::consts::FRAC_PI_4);
        kernel_differ += usize::from(sin_cos(x) != sin_cos_fma(x));
    }
    eprintln!(
        "fused: max error {w:.4} ulp; {differ} of {} results differ from the unfused family; \
         {kernel_differ} of 300000 on [-pi/4, pi/4]",
        2 * n
    );
    assert!(
        kernel_differ > 0,
        "the fused family should round differently somewhere"
    );
}

// ------------------------------------------------------------------- units

/// Turn, quarter turn and radians-per-unit (double-double) of a unit.
fn unit_info(unit: Angle) -> (f64, f64, Dd) {
    use super::consts::f64 as d;
    match unit {
        Angle::Radians => unreachable!(),
        Angle::Degrees => (360.0, 90.0, (d::DEG_TO_RAD, d::DEG_TO_RAD_LO)),
        Angle::Turns => (1.0, 0.25, (d::TAU, d::TAU_LO)),
        Angle::HalfTurns => (2.0, 0.5, (d::PI, d::PI_LO)),
        Angle::Gon => (400.0, 100.0, (d::GON_TO_RAD, d::GON_TO_RAD_LO)),
    }
}

/// Reference `(sin, cos)` of `x` in `unit`, independent of the library's
/// reduction: `fmod` (exact), the quadrant by plain division of a small
/// value, the remainder times the double-double factor (FMA products), the
/// Taylor kernel. `None` for an exact quarter turn (checked separately).
pub(crate) fn ref_unit(x: f64, unit: Angle) -> Option<(Dd, Dd)> {
    if unit == Angle::Radians {
        return (x.abs() < 1e9).then(|| ref_sin_cos(x));
    }
    let (t, q, c) = unit_info(unit);
    let r = x % t; // exact
    let n = (r / q).round();
    let rr = r - n * q; // exact: |r| < t, n * q exact
    if rr == 0.0 {
        return None;
    }
    let y = dd_mul((rr, 0.0), c);
    let (s, co) = ref_kernel(y);
    Some(match (n as i64).rem_euclid(4) {
        0 => (s, co),
        1 => (co, dd_neg(s)),
        2 => (dd_neg(s), dd_neg(co)),
        _ => (dd_neg(co), s),
    })
}

/// Random arguments for a unit: small, medium, near quarter turns, huge.
fn unit_args(unit: Angle, n: usize, seed: u64) -> Vec<f64> {
    let mut r = rng(seed);
    let q = if unit == Angle::Radians {
        1.0
    } else {
        unit_info(unit).1
    };
    (0..n)
        .map(|i| match i % 5 {
            0 => uniform(&mut r, 4.0 * q),
            1 => uniform(&mut r, 1e6 * q),
            2 => {
                // Next to a quarter turn.
                let k = (uniform(&mut r, 1e5)).round() * q;
                f64::from_bits(k.to_bits().wrapping_add(r() % 7).wrapping_sub(3))
            }
            3 => log_uniform(&mut r, -40, 8),
            _ => log_uniform(&mut r, 20, 1020),
        })
        .collect()
}

#[test]
fn every_unit_is_within_one_ulp_in_both_families() {
    let n = samples();
    for unit in Angle::ALL {
        let mut worst = [0f64; 2];
        for (k, x) in unit_args(unit, n, 0x51 + unit as u64)
            .into_iter()
            .enumerate()
        {
            if !x.is_finite() {
                continue; // a wrapped-around bit pattern next to 0
            }
            let Some((rs, rc)) = ref_unit(x, unit) else {
                continue;
            };
            for (f, fused) in [false, true].into_iter().enumerate() {
                let (s, c) = if fused {
                    trig1::<true>(x, unit)
                } else {
                    trig1::<false>(x, unit)
                };
                let (es, ec) = (ulp_err(s, rs), ulp_err(c, rc));
                assert!(
                    es < 1.0 && ec < 1.0,
                    "{unit:?} fused={fused} #{k} x={x:e}: sin {s:e} ({es}), cos {c:e} ({ec}), want {rs:?} {rc:?}"
                );
                worst[f] = worst[f].max(es).max(ec);
            }
        }
        eprintln!(
            "{unit:?}: max error unfused {:.4} ulp, fused {:.4} ulp",
            worst[0], worst[1]
        );
    }
}

#[test]
fn quarter_turns_are_exact_with_ieee_signs() {
    for unit in [Angle::Degrees, Angle::Turns, Angle::HalfTurns, Angle::Gon] {
        let (_, q, _) = unit_info(unit);
        for fused in [false, true] {
            let f = |x: f64| {
                if fused {
                    trig1::<true>(x, unit)
                } else {
                    trig1::<false>(x, unit)
                }
            };
            for k in -20i64..=20 {
                for big in [0.0, 2f64.powi(40), 2f64.powi(60), 1e300] {
                    // Multiples of four quarter turns keep the quadrant.
                    let base = (big / (4.0 * q)).round() * 4.0 * q;
                    let x = base * k.signum() as f64 + k as f64 * q;
                    let r4 = x % (4.0 * q); // exact
                    if r4 % q != 0.0 {
                        continue; // `base + k*q` rounded off the quarter turn
                    }
                    let (s, c) = f(x);
                    let m = (r4 / q) as i64;
                    let (ws, wc) = match m.rem_euclid(4) {
                        0 => (0.0, 1.0),
                        1 => (1.0, 0.0),
                        2 => (0.0, -1.0),
                        _ => (-1.0, 0.0),
                    };
                    assert_eq!((s.abs(), c), (f64::abs(ws), wc), "{unit:?} x={x:e}");
                    if s == 0.0 {
                        // sinPi(+n) = +0, sinPi(-n) = -0: the sign of x.
                        assert_eq!(
                            s.is_sign_negative(),
                            x.is_sign_negative(),
                            "{unit:?} sin({x:e})"
                        );
                    } else {
                        assert_eq!(s, ws, "{unit:?} sin({x:e})");
                    }
                    if c == 0.0 {
                        // cosPi(n + 1/2) = +0.
                        assert!(c.is_sign_positive(), "{unit:?} cos({x:e}) = -0");
                    }
                }
            }
            let (s, c) = f(-0.0);
            assert_eq!((s.to_bits(), c), ((-0f64).to_bits(), 1.0));
            for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let (s, c) = f(x);
                assert!(s.is_nan() && c.is_nan(), "{unit:?} {x}");
            }
        }
    }
}

#[test]
fn thirty_and_sixty_degrees() {
    for fused in [false, true] {
        let f = |x: f64| {
            if fused {
                trig1::<true>(x, Angle::Degrees)
            } else {
                trig1::<false>(x, Angle::Degrees)
            }
        };
        let (s30, c60) = (f(30.0).0, f(60.0).1);
        eprintln!(
            "fused={fused}: sin(30 deg) = {s30:?} ({}), cos(60 deg) = {c60:?} ({})",
            if s30 == 0.5 { "exact" } else { "not exact" },
            if c60 == 0.5 { "exact" } else { "not exact" }
        );
        assert!(ulp_dist(s30, 0.5) <= 1 && ulp_dist(c60, 0.5) <= 1);
        // Turns and gon: the same angles.
        let t = |x: f64, u: Angle| {
            if fused {
                trig1::<true>(x, u)
            } else {
                trig1::<false>(x, u)
            }
        };
        eprintln!(
            "  sin(1/12 turn) = {:?}, sinPi(1/6) = {:?}, sin(100/3 gon) = {:?}",
            t(1.0 / 12.0, Angle::Turns).0,
            t(1.0 / 6.0, Angle::HalfTurns).0,
            t(100.0 / 3.0, Angle::Gon).0
        );
    }
}

// --------------------------------------------------------------------- f32

/// Error of the `f32` result `got` in `f32` ulps against the reference.
fn err32(got: f32, want: Dd) -> f64 {
    let u = f64::from(ulp32(want.0 as f32));
    ((f64::from(got) - want.0) - want.1).abs() / u
}

fn ulp32(v: f32) -> f32 {
    let e = (v.to_bits() >> 23) & 0xff;
    if e > 23 {
        f32::from_bits((e - 23) << 23)
    } else {
        f32::from_bits(1 << (e.max(1) - 1))
    }
}

/// Bound for the `f32` functions: one rounding of the `f64` result, which is
/// within 1 `f64` ulp: `0.5 + 2^-28` (and the reference's own `2^-29`).
const F32_BOUND: f64 = 0.5 + 1.0 / 134_217_728.0;

fn f32_sample(r: &mut impl FnMut() -> u64) -> f32 {
    let b = r() as u32;
    f32::from_bits(b)
}

#[test]
fn f32_sampled_against_the_reference() {
    let n = samples() * 4;
    let mut r = rng(0x3232);
    let mut worst = [[0f64; 2]; 5];
    for unit in Angle::ALL {
        let mut xs: Vec<f32> = (0..n)
            .map(|_| f32_sample(&mut r))
            .filter(|x| x.is_finite())
            .collect();
        xs.extend((-720..=720).map(|i| i as f32 * 0.5));
        let (mut s, mut c) = (std::vec![0f32; xs.len()], std::vec![0f32; xs.len()]);
        for fused in [false, true] {
            if fused {
                super::sin_cos_f32_fma(&xs, unit, &mut s, &mut c);
            } else {
                super::sin_cos_f32(&xs, unit, &mut s, &mut c);
            }
            for i in 0..xs.len() {
                let x = f64::from(xs[i]);
                let (rs, rc) = match ref_unit(x, unit) {
                    Some(v) => v,
                    None if unit == Angle::Radians => ((x.sin(), 0.0), (x.cos(), 0.0)),
                    None => continue,
                };
                let (es, ec) = (err32(s[i], rs), err32(c[i], rc));
                assert!(
                    es <= F32_BOUND && ec <= F32_BOUND,
                    "{unit:?} {x:e}: {es} {ec}"
                );
                let w = &mut worst[unit as usize][usize::from(fused)];
                *w = w.max(es).max(ec);
            }
        }
    }
    eprintln!("f32 max error (unfused, fused) per unit: {worst:?}");
}

/// Every finite `f32`, every unit, both families, sin and cos.
/// `cargo test --release -- --ignored --nocapture f32_exhaustive`
#[test]
#[ignore = "exhaustive, about 5 minutes in release on 16 threads"]
fn f32_exhaustive() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let t0 = std::time::Instant::now();
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let checked = AtomicU64::new(0);
    let worst = std::sync::Mutex::new([[0f64; 2]; 5]);
    let wrong_rounding = AtomicU64::new(0);
    std::thread::scope(|sc| {
        for t in 0..threads {
            let (checked, worst, wrong_rounding) = (&checked, &worst, &wrong_rounding);
            sc.spawn(move || {
                const CH: u32 = 1 << 16;
                let (mut xs, mut s, mut c) = (
                    std::vec![0f32; CH as usize],
                    std::vec![0f32; CH as usize],
                    std::vec![0f32; CH as usize],
                );
                let mut local = [[0f64; 2]; 5];
                let mut blk = t as u32;
                while (u64::from(blk) * u64::from(CH)) < (1u64 << 32) {
                    for (j, x) in xs.iter_mut().enumerate() {
                        *x = f32::from_bits(blk * CH + j as u32);
                    }
                    for unit in Angle::ALL {
                        for fused in [false, true] {
                            if fused {
                                crate::circle::sin_cos_f32_fma(&xs, unit, &mut s, &mut c);
                            } else {
                                crate::circle::sin_cos_f32(&xs, unit, &mut s, &mut c);
                            }
                            for i in 0..xs.len() {
                                let x = f64::from(xs[i]);
                                if !x.is_finite() {
                                    assert!(s[i].is_nan() && c[i].is_nan());
                                    continue;
                                }
                                let (rs, rc) = if unit == Angle::Radians {
                                    ((x.sin(), 0.0), (x.cos(), 0.0))
                                } else {
                                    match ref_unit_fast(x, unit) {
                                        Some(v) => v,
                                        None => continue,
                                    }
                                };
                                let (es, ec) = (err32(s[i], rs), err32(c[i], rc));
                                assert!(
                                    es <= F32_BOUND && ec <= F32_BOUND,
                                    "{unit:?} fused={fused} {x:e}: {es} {ec}"
                                );
                                if s[i] != rs.0 as f32 || c[i] != rc.0 as f32 {
                                    wrong_rounding.fetch_add(1, Ordering::Relaxed);
                                }
                                let w = &mut local[unit as usize][usize::from(fused)];
                                *w = w.max(es).max(ec);
                            }
                            checked.fetch_add(u64::from(CH), Ordering::Relaxed);
                        }
                    }
                    blk += threads as u32;
                }
                let mut g = worst.lock().unwrap();
                for u in 0..5 {
                    for f in 0..2 {
                        g[u][f] = g[u][f].max(local[u][f]);
                    }
                }
            });
        }
    });
    eprintln!(
        "f32 exhaustive: {} (input, unit, family) cases in {:.1} s; max error (unfused, fused) per unit {:?}; {} results differ from the rounded f64 reference",
        checked.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
        worst.lock().unwrap(),
        wrong_rounding.load(Ordering::Relaxed)
    );
    // Each case was checked against `F32_BOUND` above; this also fails if no
    // case of a unit or family ran (a worst of 0) or a worst went NaN.
    for (unit, w) in Angle::ALL.iter().zip(worst.lock().unwrap().iter()) {
        assert!(
            w.iter().all(|&e| e > 0.0 && e <= F32_BOUND),
            "{unit:?} max error (unfused, fused) {w:?} not in (0, {F32_BOUND}]"
        );
    }
    // Correctly rounded: every result is the reference rounded to `f32`.
    assert_eq!(
        wrong_rounding.load(Ordering::Relaxed),
        0,
        "results differ from the rounded f64 reference"
    );
}

/// [`ref_unit`] with `std`'s `sin`/`cos` instead of the Taylor kernel:
/// `sin(y0 + y1) = sin y0 + y1 cos y0` to far below an `f32` ulp.
fn ref_unit_fast(x: f64, unit: Angle) -> Option<(Dd, Dd)> {
    let (t, q, c) = unit_info(unit);
    let r = x % t;
    let n = (r / q).round();
    let rr = r - n * q;
    if rr == 0.0 {
        return None;
    }
    let y = dd_mul((rr, 0.0), c);
    let (sy, cy) = y.0.sin_cos();
    let (s, co) = ((sy + y.1 * cy, 0.0), (cy - y.1 * sy, 0.0));
    Some(match (n as i64).rem_euclid(4) {
        0 => (s, co),
        1 => (co, dd_neg(s)),
        2 => (dd_neg(s), dd_neg(co)),
        _ => (dd_neg(co), s),
    })
}

#[test]
fn portable_slices_match_the_scalar_path_and_panic_on_mismatch() {
    let xs = unit_args(Angle::Degrees, 1000, 5);
    let (mut s, mut c) = (std::vec![0.0; 1000], std::vec![0.0; 1000]);
    super::sin_cos_f64(&xs, Angle::Degrees, &mut s, &mut c);
    let mut s1 = std::vec![0.0; 1000];
    super::sin_f64(&xs, Angle::Degrees, &mut s1);
    for i in 0..1000 {
        let (ws, wc) = trig1::<false>(xs[i], Angle::Degrees);
        assert_eq!(
            (s[i].to_bits(), c[i].to_bits(), s1[i].to_bits()),
            (ws.to_bits(), wc.to_bits(), ws.to_bits())
        );
    }
    #[cfg(panic = "unwind")]
    {
        let r = std::panic::catch_unwind(|| {
            super::sin_cos_f64(&[1.0; 4], Angle::Radians, &mut [0.0; 4], &mut [0.0; 3])
        });
        assert!(r.is_err());
        let r =
            std::panic::catch_unwind(|| super::cos_f32(&[1.0; 4], Angle::Radians, &mut [0.0; 5]));
        assert!(r.is_err());
    }
}

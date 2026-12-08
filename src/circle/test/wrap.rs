//! `wrap` against `fmod` (exact) for the units with a whole turn, and
//! against exact big-integer arithmetic for radians.

use super::Angle;
use super::scalar::wrap1;
use super::trig_tests::{log_uniform, rng, uniform};
use super::units::tests::{Big, F, S, pi, ratio, scaled, ulp_scaled};
use std::vec::Vec;

/// The definition: `fmod`, then one correction into `[-T/2, T/2)`.
fn by_fmod(x: f64, t: f64) -> f64 {
    let r = x % t;
    if r >= t / 2.0 {
        r - t
    } else if r < -t / 2.0 {
        r + t
    } else {
        r
    }
}

fn by_fmod32(x: f32, t: f32) -> f32 {
    let r = x % t;
    if r >= t / 2.0 {
        r - t
    } else if r < -t / 2.0 {
        r + t
    } else {
        r
    }
}

const TURNED: [(Angle, f64); 4] = [
    (Angle::Degrees, 360.0),
    (Angle::Turns, 1.0),
    (Angle::HalfTurns, 2.0),
    (Angle::Gon, 400.0),
];

fn inputs(t: f64, n: usize, seed: u64) -> Vec<f64> {
    let mut r = rng(seed);
    let mut v: Vec<f64> = (0..n)
        .map(|i| match i % 6 {
            0 => uniform(&mut r, 3.0 * t),
            1 => (uniform(&mut r, 1e6) * 2.0).round() * t / 2.0, // multiples of T/2
            2 => log_uniform(&mut r, -1074 + 52, 0),
            3 => log_uniform(&mut r, 0, 60),
            4 => log_uniform(&mut r, 60, 1024),
            _ => {
                let k = (uniform(&mut r, 1e9)).round() * t / 2.0;
                f64::from_bits(k.to_bits().wrapping_add(r() % 5).wrapping_sub(2))
            }
        })
        .collect();
    for k in -8..=8 {
        let h = f64::from(k) * t / 2.0;
        v.extend([h, -h, h.next_up(), h.next_down()]);
    }
    v.extend([
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        f64::MAX,
        -f64::MAX,
        2f64.powi(49),
        2f64.powi(52),
        -(2f64.powi(53)),
    ]);
    v.extend([
        2f64.powi(50).next_down(),
        2f64.powi(52).next_down(),
        2f64.powi(49).next_up(),
    ]);
    v
}

#[test]
fn units_are_exact_fmod_plus_one_correction() {
    for (unit, t) in TURNED {
        let a = inputs(t, 200_000, 7 + unit as u64);
        let mut out = std::vec![0.0; a.len()];
        super::wrap_f64(&a, unit, &mut out);
        for (&x, &got) in a.iter().zip(&out) {
            let want = by_fmod(x, t);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{unit:?} wrap({x:e}) = {got:e}, fmod gives {want:e}"
            );
            assert!(
                (-t / 2.0..t / 2.0).contains(&got),
                "{unit:?} {x:e} -> {got:e}"
            );
        }
        let a32: Vec<f32> = a
            .iter()
            .map(|&x| x as f32)
            .filter(|x| x.is_finite())
            .collect();
        let mut out32 = std::vec![0f32; a32.len()];
        super::wrap_f32(&a32, unit, &mut out32);
        for (&x, &got) in a32.iter().zip(&out32) {
            let want = by_fmod32(x, t as f32);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{unit:?} f32 wrap({x:e}) = {got:e}, fmod gives {want:e}"
            );
        }
    }
}

#[test]
fn boundaries_and_specials() {
    let w = |x: f64, u: Angle| wrap1(x, u);
    assert_eq!(w(180.0, Angle::Degrees), -180.0);
    assert_eq!(w(-180.0, Angle::Degrees), -180.0);
    assert_eq!(w(540.0, Angle::Degrees), -180.0);
    assert_eq!(w(-540.0, Angle::Degrees), -180.0);
    assert_eq!(
        w(179.999_999_999_999_97, Angle::Degrees),
        179.999_999_999_999_97
    );
    assert_eq!(w(0.5, Angle::Turns), -0.5);
    assert_eq!(w(1.0, Angle::HalfTurns), -1.0);
    assert_eq!(w(200.0, Angle::Gon), -200.0);
    assert_eq!(w(359.0, Angle::Degrees), -1.0);
    assert_eq!(w(1e300, Angle::Degrees), by_fmod(1e300, 360.0));
    for u in Angle::ALL {
        assert_eq!(w(-0.0, u).to_bits(), (-0f64).to_bits(), "{u:?}");
        assert_eq!(w(0.0, u).to_bits(), 0f64.to_bits(), "{u:?}");
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(w(x, u).is_nan(), "{u:?} {x}");
        }
    }
    // fmod keeps the sign of x on an exact multiple: -360 -> -0.
    assert_eq!(w(-360.0, Angle::Degrees).to_bits(), (-0f64).to_bits());
    assert_eq!(w(360.0, Angle::Degrees).to_bits(), 0f64.to_bits());
    // Radians: PI (the double) is below pi, so it stays; 2pi wraps to a tiny value.
    use super::consts::f64 as d;
    assert_eq!(w(d::PI, Angle::Radians), d::PI);
    assert_eq!(w(-d::PI, Angle::Radians), -d::PI);
    assert_eq!(w(1.0, Angle::Radians), 1.0);
    let tiny = w(d::TAU, Angle::Radians);
    assert_eq!(tiny, -d::TAU_LO, "TAU - 2pi = -TAU_LO to double precision");
}

/// `|r - (x - 2pi m)|` in ulps of `r`, exactly (`m` from `x - r`).
fn radians_error(x: f64, r: f64) -> f64 {
    let m = ((x - r) / core::f64::consts::TAU).round();
    assert!(m.abs() < 2f64.powi(60));
    let m = m as i128;
    // Signed big values as (negative, magnitude), all scaled by 2^(S + F).
    let sub = |(an, a): (bool, Big), (bn, b): (bool, Big)| -> (bool, Big) {
        if an != bn {
            (an, a.add(&b))
        } else if a.cmp(&b).is_ge() {
            (an, a.sub(&b))
        } else {
            (!an, b.sub(&a))
        }
    };
    let xs = (x < 0.0, scaled(x).shl(F));
    let ms = (
        m < 0,
        Big::from_u128(2 * m.unsigned_abs()).mul(&pi()).shl(S),
    );
    let v = sub(xs, ms);
    let d = sub(v, (r < 0.0, scaled(r).shl(F)));
    ratio(&d.1, &ulp_scaled(r, false).shl(F))
}

#[test]
fn radians_round_once() {
    let mut r = rng(0x2A);
    let mut worst = 0f64;
    let mut xs: Vec<f64> = (0..20_000)
        .map(|i| match i % 4 {
            0 => uniform(&mut r, 20.0),
            1 => log_uniform(&mut r, -30, 50),
            2 => {
                // Next to multiples of pi, where the result is near +-pi or 0.
                let k = uniform(&mut r, 1e6).round() * core::f64::consts::PI;
                f64::from_bits(k.to_bits().wrapping_add(r() % 9).wrapping_sub(4))
            }
            _ => uniform(&mut r, 2_097_152.0),
        })
        .collect();
    xs.extend([
        6_381_956_970_095_103.0 * 2f64.powi(-20),
        2_097_152.0,
        -2_097_152.0,
    ]);
    for &x in &xs {
        let got = wrap1(x, Angle::Radians);
        let pi = super::consts::f64::PI;
        assert!(
            (-pi..=pi).contains(&got),
            "wrap({x:e}) = {got:e} out of range"
        );
        if got == 0.0 {
            assert!(x == 0.0);
            continue;
        }
        let e = radians_error(x, got);
        assert!(e <= 0.5 + 1e-6, "wrap({x:e}) = {got:e}: {e} ulp");
        worst = worst.max(e);
    }
    eprintln!(
        "wrap radians: max error {worst:.6} ulp over {} inputs (< 2^50)",
        xs.len()
    );
}

#[test]
fn radians_huge_agree_with_libm() {
    // std's sin/cos reduce exactly; atan2 of them is the wrapped angle to ~1 ulp.
    let mut r = rng(0x77);
    for _ in 0..20_000 {
        let x = log_uniform(&mut r, 21, 1024);
        let got = wrap1(x, Angle::Radians);
        let want = x.sin().atan2(x.cos());
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1e-3),
            "wrap({x:e}) = {got:e}, libm {want:e}"
        );
    }
}

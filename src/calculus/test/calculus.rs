//! The portable calculus functions against double-double references and
//! known integrals.

use super::*;
use crate::circle::trig_tests::{dd_add, dd_mul, rng, uniform};
use std::vec;
use std::vec::Vec;

/// Horner in double-double: `(p, p')` to ~2^-100 relative of the terms.
fn ref_horner(c: &[f64], x: f64) -> ((f64, f64), (f64, f64)) {
    let (mut p, mut d) = ((0.0, 0.0), (0.0, 0.0));
    for &k in c.iter().rev() {
        d = dd_add(dd_mul(d, (x, 0.0)), p);
        p = dd_add(dd_mul(p, (x, 0.0)), (k, 0.0));
    }
    (p, d)
}

fn abs_poly(c: &[f64], x: f64) -> (f64, f64) {
    // sum |c_k| |x|^k and sum k |c_k| |x|^(k-1)
    let (mut p, mut d) = (0.0, 0.0);
    for &k in c.iter().rev() {
        d = d * x.abs() + p;
        p = p * x.abs() + k.abs();
    }
    (p, d)
}

#[test]
fn poly_eval_is_within_the_horner_bound_in_both_families() {
    let mut r = rng(0xC0FF);
    let u = f64::EPSILON / 2.0;
    let (mut differ, mut worst) = (0usize, [0f64; 2]);
    for deg in [0usize, 1, 2, 5, 8, 16, 31] {
        let c: Vec<f64> = (0..=deg).map(|_| uniform(&mut r, 2.0)).collect();
        let x: Vec<f64> = (0..997).map(|_| uniform(&mut r, 1.5)).collect();
        let n = deg as f64;
        let (mut p, mut d) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        let (mut pf, mut df) = (vec![0.0; x.len()], vec![0.0; x.len()]);
        poly_eval_deriv_f64(&c, &x, &mut p, &mut d);
        poly_eval_deriv_f64_fma(&c, &x, &mut pf, &mut df);
        let mut p1 = vec![0.0; x.len()];
        poly_eval_f64(&c, &x, &mut p1);
        for i in 0..x.len() {
            assert_eq!(
                p1[i].to_bits(),
                p[i].to_bits(),
                "value-only and value+derivative differ"
            );
            let ((rp, rpl), (rd, rdl)) = ref_horner(&c, x[i]);
            let (ap, ad) = abs_poly(&c, x[i]);
            for (f, (gp, gd)) in [(p[i], d[i]), (pf[i], df[i])].into_iter().enumerate() {
                let ep = ((gp - rp) - rpl).abs();
                let ed = ((gd - rd) - rdl).abs();
                assert!(
                    ep <= (2.0 * n + 1.0) * u * ap,
                    "deg {deg} x {} p err {ep:e} > bound",
                    x[i]
                );
                assert!(
                    ed <= (2.0 * n * n + 2.0) * u * ad.max(f64::MIN_POSITIVE),
                    "deg {deg} p' err {ed:e}"
                );
                if ap > 0.0 {
                    worst[f] = worst[f].max(ep / (u * ap));
                }
            }
            differ += usize::from(p[i] != pf[i]);
        }
    }
    eprintln!(
        "poly_eval_f64: max error / (u sum|c||x|^k): unfused {:.2}, fused {:.2}; {differ} values differ",
        worst[0], worst[1]
    );
    assert!(differ > 0);
}

#[test]
fn poly_eval_f32_is_within_the_horner_bound() {
    let mut r = rng(0xF32);
    let u = f64::from(f32::EPSILON) / 2.0;
    for deg in [0usize, 3, 8, 20] {
        let c: Vec<f32> = (0..=deg).map(|_| uniform(&mut r, 2.0) as f32).collect();
        let c64: Vec<f64> = c.iter().map(|&v| f64::from(v)).collect();
        let x: Vec<f32> = (0..301).map(|_| uniform(&mut r, 1.2) as f32).collect();
        for fused in [false, true] {
            let (mut p, mut d) = (vec![0f32; x.len()], vec![0f32; x.len()]);
            if fused {
                poly_eval_deriv_f32_fma(&c, &x, &mut p, &mut d);
            } else {
                poly_eval_deriv_f32(&c, &x, &mut p, &mut d);
            }
            for i in 0..x.len() {
                let ((rp, _), (rd, _)) = ref_horner(&c64, f64::from(x[i]));
                let (ap, ad) = abs_poly(&c64, f64::from(x[i]));
                let n = deg as f64;
                assert!((f64::from(p[i]) - rp).abs() <= (2.0 * n + 1.0) * u * ap);
                assert!((f64::from(d[i]) - rd).abs() <= (2.0 * n * n + 2.0) * u * ad.max(1e-30));
            }
        }
    }
    let mut out = [9f32; 2];
    poly_eval_f32(&[], &[1.0, 2.0], &mut out);
    assert_eq!(out, [0.0, 0.0]);
}

#[test]
fn coefficient_derivative_and_integral_round_once() {
    let c = [1.0, -2.0, 0.5, 3.0]; // 1 - 2x + x^2/2 + 3x^3
    let mut d = [0.0; 3];
    poly_derivative_f64(&c, &mut d);
    assert_eq!(d, [-2.0, 1.0, 9.0]);
    let mut i = [0.0; 5];
    poly_integral_f64(&c, 7.0, &mut i);
    assert_eq!(i, [7.0, 1.0, -1.0, 0.5 / 3.0, 0.75]);
    // d/dx of the integral gives back c where k * (c / k) is exact.
    let mut back = [0.0; 4];
    poly_derivative_f64(&i, &mut back);
    assert_eq!(back, c);
    let mut r = rng(4);
    let c: Vec<f64> = (0..40).map(|_| uniform(&mut r, 10.0)).collect();
    let mut d = vec![0.0; 39];
    poly_derivative_f64(&c, &mut d);
    let mut it = vec![0.0; 41];
    poly_integral_f64(&c, 0.0, &mut it);
    for k in 0..39 {
        assert_eq!(d[k].to_bits(), ((k + 1) as f64 * c[k + 1]).to_bits());
    }
    for k in 0..40 {
        assert_eq!(it[k + 1].to_bits(), (c[k] / (k + 1) as f64).to_bits());
    }
    let mut d32 = [0f32; 2];
    poly_derivative_f32(&[5.0, 1.5, 0.25], &mut d32);
    assert_eq!(d32, [1.5, 0.5]);
    let mut i32_ = [0f32; 3];
    poly_integral_f32(&[1.0, 1.0], -1.0, &mut i32_);
    assert_eq!(i32_, [-1.0, 1.0, 0.5]);
    let mut none = [0.0; 0];
    poly_derivative_f64(&[], &mut none);
    poly_derivative_f64(&[3.0], &mut none);
    #[cfg(panic = "unwind")]
    {
        let r = std::panic::catch_unwind(|| poly_integral_f64(&[1.0], 0.0, &mut [0.0; 1]));
        assert!(r.is_err());
        let r = std::panic::catch_unwind(|| poly_derivative_f32(&[1.0, 2.0], &mut [0.0; 2]));
        assert!(r.is_err());
    }
}

fn samples(n: usize, a: f64, b: f64, f: impl Fn(f64) -> f64) -> (Vec<f64>, f64) {
    let h = (b - a) / (n - 1) as f64;
    ((0..n).map(|i| f(a + i as f64 * h)).collect(), h)
}

#[test]
fn known_integrals() {
    for sum in [Summation::Plain, Summation::Compensated] {
        for n in [2usize, 3, 4, 5, 6, 17, 33, 100, 101, 1000, 1001] {
            // x^3 on [0, 1]: Simpson (and 3/8 for odd interval counts) exact.
            let (y, h) = samples(n, 0.0, 1.0, |x| x * x * x);
            if n >= 3 {
                let s = simpson_f64(&y, h, sum);
                assert!(
                    (s - 0.25).abs() <= 8.0 * f64::EPSILON,
                    "{n} {sum:?}: simpson x^3 = {s}"
                );
            }
            // Trapezoid on x^3: exactly 1/4 + h^2/4.
            let t = trapezoid_f64(&y, h, sum);
            assert!(
                (t - (0.25 + h * h / 4.0)).abs() <= 8.0 * f64::EPSILON,
                "{n}: trapezoid x^3 = {t}"
            );
            // sin on [0, pi]: the trapezoid sum is h cot(h/2) exactly.
            let (y, h) = samples(n, 0.0, core::f64::consts::PI, f64::sin);
            let t = trapezoid_f64(&y, h, sum);
            let want = h / (h / 2.0).tan();
            assert!(
                (t - want).abs() <= 1e-14,
                "{n}: trapezoid sin = {t}, want {want}"
            );
            if n >= 5 {
                let s = simpson_f64(&y, h, sum);
                let bound = core::f64::consts::PI * h.powi(4) / 180.0 * 1.5 + 1e-14;
                assert!(
                    (s - 2.0).abs() <= bound,
                    "{n}: simpson sin = {s}, err {:e} > {bound:e}",
                    (s - 2.0).abs()
                );
            }
        }
    }
    assert_eq!(trapezoid_f64(&[], 1.0, Summation::Plain), 0.0);
    assert_eq!(trapezoid_f64(&[5.0], 1.0, Summation::Plain), 0.0);
    assert_eq!(simpson_f64(&[5.0], 1.0, Summation::Plain), 0.0);
    assert_eq!(simpson_f64(&[1.0, 3.0], 0.5, Summation::Plain), 1.0);
    // f32 samples, summed in f64.
    let y: Vec<f32> = (0..=1000).map(|i| (i as f32 / 1000.0).powi(3)).collect();
    let s = simpson_f32(&y, 0.001, Summation::Plain);
    assert!((s - 0.25).abs() <= 2.0 * f32::EPSILON, "{s}");
}

/// Exact-ish sum (double-double) of `y`.
fn ref_sum(y: &[f64]) -> f64 {
    let mut s = (0.0, 0.0);
    for &v in y {
        s = dd_add(s, (v, 0.0));
    }
    s.0 + s.1
}

#[test]
fn compensated_summation_survives_cancellation() {
    let mut r = rng(77);
    // Large terms that cancel plus small ones: plain summation loses them.
    let mut y: Vec<f64> = Vec::new();
    for _ in 0..5000 {
        let big = uniform(&mut r, 1e16);
        y.extend([big, uniform(&mut r, 1.0), -big, uniform(&mut r, 1.0)]);
    }
    y.push(0.0);
    y.insert(0, 0.0);
    let want = ref_sum(&y);
    let plain = trapezoid_f64(&y, 1.0, Summation::Plain);
    let comp = trapezoid_f64(&y, 1.0, Summation::Compensated);
    let abs_sum: f64 = y.iter().map(|v| v.abs()).sum();
    eprintln!("cancellation: exact {want:e}, plain {plain:e}, compensated {comp:e}");
    assert!(
        (comp - want).abs() <= 4.0 * f64::EPSILON * want.abs() + 1e-30 * abs_sum,
        "{comp} vs {want}"
    );
    assert!((plain - want).abs() <= (y.len() as f64 / 16.0 + 32.0) * f64::EPSILON * abs_sum);
}

#[test]
fn cumulative_trapezoid() {
    let (y, h) = samples(1001, 0.0, core::f64::consts::PI, f64::sin);
    for sum in [Summation::Plain, Summation::Compensated] {
        let mut out = vec![9.0; y.len()];
        cumulative_trapezoid_f64(&y, h, sum, &mut out);
        assert_eq!(out[0], 0.0);
        // Running integral of sin is 1 - cos, to the trapezoid's h^2 error.
        for (i, &o) in out.iter().enumerate() {
            let x = i as f64 * h;
            assert!(
                (o - (1.0 - x.cos())).abs() <= h * h * 0.2 + 1e-14,
                "{i}: {o}"
            );
        }
        let t = trapezoid_f64(&y, h, sum);
        assert!((out[1000] - t).abs() <= 1e-14);
    }
    let mut o32 = [0f32; 3];
    cumulative_trapezoid_f32(&[1.0, 1.0, 3.0], 0.5, Summation::Plain, &mut o32);
    assert_eq!(o32, [0.0, 0.5, 1.5]);
    let mut e: [f64; 0] = [];
    cumulative_trapezoid_f64(&[], 1.0, Summation::Plain, &mut e);
    let mut one = [9.0];
    cumulative_trapezoid_f64(&[5.0], 1.0, Summation::Compensated, &mut one);
    assert_eq!(one, [0.0]);
    #[cfg(panic = "unwind")]
    {
        let r = std::panic::catch_unwind(|| {
            cumulative_trapezoid_f64(&[1.0, 2.0], 1.0, Summation::Plain, &mut [0.0; 1])
        });
        assert!(r.is_err());
    }
}

/// The blocked order against the old sequential loop and a double-double
/// reference: plain within `(i/16 + 5) u sum |d|` of the exact running sum
/// (so within `(i + i/16 + 5) u sum |d|` of the sequential loop),
/// compensated within `2u |out| + 1e-30 sum |d|`.
#[test]
fn cumulative_trapezoid_order_and_bound() {
    let mut r = rng(77);
    for len in (0..70).chain([1000, 4099]) {
        let y: Vec<f64> = (0..len).map(|_| uniform(&mut r, 1e3)).collect();
        let h = 0.37;
        let (mut plain, mut comp) = (vec![0.0; len], vec![0.0; len]);
        cumulative_trapezoid_f64(&y, h, Summation::Plain, &mut plain);
        cumulative_trapezoid_f64(&y, h, Summation::Compensated, &mut comp);
        let (mut seq, mut exact, mut abs) = (0.0, (0.0, 0.0), 0.0);
        let u = f64::EPSILON / 2.0;
        for i in 0..len {
            if i > 0 {
                let d = h * 0.5 * (y[i - 1] + y[i]);
                seq += d;
                exact = dd_add(exact, (d, 0.0));
                abs += d.abs();
            }
            let bound = ((i / 16) as f64 + 5.0) * u * abs;
            assert!(
                (plain[i] - exact.0).abs() <= bound + u * exact.0.abs(),
                "{len} {i}"
            );
            assert!(
                (plain[i] - seq).abs() <= bound + i as f64 * u * abs,
                "{len} {i}"
            );
            assert!(
                (comp[i] - exact.0).abs() <= 2.0 * u * exact.0.abs() + 1e-30 * abs,
                "{len} {i}"
            );
        }
    }
}

#[test]
#[cfg(panic = "unwind")]
fn length_mismatches_panic() {
    let r = std::panic::catch_unwind(|| poly_eval_f64(&[1.0], &[1.0, 2.0], &mut [0.0; 1]));
    assert!(r.is_err());
    let r = std::panic::catch_unwind(|| {
        poly_eval_deriv_f32_fma(&[1.0], &[1.0, 2.0], &mut [0.0; 2], &mut [0.0; 3])
    });
    assert!(r.is_err());
}

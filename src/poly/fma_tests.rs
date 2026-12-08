//! The software FMA against `std`'s `mul_add` (hardware FMA or libm's
//! correctly rounded `fma`), bit for bit.

use super::*;
use crate::poly::tests::rng;

fn same64(a: f64, b: f64, c: f64) {
    let (got, want) = (fma_f64(a, b, c), a.mul_add(b, c));
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "fma({a:e}, {b:e}, {c:e}) = {got:e} ({:#x}), want {want:e} ({:#x})",
        got.to_bits(),
        want.to_bits()
    );
}

fn same32(a: f32, b: f32, c: f32) {
    let (got, want) = (fma_f32(a, b, c), a.mul_add(b, c));
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "fma({a:e}, {b:e}, {c:e}) = {got:e}, want {want:e}"
    );
}

#[test]
fn fma_f64_matches_std() {
    let mut r = rng(0x5EED);
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MAX,
        f64::MIN_POSITIVE,
        5e-324,
        -5e-324,
        1.5,
        3.0,
    ];
    for &a in &specials {
        for &b in &specials {
            for &c in &specials {
                same64(a, b, c);
            }
        }
    }
    for i in 0..2_000_000u32 {
        let (a, b, c) = match i % 5 {
            // Any bit pattern.
            0 => (
                f64::from_bits(r()),
                f64::from_bits(r()),
                f64::from_bits(r()),
            ),
            // Product and addend of similar size: cancellation.
            1 => {
                let a = f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12));
                let b = f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12));
                let c = -(a * b)
                    * (1.0
                        + (r() % 7) as f64 * f64::EPSILON * if r() & 1 == 0 { 1.0 } else { -1.0 });
                (a, b, c)
            }
            // Short mantissas: exact products and ties.
            2 => {
                let m = |x: u64| (x % (1 << 27)) as f64 * 2f64.powi((x >> 40) as i32 % 60 - 30);
                (
                    m(r()),
                    m(r()),
                    m(r()) * if r() & 1 == 0 { 1.0 } else { -1.0 },
                )
            }
            // Results near and in the subnormal range.
            3 => {
                let a = f64::from_bits((r() >> 12) | (((r() % 200) + 400) << 52));
                let b = f64::from_bits((r() >> 12) | (((r() % 200) + 400) << 52));
                let c = f64::from_bits(r() % (1 << 54)) * if r() & 1 == 0 { 1.0 } else { -1.0 };
                (a, b, c)
            }
            // Near overflow.
            _ => {
                let a = f64::from_bits((r() >> 12) | (((r() % 40) + 1530) << 52));
                let b = f64::from_bits((r() >> 12) | (((r() % 40) + 1530) << 52));
                (a, b, -f64::MAX * (r() % 3) as f64 * 0.5)
            }
        };
        same64(a, b, c);
    }
}

#[test]
fn fma_f32_matches_std() {
    let mut r = rng(0xF32);
    for i in 0..4_000_000u32 {
        let (a, b, c) = if i % 2 == 0 {
            (
                f32::from_bits(r() as u32),
                f32::from_bits(r() as u32),
                f32::from_bits(r() as u32),
            )
        } else {
            let a = f32::from_bits(0x3F80_0000 | (r() as u32 >> 9));
            let b = f32::from_bits(0x3F80_0000 | (r() as u32 >> 9));
            let c = -(a * b) * (1.0 + (r() % 5) as f32 * f32::EPSILON);
            (a, b, c)
        };
        same32(a, b, c);
    }
}

#[test]
fn two_prod_err_is_exact() {
    let mut r = rng(2);
    for _ in 0..100_000 {
        let a = f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12))
            * 2f64.powi((r() % 200) as i32 - 100);
        let b = f64::from_bits(0x3FF0_0000_0000_0000 | (r() >> 12))
            * 2f64.powi((r() % 200) as i32 - 100);
        let p = a * b;
        assert_eq!(two_prod_err(a, b, p).to_bits(), a.mul_add(b, -p).to_bits());
    }
}

//! The software FMA against `std`'s `mul_add` (hardware FMA or libm's
//! correctly rounded `fma`), bit for bit.

use super::*;
use crate::poly::tests::rng;

/// `std`'s `mul_add` as the reference, except on musl without an FMA unit.
/// There `mul_add` is musl's software `fma`, which is not correctly
/// rounded: for `z = 0` it returns `x*y + z` (a nonzero product that rounds
/// to `-0` comes back `+0`), and on i386 its x87 `long double` path rounds
/// twice (`fma(1.710644783148728e153, 3.850803040259031e154, -0)` is one ulp
/// off). There the reference is [`fma_f64_exact`], the integer path, which
/// the glibc and hardware-FMA runs check against `mul_add` bit for bit.
pub(crate) fn ref_fma64(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(all(target_env = "musl", not(target_feature = "fma"))) {
        return fma_f64_exact(a, b, c);
    }
    a.mul_add(b, c)
}

/// [`ref_fma64`] for `f32`.
pub(crate) fn ref_fma32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_env = "musl")
        && c == 0.0
        && a * b == 0.0
        && a != 0.0
        && b != 0.0
        && (a * b).is_finite()
    {
        return a * b;
    }
    a.mul_add(b, c)
}

fn same64(a: f64, b: f64, c: f64) {
    let (got, want) = (fma_f64(a, b, c), ref_fma64(a, b, c));
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "fma({a:e}, {b:e}, {c:e}) = {got:e} ({:#x}), want {want:e} ({:#x})",
        got.to_bits(),
        want.to_bits()
    );
}

fn same32(a: f32, b: f32, c: f32) {
    let (got, want) = (fma_f32(a, b, c), ref_fma32(a, b, c));
    assert!(
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
        "fma({a:e}, {b:e}, {c:e}) = {got:e}, want {want:e}"
    );
}

#[test]
fn fma_f64_matches_std() {
    cases_f64(&mut same64);
    cases_f64_in_range(1_000_000, &mut same64);
    cases_f64(&mut |a, b, c| {
        let (x, y) = (fma_f64(a, b, c), fma_f64_exact(a, b, c));
        assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
    });
}

/// The `f64` cases: every triple of specials, then 2M edge cases
/// (any bit pattern, cancellation, short mantissas, subnormal results, near
/// overflow, in turn).
pub(crate) fn cases_f64(f: &mut impl FnMut(f64, f64, f64)) {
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
                f(a, b, c);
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
        f(a, b, c);
    }
}

#[test]
fn fma_f32_matches_std() {
    cases_f32(&mut same32);
}

/// The 4M `f32` cases: any bit pattern and cancellation, alternating.
pub(crate) fn cases_f32(f: &mut impl FnMut(f32, f32, f32)) {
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
        f(a, b, c);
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

/// Random `f64` triples inside the range the SIMD software `fma` keeps in
/// lanes (`poly::softfma`), half of them with heavy cancellation, and a few
/// zeros: the lane path itself, not its fallback.
pub(crate) fn cases_f64_in_range(n: usize, f: &mut impl FnMut(f64, f64, f64)) {
    let mut r = rng(0x50F7);
    // 2^-400 .. 2^400, either sign.
    let num = |r: &mut dyn FnMut() -> u64| {
        let (sign, m, e) = (r() & (1 << 63), r() >> 12, r() % 801 + 623);
        f64::from_bits(sign | m | (e << 52))
    };
    for i in 0..n {
        let a = num(&mut r);
        let b = num(&mut r);
        let c = match i % 4 {
            0 => num(&mut r),
            1 => -(a * b) * (1.0 + ((r() % 9) as f64 - 4.0) * f64::EPSILON),
            2 => -(a * b),
            _ => 0.0,
        };
        let (a, b) = if i % 97 == 0 { (0.0, b) } else { (a, b) };
        f(a, b, c);
    }
}

/// Checks a SIMD `fma` (lanes of `L`) against `mul_add` on every case of
/// [`cases_f64`] and 1M of [`cases_f64_in_range`], grouped `L` at a time
/// (so in-range and out-of-range lanes share vectors).
#[cfg_attr(
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(
            target_arch = "wasm32",
            any(feature = "wasm-simd", target_feature = "simd128")
        )
    )),
    allow(dead_code, reason = "used by the x86 and wasm SIMD bindings")
)]
pub(crate) fn check_simd_f64<const L: usize>(f: impl Fn([f64; L], [f64; L], [f64; L]) -> [f64; L]) {
    let mut v = std::vec::Vec::new();
    cases_f64(&mut |a, b, c| v.push((a, b, c)));
    cases_f64_in_range(1_000_000, &mut |a, b, c| v.push((a, b, c)));
    for ch in v.chunks(L) {
        let get = |k: usize| {
            core::array::from_fn(|j| {
                [ch[j % ch.len()].0, ch[j % ch.len()].1, ch[j % ch.len()].2][k]
            })
        };
        let (a, b, c): ([f64; L], [f64; L], [f64; L]) = (get(0), get(1), get(2));
        let got = f(a, b, c);
        for j in 0..L {
            let want = ref_fma64(a[j], b[j], c[j]);
            assert!(
                got[j].to_bits() == want.to_bits() || (got[j].is_nan() && want.is_nan()),
                "fma({:e}, {:e}, {:e}) = {:e}, want {want:e}",
                a[j],
                b[j],
                c[j],
                got[j]
            );
        }
    }
}

/// [`check_simd_f64`] for `f32`: [`cases_f32`] and 1M random triples of
/// moderate size.
#[cfg_attr(
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(
            target_arch = "wasm32",
            any(feature = "wasm-simd", target_feature = "simd128")
        )
    )),
    allow(dead_code, reason = "used by the x86 and wasm SIMD bindings")
)]
pub(crate) fn check_simd_f32<const L: usize>(f: impl Fn([f32; L], [f32; L], [f32; L]) -> [f32; L]) {
    let mut v = std::vec::Vec::new();
    cases_f32(&mut |a, b, c| v.push((a, b, c)));
    let mut r = rng(0x32F);
    for _ in 0..1_000_000 {
        let mut x = || f32::from_bits((r() as u32 & 0x807F_FFFF) | ((r() as u32 % 60 + 97) << 23));
        v.push((x(), x(), x()));
    }
    for ch in v.chunks(L) {
        let get = |k: usize| {
            core::array::from_fn(|j| {
                [ch[j % ch.len()].0, ch[j % ch.len()].1, ch[j % ch.len()].2][k]
            })
        };
        let (a, b, c): ([f32; L], [f32; L], [f32; L]) = (get(0), get(1), get(2));
        let got = f(a, b, c);
        for j in 0..L {
            let want = ref_fma32(a[j], b[j], c[j]);
            assert!(
                got[j].to_bits() == want.to_bits() || (got[j].is_nan() && want.is_nan()),
                "fma({:e}, {:e}, {:e}) = {:e}, want {want:e}",
                a[j],
                b[j],
                c[j],
                got[j]
            );
        }
    }
}

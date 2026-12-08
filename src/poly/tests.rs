//! The forms against their definitions, and the helpers every binding test
//! (`<arch>/test/poly.rs`) uses: each SIMD form must give the bits of the
//! scalar instantiation of the same form, lane by lane.

#![allow(
    dead_code,
    unused_macros,
    unused_imports,
    reason = "the binding helpers are unused on architectures without SIMD bindings"
)]

use super::*;

/// Coefficients passed to [`forms!`].
pub(crate) const NC: usize = 12;
/// Number of forms [`forms!`] evaluates.
pub(crate) const FORMS: usize = 8;

/// Every form at a few degrees, as an array of the binding's vectors.
macro_rules! forms {
    ($($b:ident)::+, $mode:ident, $x:expr, $c:expr) => {{
        let x = $x;
        let c = $c;
        [
            $crate::poly::poly!($($b)::+; $mode horner(x; c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])),
            $crate::poly::poly!($($b)::+; $mode horner(x; c[0], c[1])),
            $crate::poly::poly!($($b)::+; $mode estrin(x; c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])),
            $crate::poly::poly!($($b)::+; $mode estrin(x; c[0], c[1], c[2], c[3], c[4], c[5])),
            $crate::poly::poly!($($b)::+; $mode even(x; c[0], c[1], c[2], c[3], c[4], c[5])),
            $crate::poly::poly!($($b)::+; $mode odd(x; c[0], c[1], c[2], c[3], c[4])),
            $crate::poly::poly!($($b)::+; $mode split(x; [c[0], c[1], c[2]]
                + ($($b)::+::mul(x, x)) * [c[3], c[4]] + [c[5]])),
            $crate::poly::poly!($($b)::+; $mode split(x; (x) * [c[0], c[1], c[2]]
                + ($($b)::+::mul(x, x)) * [c[3], c[4], c[5]])),
        ]
    }};
}
pub(crate) use forms;

/// Test-only scalar binding whose `fma` is `std`'s correctly rounded
/// `mul_add`: the reference for every hardware `fused` form.
#[allow(dead_code)]
pub(crate) mod f32s_stdfma {
    pub(crate) use crate::poly::f32s::*;
    pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
}
#[allow(dead_code)]
pub(crate) mod f64s_stdfma {
    pub(crate) use crate::poly::f64s::*;
    pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
}
/// A lane type with its scalar form evaluations.
pub(crate) trait Lane: Copy + core::fmt::Debug + PartialEq {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn bits(self) -> u64;
    fn eps() -> f64;
    fn plain(x: Self, c: &[Self; NC]) -> [Self; FORMS];
    fn fused(x: Self, c: &[Self; NC]) -> [Self; FORMS];
}

impl Lane for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn eps() -> f64 {
        f64::from(f32::EPSILON)
    }
    fn plain(x: Self, c: &[Self; NC]) -> [Self; FORMS] {
        forms!(crate::poly::f32s, plain, x, c)
    }
    fn fused(x: Self, c: &[Self; NC]) -> [Self; FORMS] {
        forms!(crate::poly::tests::f32s_stdfma, fused, x, c)
    }
}

impl Lane for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn eps() -> f64 {
        f64::EPSILON
    }
    fn plain(x: Self, c: &[Self; NC]) -> [Self; FORMS] {
        forms!(crate::poly::f64s, plain, x, c)
    }
    fn fused(x: Self, c: &[Self; NC]) -> [Self; FORMS] {
        forms!(crate::poly::tests::f64s_stdfma, fused, x, c)
    }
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

/// Checks one binding: plain forms bit for bit against the scalar forms,
/// fused forms (if the binding has `fma`) bit for bit against `std`'s
/// `mul_add` and within a rounding-error bound of an `f64` evaluation.
macro_rules! check_binding {
    ($($b:ident)::+ $(, $fused:ident)?) => {{
        use $crate::poly::tests::{Lane, FORMS, NC, rng, uniform};
        use $($b)::+ as b;
        let name = stringify!($($b)::+);
        if !b::available() {
            eprintln!("{name}: not available on this CPU, skipped");
        } else {
            let mut r = rng(0xC0FF_EE00 ^ b::LANES as u64);
            #[allow(unused_mut)]
            let mut fused_differs = 0usize;
            for _ in 0..4000 {
                let c: [b::T; NC] = core::array::from_fn(|_| <b::T as Lane>::from_f64(uniform(&mut r, 1.0)));
                let x: [b::T; b::LANES] = core::array::from_fn(|_| <b::T as Lane>::from_f64(uniform(&mut r, 2.0)));
                // SAFETY: `available()` checked the binding's target features.
                // (On wasm a `target_feature` function is safe to call.)
                #[allow(unused_unsafe)]
                let got = unsafe { b::eval_plain(x, &c) };
                for l in 0..b::LANES {
                    let want = <b::T as Lane>::plain(x[l], &c);
                    for f in 0..FORMS {
                        assert_eq!(got[f][l].bits(), want[f].bits(),
                            "{name} plain form {f}, x = {:?}, c = {c:?}", x[l]);
                    }
                }
                $(
                    let _ = stringify!($fused);
                    // SAFETY: as above.
                    #[allow(unused_unsafe)]
                    let gotf = unsafe { b::eval_fused(x, &c) };
                    let ca: [f64; NC] = core::array::from_fn(|i| c[i].to_f64().abs());
                    let cf: [f64; NC] = core::array::from_fn(|i| c[i].to_f64());
                    for l in 0..b::LANES {
                        let want = <b::T as Lane>::fused(x[l], &c);
                        let refv = <f64 as Lane>::plain(x[l].to_f64(), &cf);
                        let bound = <f64 as Lane>::plain(x[l].to_f64().abs(), &ca);
                        for f in 0..FORMS {
                            assert_eq!(gotf[f][l].bits(), want[f].bits(),
                                "{name} fused form {f}, x = {:?}, c = {c:?}", x[l]);
                            let err = (gotf[f][l].to_f64() - refv[f]).abs();
                            assert!(err <= 40.0 * <b::T as Lane>::eps() * bound[f] + 1e-300,
                                "{name} fused form {f}: error {err:e} > bound {:e}", bound[f]);
                            if gotf[f][l].bits() != got[f][l].bits() {
                                fused_differs += 1;
                            }
                        }
                    }
                )?
            }
            $(
                let _ = stringify!($fused);
                // A real FMA rounds differently from mul + add somewhere.
                assert!(fused_differs > 0, "{name}: fused never differs from plain");
            )?
            eprintln!("{name}: ok ({fused_differs} fused lanes differ from plain)");
        }
    }};
}
pub(crate) use check_binding;

#[test]
fn forms_match_their_definitions() {
    let c: [f64; NC] = core::array::from_fn(|i| 0.5 + i as f64);
    for x in [0.0, 1.0, -0.75, 2.5] {
        let p = |cs: &[f64]| cs.iter().rev().fold(0.0, |acc, &k| acc * x + k);
        let f = <f64 as Lane>::plain(x, &c);
        let z = x * x;
        let pz = |cs: &[f64]| cs.iter().rev().fold(0.0, |acc, &k| acc * z + k);
        let want = [
            p(&c[..9]),
            p(&c[..2]),
            p(&c[..9]),
            p(&c[..6]),
            pz(&c[..6]),
            x + z * x * pz(&c[..5]),
            // `split` runs Horner in its own variable (here `x`).
            p(&c[..3]) + z * p(&c[3..5]) + c[5],
            x * p(&c[..3]) + z * p(&c[3..6]),
        ];
        for i in 0..FORMS {
            // Small exact values: every form is exact here.
            assert!(
                (f[i] - want[i]).abs() <= 1e-12 * want[i].abs().max(1.0),
                "form {i} at {x}: {} vs {}",
                f[i],
                want[i]
            );
        }
    }
}

#[test]
fn horner_and_split_keep_the_documented_order() {
    // fdlibm `S2 + z*(S3 + z*S4) + z*w*(S5 + z*S6)`, written out by hand.
    let s = [0.1f64, -0.2, 0.3, -0.4, 0.5];
    let mut r = rng(9);
    for _ in 0..1000 {
        let z = uniform(&mut r, 0.7);
        let w = z * z;
        let want = (s[0] + z * (s[1] + z * s[2])) + z * w * (s[3] + z * s[4]);
        let got = poly!(f64s; split(z; [s[0], s[1], s[2]] + (z * w) * [s[3], s[4]]));
        assert_eq!(got.to_bits(), want.to_bits());
        let want = ((s[4] * z + s[3]) * z + s[2]) * z + s[1];
        let got = poly!(f64s; horner(z; s[1], s[2], s[3], s[4]));
        assert_eq!(got.to_bits(), want.to_bits());
    }
}

#[test]
fn scalar_fused_reference_is_real_fma() {
    check_scalar_fused_differs();
}

fn check_scalar_fused_differs() {
    let mut r = rng(3);
    let mut differs = 0;
    for _ in 0..1000 {
        let c: [f64; NC] = core::array::from_fn(|_| uniform(&mut r, 1.0));
        let x = uniform(&mut r, 2.0);
        let (p, f) = (<f64 as Lane>::plain(x, &c), <f64 as Lane>::fused(x, &c));
        differs += p
            .iter()
            .zip(&f)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    assert!(differs > 0);
}

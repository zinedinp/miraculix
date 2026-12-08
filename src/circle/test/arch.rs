//! Tests every arch module with SIMD circle kernels runs (`x86`, `aarch64`):
//! each tier against the scalar path, bit for bit, for both families, both
//! types, every unit and `wrap`.

#![cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(
        dead_code,
        unused_macros,
        unused_imports,
        reason = "used by the arch modules with SIMD kernels"
    )
)]

/// Inputs over every magnitude and unit scale, special values sprinkled in
/// so they land in vector bodies and in tails.
pub(crate) fn trig_inputs(n: usize, seed: u64) -> std::vec::Vec<f64> {
    use crate::circle::trig_tests::{log_uniform, rng, uniform};
    let mut r = rng(seed);
    let specials = [
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        5e-324,
        -1e-310,
        f64::MAX,
        -f64::MAX,
        1e22,
        2_097_152.0,
        core::f64::consts::FRAC_PI_2,
        90.0,
        -180.0,
        180.0,
        0.25,
        -0.5,
        0.125,
        -0.375,
        1.5,
        200.0,
        4_503_599_627_370_496.0,
        562_949_953_421_312.0,
    ];
    (0..n)
        .map(|i| match i % 8 {
            0 => specials[(r() % specials.len() as u64) as usize],
            1 => uniform(&mut r, core::f64::consts::FRAC_PI_4),
            2 => uniform(&mut r, 400.0),
            3 => uniform(&mut r, 1e4),
            // Multiples of 1/8: the ties of every power-of-two step
            // (`vreducepd` in `unit_rem!`) and the exact quarter turns.
            4 => (uniform(&mut r, 1e6) * 8.0).round() * 0.125,
            5 => log_uniform(&mut r, 21, 1024),
            6 => log_uniform(&mut r, 44, 60),
            _ => log_uniform(&mut r, -1060, 21),
        })
        .collect()
}

/// The tests, for an arch module whose `reduce` has the `circle_api!`
/// functions in scope and a `tiers()` list (`$tier` values).
macro_rules! circle_arch_tests {
    ($tiers:expr) => {
        #[test]
        fn circle_trig_is_bit_identical_on_every_tier_and_to_the_scalar_path() {
            use crate::circle::Angle;
            use crate::circle::scalar::{trig1, trig1_f32};
            use crate::circle::test_arch::trig_inputs;
            for len in (0..34).chain([1000, 4099]) {
                let a = trig_inputs(len, 11 + len as u64);
                let a32: Vec<f32> = a.iter().map(|&x| x as f32).collect();
                for unit in Angle::ALL {
                    let want: [Vec<(f64, f64)>; 2] = [
                        a.iter().map(|&x| trig1::<false>(x, unit)).collect(),
                        a.iter().map(|&x| trig1::<true>(x, unit)).collect(),
                    ];
                    let want32: [Vec<(f64, f64)>; 2] = [
                        a32.iter().map(|&x| trig1_f32::<false>(f64::from(x), unit)).collect(),
                        a32.iter().map(|&x| trig1_f32::<true>(f64::from(x), unit)).collect(),
                    ];
                    for t in $tiers {
                        for fused in [false, true] {
                            let (mut s, mut c) = (vec![7.0; len], vec![7.0; len]);
                            let (mut s1, mut c1) = (vec![7.0; len], vec![7.0; len]);
                            let (mut s32, mut c32) = (vec![7f32; len], vec![7f32; len]);
                            if fused {
                                sin_cos_f64_fma_with(t, &a, unit, &mut s, &mut c);
                                sin_f64_fma_with(t, &a, unit, &mut s1);
                                cos_f64_fma_with(t, &a, unit, &mut c1);
                                sin_cos_f32_fma_with(t, &a32, unit, &mut s32, &mut c32);
                            } else {
                                sin_cos_f64_with(t, &a, unit, &mut s, &mut c);
                                sin_f64_with(t, &a, unit, &mut s1);
                                cos_f64_with(t, &a, unit, &mut c1);
                                sin_cos_f32_with(t, &a32, unit, &mut s32, &mut c32);
                            }
                            let w = &want[usize::from(fused)];
                            let w32 = &want32[usize::from(fused)];
                            for i in 0..len {
                                let x = a[i];
                                let (ws, wc) = w[i];
                                let ctx = format!("{t:?} {unit:?} fused={fused} x={x:e} len={len}");
                                if x.is_nan() {
                                    assert!(s[i].is_nan() && c[i].is_nan() && s1[i].is_nan() && c1[i].is_nan(), "{ctx}");
                                } else {
                                    assert_eq!(s[i].to_bits(), ws.to_bits(), "sin {ctx}");
                                    assert_eq!(c[i].to_bits(), wc.to_bits(), "cos {ctx}");
                                    assert_eq!(s1[i].to_bits(), ws.to_bits(), "sin alone {ctx}");
                                    assert_eq!(c1[i].to_bits(), wc.to_bits(), "cos alone {ctx}");
                                }
                                let (ws, wc) = w32[i];
                                if a32[i].is_nan() {
                                    assert!(s32[i].is_nan() && c32[i].is_nan(), "{ctx}");
                                } else {
                                    assert_eq!(s32[i].to_bits(), (ws as f32).to_bits(), "f32 sin {ctx}");
                                    assert_eq!(c32[i].to_bits(), (wc as f32).to_bits(), "f32 cos {ctx}");
                                }
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn circle_radians_are_within_one_ulp_of_std_on_every_tier() {
            use crate::circle::Angle;
            use crate::circle::trig_tests::ulp_dist;
            let a = crate::circle::test_arch::trig_inputs(20_000, 5);
            for t in $tiers {
                for fused in [false, true] {
                    let (mut s, mut c) = (vec![0.0; a.len()], vec![0.0; a.len()]);
                    if fused {
                        sin_cos_f64_fma_with(t, &a, Angle::Radians, &mut s, &mut c);
                    } else {
                        sin_cos_f64_with(t, &a, Angle::Radians, &mut s, &mut c);
                    }
                    for i in 0..a.len() {
                        let x = a[i];
                        if x.is_finite() {
                            assert!(ulp_dist(s[i], x.sin()) <= 1, "{t:?} sin({x:e}) = {:e}", s[i]);
                            assert!(ulp_dist(c[i], x.cos()) <= 1, "{t:?} cos({x:e}) = {:e}", c[i]);
                        } else {
                            assert!(s[i].is_nan() && c[i].is_nan(), "{t:?} {x}");
                        }
                    }
                }
                let z = [0.0, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0, -0.0, -0.0];
                let mut out = [1.0; 9];
                sin_f64_with(t, &z, Angle::Radians, &mut out);
                for (o, x) in out.iter().zip(&z) {
                    assert_eq!(o.to_bits(), x.to_bits(), "{t:?} sin(-0)");
                }
            }
        }

        #[test]
        fn circle_wrap_is_bit_identical_on_every_tier() {
            use crate::circle::Angle;
            use crate::circle::scalar::wrap1;
            for len in (0..34).chain([1000, 4099]) {
                let a = crate::circle::test_arch::trig_inputs(len, 99 + len as u64);
                let a32: Vec<f32> = a.iter().map(|&x| x as f32).collect();
                for unit in Angle::ALL {
                    for t in $tiers {
                        let mut o = vec![7.0; len];
                        wrap_f64_with(t, &a, unit, &mut o);
                        let mut o32 = vec![7f32; len];
                        wrap_f32_with(t, &a32, unit, &mut o32);
                        for i in 0..len {
                            let w = wrap1(a[i], unit);
                            assert!(o[i].to_bits() == w.to_bits() || (w.is_nan() && o[i].is_nan()), "{t:?} {unit:?} wrap({:e}) = {:e}, want {w:e}", a[i], o[i]);
                            let w = wrap1(f64::from(a32[i]), unit) as f32;
                            assert!(o32[i].to_bits() == w.to_bits() || (w.is_nan() && o32[i].is_nan()), "{t:?} {unit:?} f32");
                        }
                    }
                }
            }
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "sin_cos_f64: lengths")]
        fn circle_sin_cos_f64_panics_on_length_mismatch() {
            sin_cos_f64(&[1.0; 4], crate::circle::Angle::Radians, &mut [0.0; 4], &mut [0.0; 3]);
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "sin_cos_f32_fma: lengths")]
        fn circle_sin_cos_f32_fma_panics_on_length_mismatch() {
            sin_cos_f32_fma(&[1.0; 4], crate::circle::Angle::Degrees, &mut [0.0; 3], &mut [0.0; 4]);
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "left == right")]
        fn circle_sin_f64_panics_on_length_mismatch() {
            sin_f64(&[1.0; 4], crate::circle::Angle::Turns, &mut [0.0; 5]);
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "left == right")]
        fn circle_wrap_f32_panics_on_length_mismatch() {
            wrap_f32(&[1.0; 4], crate::circle::Angle::Gon, &mut [0.0; 3]);
        }

        /// Rough throughput:
        /// `cargo test --release -- --ignored --nocapture circle_throughput`.
        #[test]
        #[ignore = "timing, run by hand in release mode"]
        fn circle_throughput() {
            use crate::circle::Angle;
            use crate::circle::trig_tests::{rng, uniform};
            use std::hint::black_box;
            use std::time::Instant;
            let n = 1 << 14;
            let reps = 400;
            let mut r = rng(1);
            let a: Vec<f64> = (0..n).map(|_| uniform(&mut r, 4000.0)).collect();
            let a32: Vec<f32> = a.iter().map(|&x| x as f32).collect();
            let (mut s, mut c) = (vec![0.0; n], vec![0.0; n]);
            let (mut s32, mut c32) = (vec![0f32; n], vec![0f32; n]);
            let time = |f: &mut dyn FnMut()| {
                let t0 = Instant::now();
                for _ in 0..reps {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e9 / (n * reps) as f64
            };
            let base = time(&mut || {
                for i in 0..n {
                    let (y, z) = black_box(a[i]).sin_cos();
                    s[i] = y;
                    c[i] = z;
                }
                black_box((&s, &c));
            });
            eprintln!("|x| < 4000: std f64::sin_cos loop {base:.2} ns/elem");
            for t in $tiers {
                for unit in [Angle::Radians, Angle::Degrees, Angle::Turns, Angle::HalfTurns] {
                    let f64p = time(&mut || sin_cos_f64_with(t, black_box(&a), unit, &mut s, &mut c));
                    let f64f = time(&mut || sin_cos_f64_fma_with(t, black_box(&a), unit, &mut s, &mut c));
                    let f32p = time(&mut || sin_cos_f32_with(t, black_box(&a32), unit, &mut s32, &mut c32));
                    let f32f = time(&mut || sin_cos_f32_fma_with(t, black_box(&a32), unit, &mut s32, &mut c32));
                    let w = time(&mut || wrap_f64_with(t, black_box(&a), unit, &mut s));
                    eprintln!(
                        "  {t:?} {unit:?} sin_cos ns/elem: f64 {f64p:.2}, f64_fma {f64f:.2}, f32 {f32p:.2}, f32_fma {f32f:.2}; wrap_f64 {w:.2}"
                    );
                }
            }
        }
    };
}
pub(crate) use circle_arch_tests;

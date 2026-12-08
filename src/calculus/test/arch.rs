//! Tests every arch module with SIMD calculus kernels runs: each tier
//! against the portable path, bit for bit.

#![cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(
        dead_code,
        unused_macros,
        unused_imports,
        reason = "used by the arch modules with SIMD kernels"
    )
)]

/// For an arch `reduce` test module with the `calculus_api!` functions and
/// `tiers()` in scope.
macro_rules! calculus_arch_tests {
    ($tiers:expr) => {
        #[test]
        fn calculus_poly_is_bit_identical_on_every_tier() {
            use crate::calculus as port;
            use crate::circle::trig_tests::{rng, uniform};
            let mut r = rng(31);
            for deg in [0usize, 1, 4, 9] {
                let c: Vec<f64> = (0..=deg).map(|_| uniform(&mut r, 3.0)).collect();
                let c32: Vec<f32> = c.iter().map(|&v| v as f32).collect();
                for len in (0..40).chain([1000, 1027]) {
                    let x: Vec<f64> = (0..len).map(|_| uniform(&mut r, 2.0)).collect();
                    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                    let (mut wp, mut wd) = (vec![0.0; len], vec![0.0; len]);
                    let (mut wpf, mut wdf) = (vec![0.0; len], vec![0.0; len]);
                    port::poly_eval_deriv_f64(&c, &x, &mut wp, &mut wd);
                    port::poly_eval_deriv_f64_fma(&c, &x, &mut wpf, &mut wdf);
                    let (mut vp, mut vd) = (vec![0f32; len], vec![0f32; len]);
                    let (mut vpf, mut vdf) = (vec![0f32; len], vec![0f32; len]);
                    port::poly_eval_deriv_f32(&c32, &x32, &mut vp, &mut vd);
                    port::poly_eval_deriv_f32_fma(&c32, &x32, &mut vpf, &mut vdf);
                    for t in $tiers {
                        let (mut p, mut d) = (vec![7.0; len], vec![7.0; len]);
                        poly_eval_deriv_f64_with(t, &c, &x, &mut p, &mut d);
                        assert_eq!((&p, &d), (&wp, &wd), "{t:?} f64 deg {deg} len {len}");
                        poly_eval_f64_with(t, &c, &x, &mut p);
                        assert_eq!(&p, &wp);
                        poly_eval_deriv_f64_fma_with(t, &c, &x, &mut p, &mut d);
                        assert_eq!((&p, &d), (&wpf, &wdf), "{t:?} f64 fma deg {deg} len {len}");
                        poly_eval_f64_fma_with(t, &c, &x, &mut p);
                        assert_eq!(&p, &wpf);
                        let (mut p, mut d) = (vec![7f32; len], vec![7f32; len]);
                        poly_eval_deriv_f32_with(t, &c32, &x32, &mut p, &mut d);
                        assert_eq!((&p, &d), (&vp, &vd), "{t:?} f32 deg {deg} len {len}");
                        poly_eval_f32_with(t, &c32, &x32, &mut p);
                        assert_eq!(&p, &vp);
                        poly_eval_deriv_f32_fma_with(t, &c32, &x32, &mut p, &mut d);
                        assert_eq!((&p, &d), (&vpf, &vdf), "{t:?} f32 fma deg {deg} len {len}");
                        poly_eval_f32_fma_with(t, &c32, &x32, &mut p);
                        assert_eq!(&p, &vpf);
                    }
                }
            }
        }

        #[test]
        fn calculus_integrals_are_bit_identical_on_every_tier() {
            use crate::calculus::{self as port, Summation};
            use crate::circle::trig_tests::{rng, uniform};
            let mut r = rng(32);
            for len in (0..70).chain([1000, 4099]) {
                let y: Vec<f64> = (0..len).map(|_| uniform(&mut r, 1e3)).collect();
                let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
                for sum in [Summation::Plain, Summation::Compensated] {
                    let h = 0.37;
                    let (wt, ws) = (port::trapezoid_f64(&y, h, sum), port::simpson_f64(&y, h, sum));
                    let (vt, vs) = (port::trapezoid_f32(&y32, h as f32, sum), port::simpson_f32(&y32, h as f32, sum));
                    let mut wc = vec![0.0; len];
                    port::cumulative_trapezoid_f64(&y, h, sum, &mut wc);
                    let mut vc = vec![0f32; len];
                    port::cumulative_trapezoid_f32(&y32, h as f32, sum, &mut vc);
                    for t in $tiers {
                        let mut c = vec![7.0; len];
                        cumulative_trapezoid_f64_with(t, &y, h, sum, &mut c);
                        assert_eq!(c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            wc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "cumulative {t:?} {len} {sum:?}");
                        let mut c = vec![7f32; len];
                        cumulative_trapezoid_f32_with(t, &y32, h as f32, sum, &mut c);
                        assert_eq!(c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            vc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "cumulative f32 {t:?} {len} {sum:?}");
                        assert_eq!(trapezoid_f64_with(t, &y, h, sum).to_bits(), wt.to_bits(), "{t:?} {len} {sum:?}");
                        assert_eq!(simpson_f64_with(t, &y, h, sum).to_bits(), ws.to_bits(), "{t:?} {len} {sum:?}");
                        assert_eq!(trapezoid_f32_with(t, &y32, h as f32, sum).to_bits(), vt.to_bits());
                        assert_eq!(simpson_f32_with(t, &y32, h as f32, sum).to_bits(), vs.to_bits());
                    }
                }
            }
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "poly_eval_f64: lengths")]
        fn calculus_poly_eval_panics_on_length_mismatch() {
            poly_eval_f64(&[1.0], &[1.0; 4], &mut [0.0; 3]);
        }

        #[test]
        #[cfg_attr(not(panic = "unwind"), ignore = "needs unwinding")]
        #[should_panic(expected = "poly_eval_deriv_f32_fma: lengths")]
        fn calculus_poly_eval_deriv_panics_on_length_mismatch() {
            poly_eval_deriv_f32_fma(&[1.0], &[1.0; 4], &mut [0.0; 4], &mut [0.0; 5]);
        }

        /// `cargo test --release -- --ignored --nocapture calculus_throughput`
        #[test]
        #[ignore = "timing, run by hand in release mode"]
        fn calculus_throughput() {
            use crate::calculus::Summation;
            use crate::circle::trig_tests::{rng, uniform};
            use std::hint::black_box;
            use std::time::Instant;
            let n = 1 << 14;
            let reps = 2000;
            let mut r = rng(1);
            let x: Vec<f64> = (0..n).map(|_| uniform(&mut r, 1.0)).collect();
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let c = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03, 0.015, 0.007, 0.003];
            let c32 = c.map(|v| v as f32);
            let (mut o, mut o32) = (vec![0.0; n], vec![0f32; n]);
            let time = |f: &mut dyn FnMut()| {
                let t0 = Instant::now();
                for _ in 0..reps {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e9 / (n * reps) as f64
            };
            // The former sequential cumulative loop, for comparison.
            let seq = time(&mut || {
                let x = black_box(&x);
                let (mut acc, half) = (0.0, 0.05);
                o[0] = 0.0;
                for i in 1..x.len() {
                    acc += half * (x[i - 1] + x[i]);
                    o[i] = acc;
                }
            });
            eprintln!("sequential cumulative loop (the old order) f64 {seq:.3} ns/elem");
            for t in $tiers {
                let a = time(&mut || poly_eval_f64_with(t, &c, black_box(&x), &mut o));
                let b = time(&mut || poly_eval_f64_fma_with(t, &c, black_box(&x), &mut o));
                let e = time(&mut || poly_eval_f32_with(t, &c32, black_box(&x32), &mut o32));
                let f = time(&mut || poly_eval_f32_fma_with(t, &c32, black_box(&x32), &mut o32));
                let g = time(&mut || { black_box(trapezoid_f64_with(t, black_box(&x), 0.1, Summation::Plain)); });
                let h = time(&mut || { black_box(trapezoid_f64_with(t, black_box(&x), 0.1, Summation::Compensated)); });
                let k = time(&mut || { black_box(trapezoid_f32_with(t, black_box(&x32), 0.1, Summation::Plain)); });
                let m = time(&mut || cumulative_trapezoid_f64_with(t, black_box(&x), 0.1, Summation::Plain, &mut o));
                let q = time(&mut || cumulative_trapezoid_f64_with(t, black_box(&x), 0.1, Summation::Compensated, &mut o));
                let w = time(&mut || cumulative_trapezoid_f32_with(t, black_box(&x32), 0.1, Summation::Plain, &mut o32));
                eprintln!(
                    "{t:?}: degree-8 poly ns/elem f64 {a:.3}, f64_fma {b:.3}, f32 {e:.3}, f32_fma {f:.3}; \
                     trapezoid ns/elem f64 {g:.3}, f64 compensated {h:.3}, f32 {k:.3}; \
                     cumulative f64 {m:.3}, compensated {q:.3}, f32 {w:.3}"
                );
            }
        }
    };
}
pub(crate) use calculus_arch_tests;

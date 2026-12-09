//! `Rvv` kernels against portable references. Run under `qemu-riscv64 -cpu rv64,v=true`;
//! without `V` every test returns early.
use crate::formats::bfp::*;
use crate::riscv::ops::rvv::Rvv;

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            if i % 97 == 96 {
                f32::NAN
            } else {
                ((s % 4001) as f32 - 2000.0) * 0.0625
            }
        })
        .collect()
}

fn lengths() -> [usize; 8] {
    [1, 3, 15, 16, 17, 64, 257, 4099]
}

#[test]
fn reductions_match_the_portable_rules() {
    let Some(t) = Rvv::detect() else { return };
    for n in lengths() {
        let a = data(n, n as u32);
        let max = a
            .iter()
            .fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
        let min = a
            .iter()
            .fold(f32::INFINITY, |m, &x| if x < m { x } else { m });
        assert_eq!(t.reduce_max_f32(&a).to_bits(), max.to_bits(), "max {n}");
        assert_eq!(t.reduce_min_f32(&a).to_bits(), min.to_bits(), "min {n}");
        let first = a.iter().position(|&x| x == max).map(|i| (i, max));
        assert_eq!(t.argmax_f32(&a), first, "argmax {n}");
        let clean: Vec<f32> = a
            .iter()
            .map(|&x| if x.is_nan() { 0.0 } else { x })
            .collect();
        let sum: f64 = clean.iter().map(|&x| x as f64).sum();
        assert!(
            (t.reduce_sum_f32(&clean) as f64 - sum).abs() <= 1e-3 * (1.0 + sum.abs()),
            "sum {n}"
        );
        assert!(
            t.reduce_sum_f32(&a).is_nan() == a.iter().any(|x| x.is_nan()),
            "sum NaN {n}"
        );
        for thr in [-1000.0, 0.0, 17.5, f32::INFINITY] {
            let want: Vec<u32> = (0..n as u32).filter(|&i| a[i as usize] > thr).collect();
            let mut out = vec![0u32; n];
            let k = t.compress_gt_f32(&a, thr, &mut out);
            assert_eq!(&out[..k], &want[..], "compress {n} > {thr}");
        }
    }
    assert_eq!(t.reduce_max_f32(&[f32::NAN; 5]), f32::NEG_INFINITY);
    assert_eq!(t.argmax_f32(&[f32::NAN; 5]), None);
}

#[test]
fn dot_i8_wraps_as_the_portable_sum() {
    let Some(t) = Rvv::detect() else { return };
    for n in lengths() {
        let a: Vec<i8> = (0..n).map(|i| (i * 37 + 11) as i8).collect();
        let b: Vec<i8> = (0..n).map(|i| (i * 91 + 5) as i8).collect();
        let want = a
            .iter()
            .zip(&b)
            .fold(0i32, |s, (&x, &y)| s.wrapping_add(x as i32 * y as i32));
        assert_eq!(t.dot_i8_i32(&a, &b), want, "{n}");
    }
}

#[test]
fn exp_keeps_its_contract() {
    let Some(t) = Rvv::detect() else { return };
    let a: Vec<f32> = (-900..=900)
        .map(|i| i as f32 * 0.1)
        .chain([-1e30, 1e30, f32::NAN, -0.0])
        .collect();
    let mut out = vec![0f32; a.len()];
    t.exp_f32(&a, &mut out);
    for (&x, &y) in a.iter().zip(&out) {
        let want = crate::reduce_common::exp_scalar(x);
        if x.is_nan() {
            assert!(y.is_nan());
        } else if x < -87.33655 {
            assert_eq!(y, 0.0, "{x}");
        } else if x > 88.72283 {
            assert_eq!(y, f32::INFINITY, "{x}");
        } else {
            assert!(
                ((y - want) / want).abs() <= 3e-7,
                "exp({x}) = {y}, scalar {want}"
            );
        }
    }
}

#[test]
fn bfp_rows_match_the_portable_codec() {
    let Some(t) = Rvv::detect() else { return };
    let a: Vec<f32> = data(16 * 300, 7)
        .into_iter()
        .map(|x| if x.is_nan() { 1.0 } else { x })
        .collect();
    let bf: Vec<u16> = a.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    for elem in [BfpElem::M7, BfpElem::M3, BfpElem::M1] {
        let rows = a.len() / 16;
        let (mut e1, mut d1) = (vec![0u8; rows], vec![0u8; rows * elem.row_bytes()]);
        let (mut e2, mut d2) = (e1.clone(), d1.clone());
        t.bfp_encode_rows(elem, &a, &mut e1, &mut d1);
        bfp_encode_rows_scalar(elem, &a, &mut e2, &mut d2);
        assert_eq!((&e1, &d1), (&e2, &d2), "{elem:?} f32");
        t.bfp_encode_rows_bf16(elem, &bf, &mut e1, &mut d1);
        bfp_encode_rows_bf16_scalar(elem, &bf, &mut e2, &mut d2);
        assert_eq!((&e1, &d1), (&e2, &d2), "{elem:?} bf16");
    }
}

/// With `MIRACULIX_EXPECT_RVV=1` (set when running under `qemu-riscv64 -cpu rv64,v=true`) the
/// tests above must not return early.
#[test]
fn v_is_detected_where_expected() {
    if std::env::var_os("MIRACULIX_EXPECT_RVV").is_some() {
        assert!(
            Rvv::detect().is_some(),
            "MIRACULIX_EXPECT_RVV is set but V is not detected"
        );
    }
}

/// Quarters in `-8..=8`, no NaN: every product and sum here is exact in `f32`.
fn grid(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s % 65) as f32 - 32.0) * 0.25
        })
        .collect()
}

#[test]
fn sliding_dot_is_the_definition() {
    let Some(t) = Rvv::detect() else { return };
    for taps_len in [0, 1, 3, 64, 65] {
        for n in lengths() {
            let taps = grid(taps_len, 3 + taps_len as u32);
            let signal = grid(n + taps_len.saturating_sub(1), n as u32);
            let mut out = vec![f32::NAN; n];
            t.sliding_dot_f32(&signal, &taps, &mut out);
            for (i, &got) in out.iter().enumerate() {
                let want: f64 = taps
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| signal[i + k] as f64 * c as f64)
                    .sum();
                assert_eq!(got, want as f32, "taps {taps_len} n {n} i {i}");
            }
        }
    }
}

#[test]
fn lerp_is_the_definition() {
    let Some(t) = Rvv::detect() else { return };
    let a: Vec<u8> = (0..=255u8).flat_map(|x| [x; 256]).collect();
    let b: Vec<u8> = (0..=255u8).cycle().take(65536).collect();
    for (num, den) in [
        (0, 7),
        (3, 7),
        (7, 7),
        (333, 1000),
        (1, 32767),
        (32766, 32767),
    ] {
        for n in lengths().into_iter().chain([65536]) {
            let mut out = vec![0xAA; n];
            t.lerp_u8(&a[..n], &b[..n], num, den, &mut out);
            for (i, &got) in out.iter().enumerate() {
                let sum = u32::from(a[i]) * u32::from(den - num) + u32::from(b[i]) * u32::from(num);
                let want = (2 * sum + u32::from(den)) / (2 * u32::from(den));
                assert_eq!(u32::from(got), want, "{num}/{den} n {n} i {i}");
            }
        }
    }
}

#[test]
fn dot_and_affine_match_the_portable_code() {
    let Some(t) = Rvv::detect() else { return };
    for n in lengths() {
        let (a, b) = (grid(n, n as u32), grid(n, 7 + n as u32));
        let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        assert_eq!(t.dot_f32(&a, &b), want as f32, "dot {n}");
        let q: Vec<u16> = (0..n).map(|i| (i as u16).wrapping_mul(40503)).collect();
        let mut out = vec![0.0; n];
        t.affine_u16_f32(&q, 0.37, -5.5, &mut out);
        for (i, (&x, &got)) in q.iter().zip(&out).enumerate() {
            assert_eq!(
                got.to_bits(),
                (0.37f32 * x as f32 + -5.5).to_bits(),
                "affine {n} {i}"
            );
        }
    }
    assert_eq!(t.dot_f32(&[], &[]), 0.0);
}

/// Full-range `i32` with the edges forced in.
fn ints(n: usize, seed: u32) -> Vec<i32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            match i % 11 {
                3 => i32::MIN,
                5 => i32::MAX,
                7 => 0,
                9 => -1,
                _ => s as i32,
            }
        })
        .collect()
}

#[test]
fn weighted_sums_wrap_as_the_scalar_definition() {
    use crate::riscv::ops::rvv::SplitAffineRow;
    let _ = SplitAffineRow::default();
    let Some(t) = Rvv::detect() else { return };
    for n in lengths() {
        let (a, b, c) = (ints(n, 1 + n as u32), ints(n, 2 + n as u32), ints(n, 3));
        for w in [
            [0, 0, 0],
            [1, 2, 1],
            [-3, 7, i32::MIN],
            [i32::MAX, -1, 65536],
        ] {
            let mut out = vec![0; n];
            t.weighted_sum2_i32([&a, &b], [w[0], w[1]], &mut out);
            for i in 0..n {
                let want = w[0]
                    .wrapping_mul(a[i])
                    .wrapping_add(w[1].wrapping_mul(b[i]));
                assert_eq!(out[i], want, "sum2 {n} {i} {w:?}");
            }
            t.weighted_sum3_i32([&a, &b, &c], w, &mut out);
            for i in 0..n {
                let want = w[0]
                    .wrapping_mul(a[i])
                    .wrapping_add(w[1].wrapping_mul(b[i]))
                    .wrapping_add(w[2].wrapping_mul(c[i]));
                assert_eq!(out[i], want, "sum3 {n} {i} {w:?}");
            }
        }
    }
}

#[test]
fn split_affine_is_its_scalar_definition() {
    use crate::riscv::ops::rvv::SplitAffineRow;
    let Some(t) = Rvv::detect() else { return };
    let rows = [
        // A BT.709-like row: 2^13 low parts, offsets with the rounding half.
        SplitAffineRow {
            high: [3483, 11718, 1183],
            low: [1234, 8000, 17],
            c: 1 << 11,
            c_low: 0,
            low_shift: 13,
            shift: 12,
            min: 0,
            max: 4095,
        },
        SplitAffineRow {
            high: [-1877, -6324, 8192],
            low: [4000, 300, 0],
            c: (128 << 12) + (1 << 11),
            c_low: 4095,
            low_shift: 13,
            shift: 12,
            min: i32::MIN,
            max: i32::MAX,
        },
        // Wrapping, shifts past 31 (mod 32) and `min > max`.
        SplitAffineRow {
            high: [i32::MAX, i32::MIN, -1],
            low: [7, -7, 65536],
            c: -5,
            c_low: i32::MIN,
            low_shift: 45,
            shift: 33,
            min: 100,
            max: -100,
        },
    ];
    for n in lengths() {
        let small: Vec<Vec<i32>> = (0..3)
            .map(|k| {
                (0..n)
                    .map(|i| ((i * 7919 + k * 31) % 65537) as i32)
                    .collect()
            })
            .collect();
        let wide: Vec<Vec<i32>> = (0..3).map(|k| ints(n, 11 + k as u32)).collect();
        for x in [&small, &wide] {
            for row in &rows {
                let mut out = vec![0; n];
                t.split_affine3_i32(row, [&x[0], &x[1], &x[2]], &mut out);
                for i in 0..n {
                    assert_eq!(
                        out[i],
                        row.eval([x[0][i], x[1][i], x[2][i]]),
                        "{n} {i} {row:?}"
                    );
                }
            }
        }
    }
}

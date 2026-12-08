//! Every `auto_ymm` kernel against its scalar definition, at every length
//! up to a few vectors (whole vectors, masked tails, both), with the
//! extreme values mixed in. Run directly with a detected token: the unit
//! tests do not change the vector width, so `auto_up` would not pick them.

use super::*;

fn data(n: usize, seed: u64) -> std::vec::Vec<u64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let special = [0, 1, u64::MAX, 1 << 63, (1 << 63) - 1, 63, 64, 65, 200];
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if i % 5 == 0 {
                special[(x % special.len() as u64) as usize]
            } else if i % 3 == 0 {
                x % 130
            } else {
                x
            }
        })
        .collect()
}

const LENS: core::ops::RangeInclusive<usize> = 0..=70;

fn mask(b: bool) -> u64 {
    if b { u64::MAX } else { 0 }
}

#[test]
fn binops_64_match_the_scalar_definitions() {
    let Some(t) = Avx512FVl::detect() else {
        eprintln!("skipped: no AVX-512VL");
        return;
    };
    /// Name, kernel, scalar definition.
    type Row<T> = (
        &'static str,
        fn(Avx512FVl, &[T], &[T], &mut [T]),
        fn(T, T) -> T,
    );
    let su: [Row<u64>; 4] = [
        ("cmpgt_u64", cmpgt_u64, |x, y| mask(x > y)),
        ("cmplt_u64", cmplt_u64, |x, y| mask(x < y)),
        ("cmple_u64", cmple_u64, |x, y| mask(x <= y)),
        ("cmpge_u64", cmpge_u64, |x, y| mask(x >= y)),
    ];
    let mm: [Row<u64>; 2] = [
        ("min_u64", min_u64, u64::min),
        ("max_u64", max_u64, u64::max),
    ];
    let si: [Row<i64>; 5] = [
        ("min_i64", min_i64, i64::min),
        ("max_i64", max_i64, i64::max),
        ("cmple_i64", cmple_i64, |x, y| mask(x <= y).cast_signed()),
        ("cmpge_i64", cmpge_i64, |x, y| mask(x >= y).cast_signed()),
        ("srav_i64", srav_i64, |x, c| {
            if c.cast_unsigned() >= 64 {
                x >> 63
            } else {
                x >> c
            }
        }),
    ];
    for n in LENS {
        let (a, b) = (data(n, n as u64 + 1), data(n, n as u64 + 99));
        for (name, f, r) in su.iter().chain(&mm) {
            let mut out = vec![7; n];
            f(t, &a, &b, &mut out);
            for i in 0..n {
                assert_eq!(out[i], r(a[i], b[i]), "{name} n={n} i={i}");
            }
        }
        let ai: Vec<i64> = a.iter().map(|&v| v.cast_signed()).collect();
        let bi: Vec<i64> = b.iter().map(|&v| v.cast_signed()).collect();
        for (name, f, r) in &si {
            let mut out = vec![7; n];
            f(t, &ai, &bi, &mut out);
            for i in 0..n {
                assert_eq!(out[i], r(ai[i], bi[i]), "{name} n={n} i={i}");
            }
        }
        let mut out = vec![7; n];
        abs_i64(t, &ai, &mut out);
        for i in 0..n {
            assert_eq!(out[i], ai[i].wrapping_abs(), "abs_i64 n={n} i={i}");
        }
    }
}

#[test]
fn mullo_matches_wrapping_mul() {
    let Some(t) = Avx512DqVl::detect() else {
        eprintln!("skipped: no AVX-512DQ + VL");
        return;
    };
    for n in LENS {
        let (a, b) = (data(n, n as u64 + 3), data(n, n as u64 + 4));
        let mut out = vec![7; n];
        mullo_u64(t, &a, &b, &mut out);
        let ai: Vec<i64> = a.iter().map(|&v| v.cast_signed()).collect();
        let bi: Vec<i64> = b.iter().map(|&v| v.cast_signed()).collect();
        let mut oi = vec![7; n];
        mullo_i64(t, &ai, &bi, &mut oi);
        for i in 0..n {
            assert_eq!(out[i], a[i].wrapping_mul(b[i]), "u64 n={n} i={i}");
            assert_eq!(oi[i], ai[i].wrapping_mul(bi[i]), "i64 n={n} i={i}");
        }
    }
}

#[test]
fn popcounts_match_count_ones() {
    if let Some(t) = Avx512VpopcntdqVl::detect() {
        for n in LENS {
            let a = data(n, n as u64 + 5);
            let mut out = vec![7; n];
            popcnt_u64(t, &a, &mut out);
            let a32: Vec<u32> = a.iter().map(|&v| (v >> 7) as u32).collect();
            let mut o32 = vec![7; n];
            popcnt_u32(t, &a32, &mut o32);
            for i in 0..n {
                assert_eq!(out[i], u64::from(a[i].count_ones()), "u64 n={n} i={i}");
                assert_eq!(o32[i], a32[i].count_ones(), "u32 n={n} i={i}");
            }
        }
    } else {
        eprintln!("skipped: no AVX-512 VPOPCNTDQ + VL");
    }
    let Some(t) = BitalgBw::from_features(crate::x86::detect_features()) else {
        eprintln!("skipped: no AVX-512 BITALG + BW + VL");
        return;
    };
    for n in 0..=100 {
        let a = data(n, n as u64 + 6);
        let a8: Vec<u8> = a.iter().map(|&v| (v >> 13) as u8).collect();
        let a16: Vec<u16> = a.iter().map(|&v| (v >> 21) as u16).collect();
        let (mut o8, mut o16) = (vec![7; n], vec![7; n]);
        popcnt_u8(t, &a8, &mut o8);
        popcnt_u16(t, &a16, &mut o16);
        for i in 0..n {
            assert_eq!(u32::from(o8[i]), a8[i].count_ones(), "u8 n={n} i={i}");
            assert_eq!(u32::from(o16[i]), a16[i].count_ones(), "u16 n={n} i={i}");
        }
    }
}

/// The kernels never write past `out`'s end, nor read past the inputs'
/// (a masked tail at the end of a slice that ends a page would fault if
/// it did): checked by sub-slices whose neighbours must stay untouched.
#[test]
fn masked_tails_stay_inside_the_slices() {
    let Some(t) = Avx512FVl::detect() else {
        return;
    };
    for n in 0..12 {
        let a = data(n + 8, 1);
        let b = data(n + 8, 2);
        let mut out = vec![0xAAu64; n + 8];
        min_u64(t, &a[4..4 + n], &b[4..4 + n], &mut out[4..4 + n]);
        assert!(
            out[..4].iter().chain(&out[4 + n..]).all(|&v| v == 0xAA),
            "n={n}"
        );
    }
}

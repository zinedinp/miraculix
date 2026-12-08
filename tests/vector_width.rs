//! `x86::set_vector_width` steers every automatic dispatcher, and only
//! those. Its own process: the width is global, and the unit tests compare
//! tiers in parallel. The tests here take `WIDTH` so they run one at a time.

#![cfg(target_arch = "x86_64")]

use miraculix::circle::Angle;
use miraculix::mmio::{WcTier, wc_tier};
use miraculix::x86::reduce::{available_tiers, best_tier, reduce_sum_f32, reduce_sum_f32_with};
use miraculix::x86::reduce::{sin_cos_f64, sin_cos_f64_with, wrap_f64, wrap_f64_with};
use miraculix::x86::{
    Feature, VectorWidth, allows_512, auto_up, avx512_at_256, detect_features, dispatch_features,
    set_vector_width, vector_width,
};

static WIDTH: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_width_caps_automatic_choices_only() {
    let _one_at_a_time = WIDTH.lock().unwrap_or_else(|e| e.into_inner());
    let [_, _, _, _, avx2_fma, avx512_ymm, avx512] = available_tiers();
    let (Some(avx2_fma), Some(avx512_ymm), Some(avx512)) = (avx2_fma, avx512_ymm, avx512) else {
        eprintln!("skipped: needs AVX2 + FMA and AVX-512 F, VL, DQ");
        return;
    };
    // Sums of this length differ between the tiers' lane splits, so the
    // result shows which tier ran.
    let a: Vec<f32> = (0..1031).map(|i| 1.0 / (1.0 + i as f32)).collect();

    assert_ne!(
        reduce_sum_f32_with(avx2_fma, &a).to_bits(),
        reduce_sum_f32_with(avx512, &a).to_bits(),
        "the input tells the tiers apart"
    );

    assert_eq!(vector_width(), VectorWidth::Auto);
    // The CPUs that run these tests (Zen 5) are not on the 256-bit list.
    assert!(allows_512());
    assert_eq!(avx512_at_256(), None, "512 bit allowed: the zmm paths run");
    assert_eq!(best_tier(), avx512);

    set_vector_width(VectorWidth::Max256);
    assert!(!allows_512());
    // Max256: no zmm registers, AVX-512 instructions at 256 bit.
    assert_eq!(avx512_at_256(), Some(detect_features()));
    assert_eq!(best_tier(), avx512_ymm);
    let f = dispatch_features();
    assert!(!f.contains(Feature::Avx512f) && f.contains(Feature::Avx2));
    assert!(
        detect_features().contains(Feature::Avx512f),
        "detection unchanged"
    );
    // The ymm tier sums like AVX2 + FMA (same lane split).
    assert_eq!(
        reduce_sum_f32(&a).to_bits(),
        reduce_sum_f32_with(avx2_fma, &a).to_bits()
    );
    assert_eq!(
        reduce_sum_f32(&a).to_bits(),
        reduce_sum_f32_with(avx512_ymm, &a).to_bits()
    );
    assert_ne!(wc_tier(), WcTier::Avx512);
    assert!(WcTier::Avx512.available(), "explicit tiers stay");
    // The explicit form still runs AVX-512.
    let _ = reduce_sum_f32_with(avx512, &a);
    // Automatic slice ops keep working on the lower tier.
    let mut out = [0.0f32; 37];
    miraculix::x86::auto_up::add_f32(&[1.5; 37], &[2.25; 37], &mut out);
    assert!(out.iter().all(|&x| x == 3.75));

    set_vector_width(VectorWidth::Max512);
    assert!(allows_512());
    assert_eq!(avx512_at_256(), None);
    assert_eq!(best_tier(), avx512);
    assert_eq!(
        reduce_sum_f32(&a).to_bits(),
        reduce_sum_f32_with(avx512, &a).to_bits()
    );
    assert_eq!(wc_tier(), WcTier::Avx512);
    set_vector_width(VectorWidth::Auto);
}

/// Every automatic op that has an AVX-512-at-256-bit path gives the same
/// results under `Max256` (that path) as under `Max512` (the zmm one) and
/// as the explicit tiers, at lengths with and without tails.
#[test]
fn the_256_bit_avx512_paths_agree_with_the_others() {
    let _one_at_a_time = WIDTH.lock().unwrap_or_else(|e| e.into_inner());
    if !detect_features().contains_all(&[Feature::Avx512f, Feature::Avx512vl, Feature::Avx512dq]) {
        eprintln!("skipped: needs AVX-512 F, VL, DQ");
        return;
    }
    let [_, _, _, _, avx2_fma, avx512_ymm, avx512] = available_tiers();
    let (avx2_fma, avx512_ymm, avx512) = (avx2_fma.unwrap(), avx512_ymm.unwrap(), avx512.unwrap());
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for n in [0usize, 1, 3, 4, 5, 8, 13, 31, 64, 67] {
        let a: Vec<u64> = (0..n).map(|_| next()).collect();
        let b: Vec<u64> = (0..n)
            .map(|i| if i % 3 == 0 { a[i] } else { next() })
            .collect();
        let ai: Vec<i64> = a.iter().map(|&v| v as i64).collect();
        let bi: Vec<i64> = b.iter().map(|&v| v as i64).collect();
        let a32: Vec<i32> = a.iter().map(|&v| v as i32).collect();
        let b32: Vec<i32> = b.iter().map(|&v| v as i32).collect();
        let a8: Vec<u8> = a.iter().map(|&v| v as u8).collect();
        let a16: Vec<u16> = a.iter().map(|&v| v as u16).collect();
        let cnt: Vec<i64> = b.iter().map(|&v| (v % 80) as i64).collect();
        let f: Vec<f64> = a
            .iter()
            .map(|&v| (v >> 11) as f64 * 1e-12 - 4000.0)
            .collect();
        let run = || {
            let mut r: Vec<Vec<u64>> = Vec::new();
            let mut ou = vec![0u64; n];
            let mut oi = vec![0i64; n];
            macro_rules! u {
                ($f:ident) => {{
                    auto_up::$f(&a, &b, &mut ou);
                    r.push(ou.clone());
                }};
            }
            macro_rules! i {
                ($f:ident) => {{
                    auto_up::$f(&ai, &bi, &mut oi);
                    r.push(oi.iter().map(|&v| v as u64).collect());
                }};
            }
            u!(min_u64);
            u!(max_u64);
            u!(mullo_u64);
            u!(cmpgt_u64);
            u!(cmplt_u64);
            u!(cmple_u64);
            u!(cmpge_u64);
            i!(min_i64);
            i!(max_i64);
            i!(mullo_i64);
            i!(cmple_i64);
            i!(cmpge_i64);
            auto_up::srav_i64(&ai, &cnt, &mut oi);
            r.push(oi.iter().map(|&v| v as u64).collect());
            auto_up::abs_i64(&ai, &mut oi);
            r.push(oi.iter().map(|&v| v as u64).collect());
            auto_up::popcnt_u64(&a, &mut ou);
            r.push(ou.clone());
            let mut o32 = vec![0i32; n];
            auto_up::add_i32(&a32, &b32, &mut o32);
            r.push(o32.iter().map(|&v| v as u64).collect());
            auto_up::cmpgt_i32(&a32, &b32, &mut o32);
            r.push(o32.iter().map(|&v| v as u64).collect());
            let mut o8 = vec![0u8; n];
            auto_up::popcnt_u8(&a8, &mut o8);
            r.push(o8.iter().map(|&v| u64::from(v)).collect());
            let mut o16 = vec![0u16; n];
            auto_up::popcnt_u16(&a16, &mut o16);
            r.push(o16.iter().map(|&v| u64::from(v)).collect());
            // sin/cos and wrap in turns take `vreducepd` on both AVX-512
            // tiers; every explicit tier gives the same bits.
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
            for unit in [
                Angle::Turns,
                Angle::HalfTurns,
                Angle::Degrees,
                Angle::Radians,
            ] {
                let (mut s, mut c, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                sin_cos_f64(&f, unit, &mut s, &mut c);
                wrap_f64(&f, unit, &mut w);
                for t in [avx2_fma, avx512_ymm, avx512] {
                    let (mut s2, mut c2, mut w2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                    sin_cos_f64_with(t, &f, unit, &mut s2, &mut c2);
                    wrap_f64_with(t, &f, unit, &mut w2);
                    assert_eq!(bits(&s2), bits(&s), "sin {t:?} {unit:?} n={n}");
                    assert_eq!(bits(&c2), bits(&c), "cos {t:?} {unit:?} n={n}");
                    assert_eq!(bits(&w2), bits(&w), "wrap {t:?} {unit:?} n={n}");
                }
                r.extend([bits(&s), bits(&c), bits(&w)]);
            }
            r
        };
        set_vector_width(VectorWidth::Max256);
        assert_eq!(best_tier(), avx512_ymm);
        let capped = run();
        set_vector_width(VectorWidth::Max512);
        let wide = run();
        set_vector_width(VectorWidth::Auto);
        for (k, (p, q)) in capped.iter().zip(&wide).enumerate() {
            assert_eq!(p, q, "result {k}, n={n}");
        }
    }
}

use crate::x86::bundles::{V3, V4, V4Vbmi};
use crate::x86::ops::avx512::avx512vbmi::Avx512Vbmi;
use crate::x86::{GenericLevel, detect_features, detect_level};

#[test]
fn bundles_match_level_and_token_probes() {
    let set = detect_features();
    assert_eq!(V3::detect().is_some(), detect_level() >= GenericLevel::V3);
    assert_eq!(V4::detect().is_some(), detect_level() >= GenericLevel::V4);
    assert_eq!(
        V4Vbmi::detect().is_some(),
        V4::detect().is_some() && Avx512Vbmi::from_features(set).is_some()
    );
    // A higher bundle implies the lower ones.
    if V4::detect().is_some() {
        assert!(V3::detect().is_some());
    }
}

#[test]
fn bundles_reject_an_empty_set() {
    let empty = crate::x86::FeatureSet::default();
    assert!(V3::from_features(empty).is_none());
    assert!(V4::from_features(empty).is_none());
    assert!(V4Vbmi::from_features(empty).is_none());
}

crate::avx512_v4_vbmi_fn! {
    fn reverse_bytes(v: V4Vbmi, a: [u8; 64]) -> [u8; 64] {
        let idx: [u8; 64] = core::array::from_fn(|i| 63 - i as u8);
        v.vbmi.permutexvar_u8x64(idx, a)
    }
}

#[test]
fn v4_vbmi_fn_runs_with_bundle() {
    let Some(v) = V4Vbmi::detect() else { return };
    let a: [u8; 64] = core::array::from_fn(|i| i as u8);
    let want: [u8; 64] = core::array::from_fn(|i| 63 - i as u8);
    assert_eq!(reverse_bytes(v, a), want);
}

crate::avx512_v4_fn! {
    /// `codes << shift`, then back: `clamp(x, 0, max)` to `u16`, `k`-masked
    /// tail: the keinbonus `widen` / `narrow` shape on V4 token methods.
    fn widen_narrow(v: V4, src: &[u16], shift: u32, max: i32, wide: &mut [i32], out: &mut [u16]) {
        let bw_vl = v.avx512bw_vl();
        let mut i = 0;
        while i < src.len() {
            let end = (i + 16).min(src.len());
            let x = v.avx512f.cvtepu16_i32x16(bw_vl.partial_load_u16x16(&src[i..end]));
            let x = x.map(|e| e << shift);
            v.avx512f.partial_store_i32x16(x, &mut wide[i..end]);
            let y = x.map(|e| e.clamp(0, max));
            bw_vl.partial_store_u16x16(v.avx512f.cvtepi32_u16x16(y), &mut out[i..end]);
            i = end;
        }
    }
}

#[test]
fn v4_reaches_the_bw_vl_word_ops() {
    let Some(v) = V4::detect() else { return };
    for n in 0..50 {
        let src: Vec<u16> = (0..n).map(|i| (i as u16).wrapping_mul(2741)).collect();
        let mut wide = vec![-7; n];
        let mut out = vec![7u16; n];
        widen_narrow(v, &src, 4, 40_000, &mut wide, &mut out);
        for i in 0..n {
            assert_eq!(wide[i], i32::from(src[i]) << 4, "{n} {i}");
            assert_eq!(
                out[i],
                (i32::from(src[i]) << 4).min(40_000) as u16,
                "{n} {i}"
            );
        }
    }
}

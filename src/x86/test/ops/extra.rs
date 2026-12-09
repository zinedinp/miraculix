use crate::x86::ops::avx::avx::Avx;
use crate::x86::ops::avx::avx2::Avx2;
use crate::x86::ops::avx512::avx512bw::Avx512Bw;
use crate::x86::ops::avx512::avx512f::Avx512f;
use crate::x86::ops::avx512::avx512vl::{Avx512BwVl, Avx512FVl};
use crate::x86::ops::sse::sse2::Sse2;
use crate::x86::ops::sse::sse41::Sse41;

/// Scalar unpack: per `lane_bytes`-wide lane, interleave `elem`-sized halves.
fn unpack_ref<T: Copy + Default, const N: usize>(
    a: [T; N],
    b: [T; N],
    per_lane: usize,
    hi: bool,
) -> [T; N] {
    let mut out = [T::default(); N];
    for lane in 0..N / per_lane {
        let base = lane * per_lane;
        let off = if hi { per_lane / 2 } else { 0 };
        for i in 0..per_lane / 2 {
            out[base + 2 * i] = a[base + off + i];
            out[base + 2 * i + 1] = b[base + off + i];
        }
    }
    out
}

fn seq<const N: usize>(start: u8) -> [u8; N] {
    core::array::from_fn(|i| start.wrapping_add(i as u8).wrapping_mul(7))
}

#[test]
fn cvt_f32_f64_roundtrip_all_widths() {
    if let Some(t) = Sse2::detect() {
        let w = t.cvt_f32x4_to_f64x2([1.5, -2.25, 9.0, 9.0]);
        assert_eq!(w, [1.5, -2.25]);
        assert_eq!(
            t.cvt_f64x2_to_f32x4([0.1, -3.0]),
            [0.1f64 as f32, -3.0, 0.0, 0.0]
        );
    }
    if let Some(t) = Avx::detect() {
        let a = [1.0f32, -2.5, 3.25, 1e10];
        assert_eq!(t.cvt_f32x4_to_f64x4(a), a.map(f64::from));
        let d = [0.1f64, -2.0, 1e300, 5.5];
        assert_eq!(t.cvt_f64x4_to_f32x4(d), d.map(|x| x as f32));
    }
    if let Some(t) = Avx512f::detect() {
        let a: [f32; 8] = core::array::from_fn(|i| i as f32 * 1.1 - 3.0);
        assert_eq!(t.cvt_f32x8_to_f64x8(a), a.map(f64::from));
        let d: [f64; 8] = core::array::from_fn(|i| i as f64 * 0.1 + 1e-9);
        assert_eq!(t.cvt_f64x8_to_f32x8(d), d.map(|x| x as f32));
    }
}

#[test]
fn unpack_matches_scalar() {
    if let Some(t) = Sse2::detect() {
        let (a, b) = (seq::<16>(1), seq::<16>(100));
        assert_eq!(t.unpacklo_u8x16(a, b), unpack_ref(a, b, 16, false));
        assert_eq!(t.unpackhi_u8x16(a, b), unpack_ref(a, b, 16, true));
    }
    if let Some(t) = Avx2::detect() {
        let (a, b) = (seq::<32>(1), seq::<32>(100));
        assert_eq!(t.unpacklo_u8x32(a, b), unpack_ref(a, b, 16, false));
        assert_eq!(t.unpackhi_u8x32(a, b), unpack_ref(a, b, 16, true));
        let (a, b): ([i16; 16], [i16; 16]) = (
            core::array::from_fn(|i| i as i16),
            core::array::from_fn(|i| -(i as i16)),
        );
        assert_eq!(t.unpacklo_i16x16(a, b), unpack_ref(a, b, 8, false));
        assert_eq!(t.unpackhi_i16x16(a, b), unpack_ref(a, b, 8, true));
        let (a, b): ([i32; 8], [i32; 8]) = (
            core::array::from_fn(|i| i as i32),
            core::array::from_fn(|i| 100 + i as i32),
        );
        assert_eq!(t.unpacklo_i32x8(a, b), unpack_ref(a, b, 4, false));
        assert_eq!(t.unpackhi_i32x8(a, b), unpack_ref(a, b, 4, true));
        let (a, b): ([i64; 4], [i64; 4]) = ([1, 2, 3, 4], [10, 20, 30, 40]);
        assert_eq!(t.unpacklo_i64x4(a, b), unpack_ref(a, b, 2, false));
        assert_eq!(t.unpackhi_i64x4(a, b), unpack_ref(a, b, 2, true));
    }
    if let Some(t) = Avx512Bw::detect() {
        let (a, b) = (seq::<64>(1), seq::<64>(100));
        assert_eq!(t.unpacklo_u8x64(a, b), unpack_ref(a, b, 16, false));
        assert_eq!(t.unpackhi_u8x64(a, b), unpack_ref(a, b, 16, true));
        let (a, b): ([i16; 32], [i16; 32]) = (
            core::array::from_fn(|i| i as i16),
            core::array::from_fn(|i| 500 + i as i16),
        );
        assert_eq!(t.unpacklo_i16x32(a, b), unpack_ref(a, b, 8, false));
        assert_eq!(t.unpackhi_i16x32(a, b), unpack_ref(a, b, 8, true));
    }
    if let Some(t) = Avx512f::detect() {
        let (a, b): ([i32; 16], [i32; 16]) = (
            core::array::from_fn(|i| i as i32),
            core::array::from_fn(|i| 100 + i as i32),
        );
        assert_eq!(t.unpacklo_i32x16(a, b), unpack_ref(a, b, 4, false));
        assert_eq!(t.unpackhi_i32x16(a, b), unpack_ref(a, b, 4, true));
        let (a, b): ([i64; 8], [i64; 8]) = (
            core::array::from_fn(|i| i as i64),
            core::array::from_fn(|i| 100 + i as i64),
        );
        assert_eq!(t.unpacklo_i64x8(a, b), unpack_ref(a, b, 2, false));
        assert_eq!(t.unpackhi_i64x8(a, b), unpack_ref(a, b, 2, true));
    }
}

fn shuffle_ref<const N: usize>(table: [i8; N], idx: [i8; N]) -> [i8; N] {
    core::array::from_fn(|i| {
        if idx[i] < 0 {
            0
        } else {
            table[i / 16 * 16 + (idx[i] as usize & 15)]
        }
    })
}

#[test]
fn byte_shuffle_is_in_lane() {
    let idx32: [i8; 32] =
        core::array::from_fn(|i| if i % 5 == 0 { -1 } else { ((i * 3) % 32) as i8 });
    if let Some(t) = Avx2::detect() {
        let table: [i8; 32] = core::array::from_fn(|i| i as i8 + 1);
        assert_eq!(t.shuffle_i8x32(table, idx32), shuffle_ref(table, idx32));
    }
    if let Some(t) = Avx512Bw::detect() {
        let idx: [i8; 64] = core::array::from_fn(|i| {
            if i % 7 == 0 {
                -128
            } else {
                ((i * 5) % 64) as i8
            }
        });
        let table: [i8; 64] = core::array::from_fn(|i| i as i8 + 1);
        assert_eq!(t.shuffle_i8x64(table, idx), shuffle_ref(table, idx));
    }
}

#[test]
fn zero_extend_u8_u16() {
    let bytes: [u8; 32] = core::array::from_fn(|i| 255 - i as u8 * 3);
    if let Some(t) = Sse41::detect() {
        let a: [u8; 16] = core::array::from_fn(|i| bytes[i]);
        assert_eq!(
            t.cvtepu8_u16x8(a),
            core::array::from_fn(|i| u16::from(a[i]))
        );
    }
    if let Some(t) = Avx2::detect() {
        let a: [u8; 16] = core::array::from_fn(|i| bytes[i]);
        assert_eq!(
            t.cvtepu8_u16x16(a),
            core::array::from_fn(|i| u16::from(a[i]))
        );
    }
    if let Some(t) = Avx512Bw::detect() {
        assert_eq!(
            t.cvtepu8_u16x32(bytes),
            core::array::from_fn(|i| u16::from(bytes[i]))
        );
    }
}

#[test]
fn runtime_count_shifts() {
    let a8: [u16; 8] = core::array::from_fn(|i| 0x8001u16.wrapping_mul(i as u16 + 1));
    for count in [0u32, 1, 7, 15, 16, 40, u32::MAX] {
        let l = |x: u16| if count >= 16 { 0 } else { x << count };
        let r = |x: u16| if count >= 16 { 0 } else { x >> count };
        if let Some(t) = Sse2::detect() {
            assert_eq!(t.sll_u16x8(a8, count), a8.map(l));
            assert_eq!(t.srl_u16x8(a8, count), a8.map(r));
        }
        let a16: [u16; 16] = core::array::from_fn(|i| a8[i % 8] ^ i as u16);
        if let Some(t) = Avx2::detect() {
            assert_eq!(t.sll_u16x16(a16, count), a16.map(l));
            assert_eq!(t.srl_u16x16(a16, count), a16.map(r));
        }
        let a32: [u16; 32] = core::array::from_fn(|i| a8[i % 8] ^ i as u16);
        if let Some(t) = Avx512Bw::detect() {
            assert_eq!(t.sll_u16x32(a32, count), a32.map(l));
            assert_eq!(t.srl_u16x32(a32, count), a32.map(r));
        }
    }
}

#[test]
fn bit_k_of_every_byte_via_sll_movemask() {
    // The use case from the TODO: movemask(sll(v, 7 - bit)) == bit `bit` of every byte.
    let Some(t) = Sse2::detect() else { return };
    let bytes: [u8; 16] = seq(3);
    let words: [u16; 8] =
        core::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
    for bit in 0..8u32 {
        let shifted = t.sll_u16x8(words, 7 - bit);
        let sh_bytes: [i8; 16] =
            core::array::from_fn(|i| shifted[i / 2].to_le_bytes()[i % 2] as i8);
        let got = t.movemask_i8x16(sh_bytes) as u32 & 0xFFFF;
        let want = (0..16).fold(0u32, |m, i| m | (u32::from(bytes[i] >> bit & 1) << i));
        assert_eq!(got, want, "bit {bit}");
    }
}

#[test]
fn partial_loads() {
    let Some(t) = Sse2::detect() else { return };
    assert_eq!(
        t.loadl_u8x8([1, 2, 3, 4, 5, 6, 7, 8]),
        [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(t.cvtsi32_u32x4(0xDEAD_BEEF), [0xDEAD_BEEF, 0, 0, 0]);
    assert_eq!(t.cvtsi64_u64x2(u64::MAX - 1), [u64::MAX - 1, 0]);
}

#[test]
fn cross_lane_fixups() {
    if let Some(t) = Avx2::detect() {
        let a = [1i64, 2, 3, 4];
        let b = [5i64, 6, 7, 8];
        assert_eq!(t.permute2x128_i64x4::<0x20>(a, b), [1, 2, 5, 6]);
        assert_eq!(t.permute2x128_i64x4::<0x31>(a, b), [3, 4, 7, 8]);
        assert_eq!(t.permute2x128_i64x4::<0x01>(a, b), [3, 4, 1, 2]);
        assert_eq!(t.permute2x128_i64x4::<0x80>(a, b), [1, 2, 0, 0]);
        let lane: [u8; 16] = seq(9);
        let w = t.broadcast_u8x16_to_x32(lane);
        assert_eq!(&w[..16], &lane);
        assert_eq!(&w[16..], &lane);
    }
    if let Some(t) = Avx512f::detect() {
        let lane: [u8; 16] = seq(9);
        let w = t.broadcast_u8x16_to_x64(lane);
        for chunk in w.chunks(16) {
            assert_eq!(chunk, &lane);
        }
        let a: [u64; 8] = core::array::from_fn(|i| i as u64);
        let b: [u64; 8] = core::array::from_fn(|i| 100 + i as u64);
        let idx: [u64; 8] = [8, 0, 15, 7, 9, 1, 14, 6];
        let want = idx.map(|i| {
            if i & 8 != 0 {
                b[(i & 7) as usize]
            } else {
                a[(i & 7) as usize]
            }
        });
        assert_eq!(t.permutex2var_u64x8(a, idx, b), want);
    }
}

#[test]
fn byte_masks_as_u64() {
    let Some(t) = Avx512Bw::detect() else { return };
    let a: [u8; 64] = seq(5);
    for bit in 0..8 {
        let got = t.test_u8x64_mask(a, [1 << bit; 64]);
        let want = (0..64).fold(0u64, |m, i| m | (u64::from(a[i] >> bit & 1) << i));
        assert_eq!(got, want, "bit {bit}");
    }
    let b: [u8; 64] = seq(77);
    let k = 0xF0F0_1234_ABCD_0F0Fu64;
    let got = t.mask_blend_u8x64(k, a, b);
    let want: [u8; 64] = core::array::from_fn(|i| if k >> i & 1 != 0 { b[i] } else { a[i] });
    assert_eq!(got, want);
}

/// `i32` edge values for the narrows, then a spread of others.
fn i32_edges<const N: usize>(round: usize) -> [i32; N] {
    const EDGE: [i32; 12] = [
        0,
        1,
        -1,
        65535,
        65536,
        65534,
        32767,
        32768,
        -65536,
        i32::MIN,
        i32::MAX,
        0x1234_5678,
    ];
    core::array::from_fn(|i| {
        let k = i + round * N;
        if k < EDGE.len() {
            EDGE[k]
        } else {
            (k as i32)
                .wrapping_mul(0x9E37_79B9u32 as i32)
                .rotate_left(k as u32)
        }
    })
}

#[test]
fn zero_extend_u16_i32() {
    let words: [u16; 16] = [
        0, 1, 2, 255, 256, 32767, 32768, 32769, 65534, 65535, 0x8001, 0x7FFE, 4095, 4096, 12345,
        54321,
    ];
    let want = |a: &[u16]| -> Vec<i32> { a.iter().map(|&x| i32::from(x)).collect() };
    for rot in 0..16 {
        let mut w = words;
        w.rotate_left(rot);
        if let Some(t) = Sse41::detect() {
            let a: [u16; 8] = core::array::from_fn(|i| w[i]);
            assert_eq!(t.cvtepu16_i32x4(a).to_vec(), want(&a[..4]));
        }
        if let Some(t) = Avx2::detect() {
            let a: [u16; 8] = core::array::from_fn(|i| w[i]);
            assert_eq!(t.cvtepu16_i32x8(a).to_vec(), want(&a));
        }
        if let Some(t) = Avx512f::detect() {
            assert_eq!(t.cvtepu16_i32x16(w).to_vec(), want(&w));
        }
    }
}

#[test]
fn narrow_i32_u16_truncating_and_saturating() {
    let trunc = |x: i32| x as u16;
    let usat = |x: u32| x.min(65535) as u16;
    let packus = |x: i32| x.clamp(0, 65535) as u16;
    for round in 0..64 {
        let a16: [i32; 16] = i32_edges(round);
        let a8: [i32; 8] = core::array::from_fn(|i| a16[(i + round) % 16]);
        let b8: [i32; 8] = core::array::from_fn(|i| a16[15 - (i + round) % 16]);
        let u16s: [u32; 16] = a16.map(|x| x as u32);
        let u8s: [u32; 8] = a8.map(|x| x as u32);
        if let Some(t) = Avx512f::detect() {
            assert_eq!(t.cvtepi32_u16x16(a16), a16.map(trunc), "vpmovdw {a16:?}");
            assert_eq!(
                t.cvtusepi32_u16x16(u16s),
                u16s.map(usat),
                "vpmovusdw {u16s:?}"
            );
        }
        if let Some(t) = Avx512FVl::detect() {
            assert_eq!(t.cvtepi32_u16x8(a8), a8.map(trunc), "vpmovdw ymm {a8:?}");
            assert_eq!(
                t.cvtusepi32_u16x8(u8s),
                u8s.map(usat),
                "vpmovusdw ymm {u8s:?}"
            );
        }
        if let Some(t) = Sse41::detect() {
            let (a, b): ([i32; 4], [i32; 4]) = (
                core::array::from_fn(|i| a8[i]),
                core::array::from_fn(|i| b8[i]),
            );
            let want: [u16; 8] =
                core::array::from_fn(|i| packus(if i < 4 { a[i] } else { b[i - 4] }));
            assert_eq!(t.packus_i32x4(a, b), want, "packusdw {a:?} {b:?}");
        }
        if let Some(t) = Avx2::detect() {
            // Raw `vpackusdw`: per 128-bit lane, `a` then `b`.
            let want: [u16; 16] = core::array::from_fn(|i| {
                let (lane, j) = (i / 8, i % 8);
                packus(if j < 4 {
                    a8[4 * lane + j]
                } else {
                    b8[4 * lane + j - 4]
                })
            });
            assert_eq!(t.packus_i32x8(a8, b8), want, "vpackusdw {a8:?} {b8:?}");
            assert_eq!(
                t.packus_i32x8_to_u16x8(a8),
                a8.map(packus),
                "in order {a8:?}"
            );
            assert_eq!(
                t.packus_i32x16_to_u16x16(a16),
                a16.map(packus),
                "in order {a16:?}"
            );
        }
    }
}

/// `(idx & n ? b : a)[idx & (n - 1)]`, higher index bits ignored.
fn permute2_ref<T: Copy, const N: usize>(a: [T; N], idx: [u32; N], b: [T; N]) -> [T; N] {
    core::array::from_fn(|i| {
        let j = idx[i] as usize % (2 * N);
        if j >= N { b[j - N] } else { a[j] }
    })
}

#[test]
fn dword_two_source_permutes() {
    let a16: [i32; 16] = core::array::from_fn(|i| i as i32 * 3 - 20);
    let b16: [i32; 16] = core::array::from_fn(|i| i32::MIN + i as i32);
    let ua16 = a16.map(|x| x as u32);
    let ub16 = b16.map(|x| x as u32);
    let (a8, b8): ([i32; 8], [i32; 8]) = (
        core::array::from_fn(|i| a16[i]),
        core::array::from_fn(|i| b16[i]),
    );
    let (ua8, ub8) = (a8.map(|x| x as u32), b8.map(|x| x as u32));
    // Every lane sees every index (both sources), with and without garbage
    // above the used bits; then the interleave and even-lane patterns.
    let mut patterns16: Vec<[u32; 16]> = Vec::new();
    let mut patterns8: Vec<[u32; 8]> = Vec::new();
    for garbage in [0u32, 0xFFFF_FFE0, 0x8000_0040, 0x20] {
        for j in 0..32u32 {
            patterns16.push(core::array::from_fn(|i| {
                ((j + i as u32 * 7) % 32) | garbage
            }));
            patterns8.push(core::array::from_fn(|i| {
                ((j + i as u32 * 3) % 16) | (garbage & !15)
            }));
        }
    }
    patterns16.push(core::array::from_fn(|i| {
        (i as u32 / 2) + 16 * (i as u32 % 2)
    }));
    patterns16.push(core::array::from_fn(|i| {
        8 + (i as u32 / 2) + 16 * (i as u32 % 2)
    }));
    patterns16.push(core::array::from_fn(|i| 2 * i as u32));
    patterns16.push(core::array::from_fn(|i| 2 * i as u32 + 1));
    patterns8.push(core::array::from_fn(|i| {
        (i as u32 / 2) + 8 * (i as u32 % 2)
    }));
    patterns8.push(core::array::from_fn(|i| 2 * i as u32));
    if let Some(t) = Avx512f::detect() {
        for &idx in &patterns16 {
            assert_eq!(
                t.permutex2var_i32x16(a16, idx, b16),
                permute2_ref(a16, idx, b16),
                "{idx:?}"
            );
            assert_eq!(
                t.permutex2var_u32x16(ua16, idx, ub16),
                permute2_ref(ua16, idx, ub16),
                "{idx:?}"
            );
        }
    }
    if let Some(t) = Avx512FVl::detect() {
        for &idx in &patterns8 {
            assert_eq!(
                t.permutex2var_i32x8(a8, idx, b8),
                permute2_ref(a8, idx, b8),
                "{idx:?}"
            );
            assert_eq!(
                t.permutex2var_u32x8(ua8, idx, ub8),
                permute2_ref(ua8, idx, ub8),
                "{idx:?}"
            );
        }
    }
}

/// Partial load and store of `W` lanes for every length `0..=W + 3`: the
/// load reads only the slice and zero-pads; the store writes only
/// `min(len, W)` elements (the buffer past the slice keeps its sentinel).
macro_rules! check_partial {
    ($t:expr, $T:ty, $W:literal, $load:ident, $store:ident, $edge:expr, $sentinel:expr) => {{
        let edge: [$T; 6] = $edge;
        let src: Vec<$T> = (0..$W + 3)
            .map(|i| {
                if i < 6 {
                    edge[i]
                } else {
                    (i as $T).wrapping_mul(97)
                }
            })
            .collect();
        for len in 0..=$W + 3 {
            let got = $t.$load(&src[..len]);
            let want: [$T; $W] = core::array::from_fn(|i| if i < len { src[i] } else { 0 });
            assert_eq!(got, want, "{} len {len}", stringify!($load));
            let v: [$T; $W] = core::array::from_fn(|i| src[$W + 2 - i]);
            let mut buf = vec![$sentinel; $W + 8];
            $t.$store(v, &mut buf[..len]);
            for (i, &x) in buf.iter().enumerate() {
                let want = if i < len.min($W) { v[i] } else { $sentinel };
                assert_eq!(x, want, "{} len {len} at {i}", stringify!($store));
            }
        }
    }};
}

#[test]
fn k_masked_partial_loads_and_stores() {
    if let Some(t) = Avx512Bw::detect() {
        check_partial!(
            t,
            u16,
            32,
            partial_load_u16x32,
            partial_store_u16x32,
            [0, 65535, 1, 32768, 32767, 65534],
            0xA5A5
        );
        check_partial!(
            t,
            i16,
            32,
            partial_load_i16x32,
            partial_store_i16x32,
            [0, -1, i16::MIN, i16::MAX, 1, -2],
            0x5A5A
        );
    }
    if let Some(t) = Avx512BwVl::detect() {
        check_partial!(
            t,
            u16,
            16,
            partial_load_u16x16,
            partial_store_u16x16,
            [0, 65535, 1, 32768, 32767, 65534],
            0xA5A5
        );
        check_partial!(
            t,
            i16,
            16,
            partial_load_i16x16,
            partial_store_i16x16,
            [0, -1, i16::MIN, i16::MAX, 1, -2],
            0x5A5A
        );
    }
    if let Some(t) = Avx512FVl::detect() {
        check_partial!(
            t,
            i32,
            8,
            partial_load_i32x8,
            partial_store_i32x8,
            [0, -1, i32::MIN, i32::MAX, 65535, -65536],
            0x5A5A_5A5A
        );
        check_partial!(
            t,
            u32,
            8,
            partial_load_u32x8,
            partial_store_u32x8,
            [0, u32::MAX, 1 << 31, 65535, 65536, 7],
            0xA5A5_A5A5
        );
    }
}

#[test]
fn runtime_count_shifts_i32_u32() {
    let base: [i32; 16] = [
        0,
        1,
        -1,
        i32::MIN,
        i32::MAX,
        0x1234_5678,
        -0x1234_5678,
        65535,
        -65536,
        2,
        -2,
        0x4000_0000,
        -0x4000_0000,
        7,
        -7,
        0x0F0F_0F0F,
    ];
    let mut counts: Vec<u32> = (0..=40).collect();
    counts.extend([63, 64, 255, 1 << 31, u32::MAX]);
    for &c in &counts {
        let sll = |x: i32| if c >= 32 { 0 } else { x << c };
        let srl = |x: i32| if c >= 32 { 0 } else { ((x as u32) >> c) as i32 };
        let sra = |x: i32| if c >= 32 { x >> 31 } else { x >> c };
        let (sllu, srlu) = (|x: u32| sll(x as i32) as u32, |x: u32| srl(x as i32) as u32);
        let a16 = base;
        let a8: [i32; 8] = core::array::from_fn(|i| base[(i + c as usize) % 16]);
        let a4: [i32; 4] = core::array::from_fn(|i| base[(3 * i + c as usize) % 16]);
        if let Some(t) = Sse2::detect() {
            assert_eq!(t.sll_i32x4(a4, c), a4.map(sll), "pslld {c}");
            assert_eq!(
                t.sll_u32x4(a4.map(|x| x as u32), c),
                a4.map(|x| sllu(x as u32))
            );
            assert_eq!(
                t.srl_u32x4(a4.map(|x| x as u32), c),
                a4.map(|x| srlu(x as u32))
            );
            assert_eq!(t.srl_i32x4(a4, c), a4.map(srl), "psrld {c}");
            assert_eq!(t.sra_count_i32x4(a4, c), a4.map(sra), "psrad {c}");
        }
        if let Some(t) = Avx2::detect() {
            assert_eq!(t.sll_i32x8(a8, c), a8.map(sll), "vpslld {c}");
            assert_eq!(
                t.sll_u32x8(a8.map(|x| x as u32), c),
                a8.map(|x| sllu(x as u32))
            );
            assert_eq!(
                t.srl_u32x8(a8.map(|x| x as u32), c),
                a8.map(|x| srlu(x as u32))
            );
            assert_eq!(t.srl_i32x8(a8, c), a8.map(srl), "vpsrld {c}");
            assert_eq!(t.sra_count_i32x8(a8, c), a8.map(sra), "vpsrad {c}");
        }
        if let Some(t) = Avx512f::detect() {
            assert_eq!(t.sll_i32x16(a16, c), a16.map(sll), "vpslld zmm {c}");
            assert_eq!(
                t.sll_u32x16(a16.map(|x| x as u32), c),
                a16.map(|x| sllu(x as u32))
            );
            assert_eq!(
                t.srl_u32x16(a16.map(|x| x as u32), c),
                a16.map(|x| srlu(x as u32))
            );
            assert_eq!(t.srl_i32x16(a16, c), a16.map(srl), "vpsrld zmm {c}");
            assert_eq!(t.sra_count_i32x16(a16, c), a16.map(sra), "vpsrad zmm {c}");
        }
    }
}

#[test]
fn packus_of_two_halves_in_order() {
    let Some(t) = Avx2::detect() else { return };
    for round in 0..64 {
        let v: [i32; 16] = i32_edges(round);
        let (a, b): ([i32; 8], [i32; 8]) = (
            core::array::from_fn(|i| v[i]),
            core::array::from_fn(|i| v[8 + i]),
        );
        let want = v.map(|x| x.clamp(0, 65535) as u16);
        assert_eq!(t.packus_i32x8x2_to_u16x16(a, b), want, "{v:?}");
        assert_eq!(t.packus_i32x16_to_u16x16(v), want, "{v:?}");
    }
}

#[test]
fn horizontal_max_u16() {
    let filler = |i: usize, seed: usize| ((i * 7919 + seed * 31) % 50_000) as u16;
    for seed in 0..40 {
        for (pos, top) in [
            (seed % 32, 65535u16),
            (31 - seed % 32, 50_000),
            (seed % 32, 0),
        ] {
            let a32: [u16; 32] = core::array::from_fn(|i| {
                if top == 0 {
                    0
                } else if i == pos {
                    top
                } else {
                    filler(i, seed)
                }
            });
            let max = |s: &[u16]| s.iter().copied().max().unwrap();
            if let Some(t) = Avx512Bw::detect() {
                assert_eq!(t.reduce_max_u16x32(a32), max(&a32), "{a32:?}");
            }
            let a16: [u16; 16] = core::array::from_fn(|i| a32[(i + pos) % 32]);
            if let Some(t) = Avx2::detect() {
                assert_eq!(t.reduce_max_u16x16(a16), max(&a16), "{a16:?}");
            }
            let a8: [u16; 8] = core::array::from_fn(|i| a32[(i + pos) % 32]);
            if let Some(t) = Sse41::detect() {
                assert_eq!(t.reduce_max_u16x8(a8), max(&a8), "{a8:?}");
            }
        }
    }
}

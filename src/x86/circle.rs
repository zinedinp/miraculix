//! x86 bindings for the circle functions (`crate::circle`): the lane ops
//! `trig_eval!` / `wrap_eval!` need on top of the `x86::poly` arithmetic, the
//! kernels (the shared slice loops expanded per tier and family), and the
//! dispatchers behind `x86::reduce::{sin_f64, .., wrap_f32}`.
//!
//! | Kernel | Binding | Serves tiers |
//! |---|---|---|
//! | unfused, AVX-512F (+ DQ: `vreducepd`) | `avx512_f64` (8 lanes) | `Avx512` |
//! | unfused, AVX-512VL + DQ at 256 bit | `avx_f64` (4 lanes, `k` masks, `vreducepd`) | `Avx512Ymm` (`wrap`: turns only) |
//! | unfused, AVX2 | `avx_f64` (4 lanes) | `Avx2Fma`, `Avx2`; `wrap` on `Avx512Ymm` but in turns |
//! | unfused, SSE2 | `sse2_f64` (2 lanes) | `Avx`, `Sse2` |
//! | fused, AVX-512F (+ DQ) | `avx512_f64` with `vfmadd` | `Avx512` |
//! | fused, AVX-512VL + DQ at 256 bit | `avx_fma_f64` | `Avx512Ymm` |
//! | fused, AVX2 + FMA | `avx_fma_f64` | `Avx2Fma` |
//! | fused, software `fma` in lanes (`x86::softfma`) | `avx2_f64_soft` | `Avx2` |
//! | fused, software `fma` in lanes | `sse2_f64_soft` | `Avx`, `Sse2` |
//! | fused, software `fma` | scalar | `Scalar` |
//!
//! Turns and half turns (and `wrap` in turns) take their exact remainder
//! from `vreducepd` where there is AVX-512DQ (`rem_pow2`, see `unit_rem!`):
//! the same values as the round-and-subtract of the other tiers. The
//! AVX-512 bindings (`k` masks) and the AVX2 ones (`vmaskmovpd` /
//! `vmaskmovps`) load and store the tail with a mask (`load_part`,
//! `store_part`) instead of a padded copy; SSE2 pads. The `Avx512Ymm` kernels never
//! touch a `zmm` register (checked in the disassembly; see
//! `doc/platforms/avx512.md`).
//!
//! `f32` slices run in `f64` lanes too (converted on load, rounded once on
//! store), with the shorter `f32` reduction and kernel (`trig_eval_f32!`).

use super::reduce::{Tier, TierKind};
use crate::circle::Angle;
use crate::circle::scalar::{self, Elem};
use crate::circle::slices::{trig_slices, wrap_slices};

/// Lane ops (see `crate::circle::scalar::lanes`) over an `x86::poly` binding.
mod lanes {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    use crate::lanes::Elem;

    /// `E` is `f32` (else `f64`): `Elem` has exactly these two impls, and
    /// the size check makes the pointer casts of the masked I/O sound even
    /// if that changed.
    #[inline(always)] // inlined into each `#[target_feature]` kernel
    #[allow(
        clippy::inline_always,
        reason = "must inline into the target-feature kernels"
    )]
    fn narrow_is_f32<E: Elem>() -> bool {
        const {
            assert!(size_of::<E>() == if E::NARROW { 4 } else { 8 });
        }
        E::NARROW
    }

    /// 128-bit: masks are full-lane (`select` is `and`/`andnot`/`or`).
    macro_rules! lanes_sse2 {
        ($name:ident, $base:ident) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::$base::*;
                pub(crate) type M = __m128d;
                crate::lanes::part_io!("sse2");
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn abs(v: __m128d) -> __m128d {
                    _mm_andnot_pd(_mm_set1_pd(-0.0), v)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn neg(v: __m128d) -> __m128d {
                    _mm_xor_pd(v, _mm_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn and_sign(v: __m128d) -> __m128d {
                    _mm_and_pd(v, _mm_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn eq(a: __m128d, b: __m128d) -> M {
                    _mm_cmpeq_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn ge(a: __m128d, b: __m128d) -> M {
                    _mm_cmpge_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn lt(a: __m128d, b: __m128d) -> M {
                    _mm_cmplt_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn not_lt(a: __m128d, b: __m128d) -> M {
                    _mm_cmpnlt_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn mand(a: M, b: M) -> M {
                    _mm_and_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn mxor(a: M, b: M) -> M {
                    _mm_xor_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn select(m: M, yes: __m128d, no: __m128d) -> __m128d {
                    _mm_or_pd(_mm_and_pd(m, yes), _mm_andnot_pd(m, no))
                }
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn any(m: M) -> bool {
                    _mm_movemask_pd(m) != 0
                }
                /// Bit `K` of each lane's integer, spread over the lane (no
                /// 64-bit arithmetic shift in SSE2: shift, then copy the high
                /// dword's sign).
                #[inline]
                #[target_feature(enable = "sse2")]
                pub(crate) fn quad(big: __m128d) -> (M, M) {
                    let q = _mm_castpd_si128(big);
                    let b0 = _mm_srai_epi32::<31>(_mm_slli_epi64::<63>(q));
                    let b1 = _mm_srai_epi32::<31>(_mm_slli_epi64::<62>(q));
                    (
                        _mm_castsi128_pd(_mm_shuffle_epi32::<0b11_11_01_01>(b0)),
                        _mm_castsi128_pd(_mm_shuffle_epi32::<0b11_11_01_01>(b1)),
                    )
                }
                #[inline]
                pub(crate) fn rem_pow2(_: __m128d, _: f64) -> Option<__m128d> {
                    None
                }
            }
        };
    }
    lanes_sse2!(sse2, sse2_f64);
    lanes_sse2!(sse2_soft, sse2_f64_soft);

    /// `-1` then `0`: the 4-lane window at `4 - n` sets lanes `..n` (the
    /// `vmaskmov` masks of the AVX2 tail, read by their sign bits).
    static TAIL_MASK_64: [i64; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];
    static TAIL_MASK_32: [i32; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];

    /// 256-bit: masks are read by their sign bit only (`blendv`, `movemask`).
    macro_rules! lanes_avx2 {
        ($name:ident, $base:ident, $feat:literal) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::$base::*;
                pub(crate) type M = __m256d;
                /// The tail by masked loads and stores (`vmaskmovpd` /
                /// `vmaskmovps`, AVX) instead of a padded copy: no round
                /// trip through the stack, whose masked store LLVM made and
                /// whose reload could not be forwarded.
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn load_part<E: Elem>(a: &[E], i: usize, n: usize) -> __m256d {
                    let a = &a[i..i + n];
                    if n == LANES {
                        return load(&a.first_chunk::<4>().unwrap().map(Elem::get));
                    }
                    // SAFETY: the windows are in bounds (`n < 4`); lanes
                    // `n..` are masked off (not accessed, read as zero) and
                    // `vmaskmov` takes any alignment; `E` is `f32` exactly
                    // when `NARROW` (`narrow_is_f32`).
                    unsafe {
                        if narrow_is_f32::<E>() {
                            let m = _mm_loadu_si128(TAIL_MASK_32[4 - n..][..4].as_ptr().cast());
                            _mm256_cvtps_pd(_mm_maskload_ps(a.as_ptr().cast(), m))
                        } else {
                            let m = _mm256_loadu_si256(TAIL_MASK_64[4 - n..][..4].as_ptr().cast());
                            _mm256_maskload_pd(a.as_ptr().cast(), m)
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn store_part<E: Elem>(out: &mut [E], i: usize, n: usize, v: __m256d) {
                    let out = &mut out[i..i + n];
                    if n == LANES {
                        *out.first_chunk_mut::<4>().unwrap() = store(v).map(E::put);
                        return;
                    }
                    // SAFETY: as in `load_part`.
                    unsafe {
                        if narrow_is_f32::<E>() {
                            let m = _mm_loadu_si128(TAIL_MASK_32[4 - n..][..4].as_ptr().cast());
                            _mm_maskstore_ps(out.as_mut_ptr().cast(), m, _mm256_cvtpd_ps(v));
                        } else {
                            let m = _mm256_loadu_si256(TAIL_MASK_64[4 - n..][..4].as_ptr().cast());
                            _mm256_maskstore_pd(out.as_mut_ptr().cast(), m, v);
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn abs(v: __m256d) -> __m256d {
                    _mm256_andnot_pd(_mm256_set1_pd(-0.0), v)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn neg(v: __m256d) -> __m256d {
                    _mm256_xor_pd(v, _mm256_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn and_sign(v: __m256d) -> __m256d {
                    _mm256_and_pd(v, _mm256_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn eq(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn ge(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd::<_CMP_GE_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn lt(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd::<_CMP_LT_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn not_lt(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd::<_CMP_NLT_UQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn mand(a: M, b: M) -> M {
                    _mm256_and_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn mxor(a: M, b: M) -> M {
                    _mm256_xor_pd(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn select(m: M, yes: __m256d, no: __m256d) -> __m256d {
                    _mm256_blendv_pd(no, yes, m)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn any(m: M) -> bool {
                    _mm256_movemask_pd(m) != 0
                }
                /// Bits 0 and 1 of each lane's integer, moved into the sign bit.
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn quad(big: __m256d) -> (M, M) {
                    let q = _mm256_castpd_si256(big);
                    (
                        _mm256_castsi256_pd(_mm256_slli_epi64::<63>(q)),
                        _mm256_castsi256_pd(_mm256_slli_epi64::<62>(q)),
                    )
                }
                #[inline]
                pub(crate) fn rem_pow2(_: __m256d, _: f64) -> Option<__m256d> {
                    None
                }
            }
        };
    }
    lanes_avx2!(avx2, avx_f64, "avx2");
    lanes_avx2!(avx2_fma, avx_fma_f64, "avx2,fma");
    lanes_avx2!(avx2_soft, avx2_f64_soft, "avx2");

    /// `vreducepd` for the power-of-two steps `unit_rem!` asks for (imm8
    /// `M << 4`, round to nearest even, `8`: no precision exception).
    macro_rules! rem_pow2 {
        ($reduce:ident, $v:ty, $feat:literal) => {
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) fn rem_pow2(x: $v, step: f64) -> Option<$v> {
                if step == 0.25 {
                    Some($reduce::<0x28>(x))
                } else if step == 0.5 {
                    Some($reduce::<0x18>(x))
                } else if step == 1.0 {
                    Some($reduce::<0x08>(x))
                } else {
                    None
                }
            }
        };
    }

    /// 512-bit: masks are `__mmask8`. `$dq`: `vreducepd` for `rem_pow2`.
    macro_rules! lanes_avx512 {
        ($name:ident, $feat:literal, $dq:tt) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::avx512_f64::*;
                pub(crate) type M = __mmask8;
                /// The tail by masked loads and stores (`f32`: 16 lanes
                /// loaded, the low 8 widened; AVX-512F alone has no 256-bit
                /// masked forms).
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn load_part<E: Elem>(a: &[E], i: usize, n: usize) -> __m512d {
                    let a = &a[i..i + n];
                    if n == LANES {
                        return load(&a.first_chunk::<8>().unwrap().map(Elem::get));
                    }
                    let m = ((1u32 << n) - 1) as __mmask8;
                    // SAFETY: lanes `n..` are masked off (not accessed); `E`
                    // is `f32` exactly when `NARROW` (`narrow_is_f32`).
                    unsafe {
                        if narrow_is_f32::<E>() {
                            let v = _mm512_maskz_loadu_ps(__mmask16::from(m), a.as_ptr().cast());
                            _mm512_cvtps_pd(_mm512_castps512_ps256(v))
                        } else {
                            _mm512_maskz_loadu_pd(m, a.as_ptr().cast())
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn store_part<E: Elem>(out: &mut [E], i: usize, n: usize, v: __m512d) {
                    let out = &mut out[i..i + n];
                    if n == LANES {
                        *out.first_chunk_mut::<8>().unwrap() = store(v).map(E::put);
                        return;
                    }
                    let m = ((1u32 << n) - 1) as __mmask8;
                    // SAFETY: as in `load_part`.
                    unsafe {
                        if narrow_is_f32::<E>() {
                            let f = _mm512_castps256_ps512(_mm512_cvtpd_ps(v));
                            _mm512_mask_storeu_ps(out.as_mut_ptr().cast(), __mmask16::from(m), f);
                        } else {
                            _mm512_mask_storeu_pd(out.as_mut_ptr().cast(), m, v);
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn abs(v: __m512d) -> __m512d {
                    _mm512_abs_pd(v)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn neg(v: __m512d) -> __m512d {
                    _mm512_castsi512_pd(_mm512_xor_si512(
                        _mm512_castpd_si512(v),
                        _mm512_set1_epi64(i64::MIN),
                    ))
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn and_sign(v: __m512d) -> __m512d {
                    _mm512_castsi512_pd(_mm512_and_si512(
                        _mm512_castpd_si512(v),
                        _mm512_set1_epi64(i64::MIN),
                    ))
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn eq(a: __m512d, b: __m512d) -> M {
                    _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn ge(a: __m512d, b: __m512d) -> M {
                    _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn lt(a: __m512d, b: __m512d) -> M {
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn not_lt(a: __m512d, b: __m512d) -> M {
                    _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(a, b)
                }
                #[inline]
                pub(crate) fn mand(a: M, b: M) -> M {
                    a & b
                }
                #[inline]
                pub(crate) fn mxor(a: M, b: M) -> M {
                    a ^ b
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn select(m: M, yes: __m512d, no: __m512d) -> __m512d {
                    _mm512_mask_blend_pd(m, no, yes)
                }
                #[inline]
                pub(crate) fn any(m: M) -> bool {
                    m != 0
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn quad(big: __m512d) -> (M, M) {
                    let q = _mm512_castpd_si512(big);
                    (
                        _mm512_test_epi64_mask(q, _mm512_set1_epi64(1)),
                        _mm512_test_epi64_mask(q, _mm512_set1_epi64(2)),
                    )
                }
                lanes_avx512!(@rem $dq, $feat);
            }
        };
        (@rem false, $feat:literal) => {
            #[inline]
            pub(crate) fn rem_pow2(_: __m512d, _: f64) -> Option<__m512d> {
                None
            }
        };
        (@rem true, $feat:literal) => {
            rem_pow2!(_mm512_reduce_pd, __m512d, $feat);
        };
    }
    lanes_avx512!(avx512, "avx512f", false);
    lanes_avx512!(avx512dq, "avx512f,avx512dq", true);

    /// AVX-512 on 256-bit vectors (the `Avx512Ymm` tier): masks are
    /// `__mmask8` in `k` registers, `rem_pow2` is `vreducepd ymm`. Only VL
    /// forms: no `zmm` register.
    macro_rules! lanes_ymm {
        (@rem false) => {
            #[inline]
            pub(crate) fn rem_pow2(_: __m256d, _: f64) -> Option<__m256d> {
                None
            }
        };
        (@rem true) => {
            rem_pow2!(_mm256_reduce_pd, __m256d, "avx2,fma,avx512f,avx512vl,avx512dq");
        };
        ($name:ident, $base:ident, $dq:tt) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::$base::*;
                pub(crate) type M = __mmask8;
                /// The tail by masked loads and stores (`vmovupd` /
                /// `vmovups` with a `k` mask) instead of a padded copy.
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn load_part<E: Elem>(a: &[E], i: usize, n: usize) -> __m256d {
                    let a = &a[i..i + n];
                    if n == LANES {
                        return load(&a.first_chunk::<4>().unwrap().map(Elem::get));
                    }
                    let m = ((1u32 << n) - 1) as __mmask8;
                    // SAFETY: lanes `n..` are masked off (not accessed); `E`
                    // is `f32` exactly when `NARROW` (`narrow_is_f32`).
                    unsafe {
                        if narrow_is_f32::<E>() {
                            _mm256_cvtps_pd(_mm_maskz_loadu_ps(m, a.as_ptr().cast()))
                        } else {
                            _mm256_maskz_loadu_pd(m, a.as_ptr().cast())
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn store_part<E: Elem>(out: &mut [E], i: usize, n: usize, v: __m256d) {
                    let out = &mut out[i..i + n];
                    if n == LANES {
                        *out.first_chunk_mut::<4>().unwrap() = store(v).map(E::put);
                        return;
                    }
                    let m = ((1u32 << n) - 1) as __mmask8;
                    // SAFETY: as in `load_part`.
                    unsafe {
                        if narrow_is_f32::<E>() {
                            _mm_mask_storeu_ps(out.as_mut_ptr().cast(), m, _mm256_cvtpd_ps(v));
                        } else {
                            _mm256_mask_storeu_pd(out.as_mut_ptr().cast(), m, v);
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn abs(v: __m256d) -> __m256d {
                    _mm256_andnot_pd(_mm256_set1_pd(-0.0), v)
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn neg(v: __m256d) -> __m256d {
                    _mm256_xor_pd(v, _mm256_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn and_sign(v: __m256d) -> __m256d {
                    _mm256_and_pd(v, _mm256_set1_pd(-0.0))
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn eq(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd_mask::<_CMP_EQ_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn ge(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd_mask::<_CMP_GE_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn lt(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd_mask::<_CMP_LT_OQ>(a, b)
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn not_lt(a: __m256d, b: __m256d) -> M {
                    _mm256_cmp_pd_mask::<_CMP_NLT_UQ>(a, b)
                }
                #[inline]
                pub(crate) fn mand(a: M, b: M) -> M {
                    a & b
                }
                #[inline]
                pub(crate) fn mxor(a: M, b: M) -> M {
                    a ^ b
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn select(m: M, yes: __m256d, no: __m256d) -> __m256d {
                    _mm256_mask_blend_pd(m, no, yes)
                }
                #[inline]
                pub(crate) fn any(m: M) -> bool {
                    m != 0
                }
                #[inline]
                #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
                pub(crate) fn quad(big: __m256d) -> (M, M) {
                    let q = _mm256_castpd_si256(big);
                    (
                        _mm256_test_epi64_mask(q, _mm256_set1_epi64x(1)),
                        _mm256_test_epi64_mask(q, _mm256_set1_epi64x(2)),
                    )
                }
                lanes_ymm!(@rem $dq);
            }
        };
    }
    lanes_ymm!(ymm, avx_f64, false);
    lanes_ymm!(ymm_fma, avx_fma_f64, false);
    lanes_ymm!(ymm_dq, avx_f64, true);
    lanes_ymm!(ymm_dq_fma, avx_fma_f64, true);
}

/// Kernel `$name` over binding `lanes::$l` with `#[target_feature($feat)]`.
/// The `dq` form takes binding `$dq` (with `vreducepd`) for turns and half
/// turns, each in a loop of its own where the unit is a constant (so the
/// step is, and `rem_pow2` folds to one instruction), and `$l` otherwise.
macro_rules! kernels {
    ($trig:ident, $wrap:tt, $l:ident, $feat:literal, $fam:ident, $f:literal) => {
        #[target_feature(enable = $feat)]
        fn $trig<T: Elem, const S: bool, const C: bool, const RAD: bool>(
            a: &[T],
            unit: Angle,
            sin: &mut [T],
            cos: &mut [T],
        ) {
            const F: bool = $f;
            trig_slices!(lanes::$l; $fam, F, S, C, RAD; a, unit, sin, cos);
        }
        kernels!(@wrap $wrap, $l, $feat);
    };
    (dq $trig:ident, $wrap:tt, $l:ident, $wl:ident, $dq:ident, $feat:literal, $fam:ident, $f:literal) => {
        #[target_feature(enable = $feat)]
        fn $trig<T: Elem, const S: bool, const C: bool, const RAD: bool>(
            a: &[T],
            unit: Angle,
            sin: &mut [T],
            cos: &mut [T],
        ) {
            const F: bool = $f;
            match unit {
                Angle::Turns if !RAD => {
                    trig_slices!(lanes::$dq; $fam, F, S, C, RAD; a, Angle::Turns, sin, cos);
                }
                Angle::HalfTurns if !RAD => {
                    trig_slices!(lanes::$dq; $fam, F, S, C, RAD; a, Angle::HalfTurns, sin, cos);
                }
                _ => trig_slices!(lanes::$l; $fam, F, S, C, RAD; a, unit, sin, cos),
            }
        }
        kernels!(@wrap_dq $wrap, $wl, $dq, $feat);
    };
    (@wrap _, $l:ident, $feat:literal) => {};
    (@wrap $wrap:ident, $l:ident, $feat:literal) => {
        #[target_feature(enable = $feat)]
        fn $wrap<T: Elem, const RAD: bool>(a: &[T], unit: Angle, out: &mut [T]) {
            wrap_slices!(lanes::$l; RAD; a, unit, out);
        }
    };
    (@wrap_dq _, $l:ident, $dq:ident, $feat:literal) => {};
    (@wrap_dq $wrap:ident, $l:ident, $dq:ident, $feat:literal) => {
        #[target_feature(enable = $feat)]
        fn $wrap<T: Elem, const RAD: bool>(a: &[T], unit: Angle, out: &mut [T]) {
            // Half turns: a step of 2, which `vreducepd` cannot take exactly.
            if !RAD && unit == Angle::Turns {
                wrap_slices!(lanes::$dq; RAD; a, Angle::Turns, out);
            } else {
                wrap_slices!(lanes::$l; RAD; a, unit, out);
            }
        }
    };
}
kernels!(trig_avx512, wrap_avx512, avx512, "avx512f", plain, false);
kernels!(dq trig_avx512dq, wrap_avx512dq, avx512, avx512, avx512dq, "avx512f,avx512dq", plain, false);
kernels!(dq trig_ymm, _, ymm, ymm, ymm_dq, "avx2,fma,avx512f,avx512vl,avx512dq", plain, false);
kernels!(trig_avx2, wrap_avx2, avx2, "avx2", plain, false);

/// `wrap` in turns on the `Avx512Ymm` tier (`vreducepd`). The other units
/// take `wrap_avx2` there: the same bits, and faster on Zen 5 (with AVX-512
/// enabled LLVM turns the short compare-and-select chain into `k`-mask
/// sequences).
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
fn wrap_ymm_turns<T: Elem>(a: &[T], out: &mut [T]) {
    const RAD: bool = false;
    wrap_slices!(lanes::ymm_dq; RAD; a, Angle::Turns, out);
}
kernels!(trig_sse2, wrap_sse2, sse2, "sse2", plain, false);
kernels!(trig_avx512_fma, _, avx512, "avx512f", fused, true);
kernels!(dq trig_avx512dq_fma, _, avx512, avx512, avx512dq, "avx512f,avx512dq", fused, true);
kernels!(dq trig_ymm_fma, _, ymm_fma, ymm_fma, ymm_dq_fma, "avx2,fma,avx512f,avx512vl,avx512dq", fused, true);
kernels!(trig_avx2_fma, _, avx2_fma, "avx2,fma", fused, true);
kernels!(trig_avx2_soft, _, avx2_soft, "avx2", fused, true);
kernels!(trig_sse2_soft, _, sse2_soft, "sse2", fused, true);

/// `$k::<generics.., RAD>(args)` with `RAD` from the runtime `$rad`.
macro_rules! by_rad {
    ($rad:expr, $k:ident::<$($g:ident),*>($($arg:expr),*)) => {
        if $rad {
            $k::<$($g,)* true>($($arg),*)
        } else {
            $k::<$($g,)* false>($($arg),*)
        }
    };
}

/// Whether the 512-bit kernels may take `vreducepd` (the `Avx512` tier
/// proves AVX-512F only; Xeon Phi has no DQ).
fn has_dq() -> bool {
    super::detect_features().contains(super::Feature::Avx512dq)
}

/// sin / cos dispatcher: `F` picks the family, `S` / `C` the outputs (the
/// other may be empty; lengths are checked by the caller).
pub(crate) fn trig_with<T: Elem, const F: bool, const S: bool, const C: bool>(
    tier: Tier,
    a: &[T],
    unit: Angle,
    sin: &mut [T],
    cos: &mut [T],
) {
    let rad = unit == Angle::Radians;
    // SAFETY (each call): the tier came from detection (`Tier` cannot be
    // forged), and the kernel needs no more than the tier's features
    // (`avx512dq` checked on top of `Avx512`).
    match (F, tier.0) {
        (false, TierKind::Avx512) if has_dq() => unsafe {
            by_rad!(rad, trig_avx512dq::<T, S, C>(a, unit, sin, cos))
        },
        (false, TierKind::Avx512) => unsafe {
            by_rad!(rad, trig_avx512::<T, S, C>(a, unit, sin, cos))
        },
        (false, TierKind::Avx512Ymm) => unsafe {
            by_rad!(rad, trig_ymm::<T, S, C>(a, unit, sin, cos))
        },
        (false, TierKind::Avx2Fma | TierKind::Avx2) => unsafe {
            by_rad!(rad, trig_avx2::<T, S, C>(a, unit, sin, cos))
        },
        (false, TierKind::Avx | TierKind::Sse2) => unsafe {
            by_rad!(rad, trig_sse2::<T, S, C>(a, unit, sin, cos))
        },
        (true, TierKind::Avx512) if has_dq() => unsafe {
            by_rad!(rad, trig_avx512dq_fma::<T, S, C>(a, unit, sin, cos))
        },
        (true, TierKind::Avx512) => unsafe {
            by_rad!(rad, trig_avx512_fma::<T, S, C>(a, unit, sin, cos))
        },
        (true, TierKind::Avx512Ymm) => unsafe {
            by_rad!(rad, trig_ymm_fma::<T, S, C>(a, unit, sin, cos))
        },
        (true, TierKind::Avx2Fma) => unsafe {
            by_rad!(rad, trig_avx2_fma::<T, S, C>(a, unit, sin, cos))
        },
        // No FMA unit: the software `fma` (in lanes) keeps the fused bits.
        (true, TierKind::Avx2) => unsafe {
            by_rad!(rad, trig_avx2_soft::<T, S, C>(a, unit, sin, cos))
        },
        (true, TierKind::Avx | TierKind::Sse2) => unsafe {
            by_rad!(rad, trig_sse2_soft::<T, S, C>(a, unit, sin, cos))
        },
        (_, TierKind::Scalar) => scalar::trig_slice::<T, F, S, C>(a, unit, sin, cos),
    }
}

/// `wrap` dispatcher.
pub(crate) fn wrap_with<T: Elem>(tier: Tier, a: &[T], unit: Angle, out: &mut [T]) {
    let rad = unit == Angle::Radians;
    // SAFETY: as in `trig_with`.
    match tier.0 {
        TierKind::Avx512 if has_dq() => unsafe { by_rad!(rad, wrap_avx512dq::<T>(a, unit, out)) },
        TierKind::Avx512 => unsafe { by_rad!(rad, wrap_avx512::<T>(a, unit, out)) },
        TierKind::Avx512Ymm if unit == Angle::Turns => unsafe { wrap_ymm_turns::<T>(a, out) },
        TierKind::Avx512Ymm | TierKind::Avx2Fma | TierKind::Avx2 => unsafe {
            by_rad!(rad, wrap_avx2::<T>(a, unit, out))
        },
        TierKind::Avx | TierKind::Sse2 => unsafe { by_rad!(rad, wrap_sse2::<T>(a, unit, out)) },
        TierKind::Scalar => scalar::wrap_slice(a, unit, out),
    }
}

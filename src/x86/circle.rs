//! x86 bindings for the circle functions (`crate::circle`): the lane ops
//! `trig_eval!` / `wrap_eval!` need on top of the `x86::poly` arithmetic, the
//! kernels (the shared slice loops expanded per tier and family), and the
//! dispatchers behind `x86::reduce::{sin_f64, .., wrap_f32}`.
//!
//! | Kernel | Binding | Serves tiers |
//! |---|---|---|
//! | unfused, AVX-512F | `avx512_f64` (8 lanes) | `Avx512` |
//! | unfused, AVX2 | `avx_f64` (4 lanes) | `Avx2Fma`, `Avx2` |
//! | unfused, SSE2 | `sse2_f64` (2 lanes) | `Avx`, `Sse2` |
//! | fused, AVX-512F | `avx512_f64` with `vfmadd` | `Avx512` |
//! | fused, AVX2 + FMA | `avx_fma_f64` | `Avx2Fma` |
//! | fused, software `fma` | scalar | `Avx2`, `Avx`, `Sse2`, `Scalar` |
//!
//! `f32` slices run the `f64` kernels (converted on load, rounded once on
//! store), so one set of kernels serves both types.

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

    /// 128-bit: masks are full-lane (`select` is `and`/`andnot`/`or`).
    macro_rules! lanes_sse2 {
        ($name:ident, $base:ident) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::$base::*;
                pub(crate) type M = __m128d;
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
            }
        };
    }
    lanes_sse2!(sse2, sse2_f64);

    /// 256-bit: masks are read by their sign bit only (`blendv`, `movemask`).
    macro_rules! lanes_avx2 {
        ($name:ident, $base:ident, $feat:literal) => {
            #[allow(dead_code, reason = "a binding is a complete op set")]
            pub(crate) mod $name {
                use super::*;
                #[allow(unused_imports, reason = "the full op set")]
                pub(crate) use crate::x86::poly::$base::*;
                pub(crate) type M = __m256d;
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
            }
        };
    }
    lanes_avx2!(avx2, avx_f64, "avx2");
    lanes_avx2!(avx2_fma, avx_fma_f64, "avx2,fma");

    /// 512-bit: masks are `__mmask8`.
    #[allow(dead_code, reason = "a binding is a complete op set")]
    pub(crate) mod avx512 {
        use super::*;
        #[allow(unused_imports, reason = "the full op set")]
        pub(crate) use crate::x86::poly::avx512_f64::*;
        pub(crate) type M = __mmask8;
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn abs(v: __m512d) -> __m512d {
            _mm512_abs_pd(v)
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn neg(v: __m512d) -> __m512d {
            _mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(v),
                _mm512_set1_epi64(i64::MIN),
            ))
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn and_sign(v: __m512d) -> __m512d {
            _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(v),
                _mm512_set1_epi64(i64::MIN),
            ))
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn eq(a: __m512d, b: __m512d) -> M {
            _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, b)
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn ge(a: __m512d, b: __m512d) -> M {
            _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, b)
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn lt(a: __m512d, b: __m512d) -> M {
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b)
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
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
        #[target_feature(enable = "avx512f")]
        pub(crate) fn select(m: M, yes: __m512d, no: __m512d) -> __m512d {
            _mm512_mask_blend_pd(m, no, yes)
        }
        #[inline]
        pub(crate) fn any(m: M) -> bool {
            m != 0
        }
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn quad(big: __m512d) -> (M, M) {
            let q = _mm512_castpd_si512(big);
            (
                _mm512_test_epi64_mask(q, _mm512_set1_epi64(1)),
                _mm512_test_epi64_mask(q, _mm512_set1_epi64(2)),
            )
        }
    }
}

// TODO(avx512dq): the exact-remainder step of the unit reduction and of
// `wrap` (`unit_rem!` in `circle/units.rs`) could use `vreducepd` for turns
// and half turns; that needs `Feature::Avx512dq` detection and a separate
// kernel here, and only if it gives the same bits (see the note there).

/// Kernel `$name` over binding `lanes::$l` with `#[target_feature($feat)]`.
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
    (@wrap _, $l:ident, $feat:literal) => {};
    (@wrap $wrap:ident, $l:ident, $feat:literal) => {
        #[target_feature(enable = $feat)]
        fn $wrap<T: Elem, const RAD: bool>(a: &[T], unit: Angle, out: &mut [T]) {
            wrap_slices!(lanes::$l; RAD; a, unit, out);
        }
    };
}
kernels!(trig_avx512, wrap_avx512, avx512, "avx512f", plain, false);
kernels!(trig_avx2, wrap_avx2, avx2, "avx2", plain, false);
kernels!(trig_sse2, wrap_sse2, sse2, "sse2", plain, false);
kernels!(trig_avx512_fma, _, avx512, "avx512f", fused, true);
kernels!(trig_avx2_fma, _, avx2_fma, "avx2,fma", fused, true);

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
    // forged), and the kernel needs no more than the tier's features.
    match (F, tier.0) {
        (false, TierKind::Avx512) => unsafe {
            if rad {
                trig_avx512::<T, S, C, true>(a, unit, sin, cos)
            } else {
                trig_avx512::<T, S, C, false>(a, unit, sin, cos)
            }
        },
        (false, TierKind::Avx2Fma | TierKind::Avx2) => unsafe {
            if rad {
                trig_avx2::<T, S, C, true>(a, unit, sin, cos)
            } else {
                trig_avx2::<T, S, C, false>(a, unit, sin, cos)
            }
        },
        (false, TierKind::Avx | TierKind::Sse2) => unsafe {
            if rad {
                trig_sse2::<T, S, C, true>(a, unit, sin, cos)
            } else {
                trig_sse2::<T, S, C, false>(a, unit, sin, cos)
            }
        },
        (true, TierKind::Avx512) => unsafe {
            if rad {
                trig_avx512_fma::<T, S, C, true>(a, unit, sin, cos)
            } else {
                trig_avx512_fma::<T, S, C, false>(a, unit, sin, cos)
            }
        },
        (true, TierKind::Avx2Fma) => unsafe {
            if rad {
                trig_avx2_fma::<T, S, C, true>(a, unit, sin, cos)
            } else {
                trig_avx2_fma::<T, S, C, false>(a, unit, sin, cos)
            }
        },
        // No FMA unit: the software `fma` keeps the fused family's bits.
        _ => scalar::trig_slice::<T, F, S, C>(a, unit, sin, cos),
    }
}

/// `wrap` dispatcher.
pub(crate) fn wrap_with<T: Elem>(tier: Tier, a: &[T], unit: Angle, out: &mut [T]) {
    let rad = unit == Angle::Radians;
    // SAFETY: as in `trig_with`.
    match tier.0 {
        TierKind::Avx512 => unsafe {
            if rad {
                wrap_avx512::<T, true>(a, unit, out)
            } else {
                wrap_avx512::<T, false>(a, unit, out)
            }
        },
        TierKind::Avx2Fma | TierKind::Avx2 => unsafe {
            if rad {
                wrap_avx2::<T, true>(a, unit, out)
            } else {
                wrap_avx2::<T, false>(a, unit, out)
            }
        },
        TierKind::Avx | TierKind::Sse2 => unsafe {
            if rad {
                wrap_sse2::<T, true>(a, unit, out)
            } else {
                wrap_sse2::<T, false>(a, unit, out)
            }
        },
        TierKind::Scalar => scalar::wrap_slice(a, unit, out),
    }
}

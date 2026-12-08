//! The software `fma` in SSE2 and AVX2 lanes (see `crate::poly::softfma`):
//! the `fma` of the `x86::poly` bindings `sse2_*_soft` and `avx2_*_soft`,
//! which serve the `fused` families on the tiers without an FMA unit
//! (`Sse2`, `Avx`, `Avx2`). Bit-identical to the scalar software `fma` and
//! to `mul_add`.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::poly::softfma::{fma_lanes, soft_fma_f32_wide, soft_fma_f64};

/// The ops `soft_fma_f64!` needs, on `__m128d` (masks are full lanes).
#[allow(dead_code, reason = "a binding is a complete op set")]
mod sse2 {
    use super::*;
    pub(crate) use crate::x86::poly::sse2_f64::*;
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn abs(v: __m128d) -> __m128d {
        _mm_andnot_pd(_mm_set1_pd(-0.0), v)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn min(a: __m128d, b: __m128d) -> __m128d {
        _mm_min_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn max(a: __m128d, b: __m128d) -> __m128d {
        _mm_max_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn eq(a: __m128d, b: __m128d) -> __m128d {
        _mm_cmpeq_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn lt(a: __m128d, b: __m128d) -> __m128d {
        _mm_cmplt_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn gt(a: __m128d, b: __m128d) -> __m128d {
        _mm_cmpgt_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn le(a: __m128d, b: __m128d) -> __m128d {
        _mm_cmple_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn ge(a: __m128d, b: __m128d) -> __m128d {
        _mm_cmpge_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn and(a: __m128d, b: __m128d) -> __m128d {
        _mm_and_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn or(a: __m128d, b: __m128d) -> __m128d {
        _mm_or_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn xor(a: __m128d, b: __m128d) -> __m128d {
        _mm_xor_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn andnot(a: __m128d, b: __m128d) -> __m128d {
        _mm_andnot_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn select(m: __m128d, yes: __m128d, no: __m128d) -> __m128d {
        _mm_or_pd(_mm_and_pd(m, yes), _mm_andnot_pd(m, no))
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn all(m: __m128d) -> bool {
        _mm_movemask_pd(m) == 0b11
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn iadd(a: __m128d, b: __m128d) -> __m128d {
        _mm_castsi128_pd(_mm_add_epi64(_mm_castpd_si128(a), _mm_castpd_si128(b)))
    }
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) fn isub(a: __m128d, b: __m128d) -> __m128d {
        _mm_castsi128_pd(_mm_sub_epi64(_mm_castpd_si128(a), _mm_castpd_si128(b)))
    }
    #[target_feature(enable = "sse2")]
    pub(crate) fn fallback(a: __m128d, b: __m128d, c: __m128d) -> __m128d {
        load(&fma_lanes(store(a), store(b), store(c)))
    }
}

/// The ops `soft_fma_f64!` needs, on `__m256d` (AVX2 for the integer lanes).
#[allow(dead_code, reason = "a binding is a complete op set")]
mod avx2 {
    use super::*;
    pub(crate) use crate::x86::poly::avx_f64::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn abs(v: __m256d) -> __m256d {
        _mm256_andnot_pd(_mm256_set1_pd(-0.0), v)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn min(a: __m256d, b: __m256d) -> __m256d {
        _mm256_min_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn max(a: __m256d, b: __m256d) -> __m256d {
        _mm256_max_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn eq(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn lt(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_LT_OQ>(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn gt(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_GT_OQ>(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn le(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_LE_OQ>(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn ge(a: __m256d, b: __m256d) -> __m256d {
        _mm256_cmp_pd::<_CMP_GE_OQ>(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn and(a: __m256d, b: __m256d) -> __m256d {
        _mm256_and_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn or(a: __m256d, b: __m256d) -> __m256d {
        _mm256_or_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn xor(a: __m256d, b: __m256d) -> __m256d {
        _mm256_xor_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn andnot(a: __m256d, b: __m256d) -> __m256d {
        _mm256_andnot_pd(a, b)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn select(m: __m256d, yes: __m256d, no: __m256d) -> __m256d {
        _mm256_blendv_pd(no, yes, m)
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn all(m: __m256d) -> bool {
        _mm256_movemask_pd(m) == 0b1111
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn iadd(a: __m256d, b: __m256d) -> __m256d {
        _mm256_castsi256_pd(_mm256_add_epi64(
            _mm256_castpd_si256(a),
            _mm256_castpd_si256(b),
        ))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn isub(a: __m256d, b: __m256d) -> __m256d {
        _mm256_castsi256_pd(_mm256_sub_epi64(
            _mm256_castpd_si256(a),
            _mm256_castpd_si256(b),
        ))
    }
    #[target_feature(enable = "avx2")]
    pub(crate) fn fallback(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
        load(&fma_lanes(store(a), store(b), store(c)))
    }
}

/// `fma(a, b, c)` in two `f64` lanes, correctly rounded.
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn sse2_fma_f64(a: __m128d, b: __m128d, c: __m128d) -> __m128d {
    soft_fma_f64!(sse2; sse2::fallback; a, b, c)
}

/// `fma(a, b, c)` in four `f32` lanes (two `f64` halves), correctly rounded.
#[inline]
#[target_feature(enable = "sse2")]
pub(crate) fn sse2_fma_f32(a: __m128, b: __m128, c: __m128) -> __m128 {
    let rl = soft_fma_f32_wide!(sse2; _mm_cvtps_pd(a), _mm_cvtps_pd(b), _mm_cvtps_pd(c));
    let (a, b, c) = (
        _mm_movehl_ps(a, a),
        _mm_movehl_ps(b, b),
        _mm_movehl_ps(c, c),
    );
    let rh = soft_fma_f32_wide!(sse2; _mm_cvtps_pd(a), _mm_cvtps_pd(b), _mm_cvtps_pd(c));
    _mm_movelh_ps(_mm_cvtpd_ps(rl), _mm_cvtpd_ps(rh))
}

/// `fma(a, b, c)` in four `f64` lanes, correctly rounded.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn avx2_fma_f64(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
    soft_fma_f64!(avx2; avx2::fallback; a, b, c)
}

#[inline]
#[target_feature(enable = "avx2")]
fn lo(v: __m256) -> __m256d {
    _mm256_cvtps_pd(_mm256_castps256_ps128(v))
}
#[inline]
#[target_feature(enable = "avx2")]
fn hi(v: __m256) -> __m256d {
    _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))
}

/// `fma(a, b, c)` in eight `f32` lanes (two `f64` halves), correctly rounded.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn avx2_fma_f32(a: __m256, b: __m256, c: __m256) -> __m256 {
    let rl = soft_fma_f32_wide!(avx2; lo(a), lo(b), lo(c));
    let rh = soft_fma_f32_wide!(avx2; hi(a), hi(b), hi(c));
    _mm256_set_m128(_mm256_cvtpd_ps(rh), _mm256_cvtpd_ps(rl))
}

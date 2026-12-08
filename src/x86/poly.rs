//! x86 bindings for [`crate::poly::poly!`]: one module per vector type and
//! feature level. AVX2 adds no float operations over AVX, so AVX2 kernels use
//! the `avx_*` bindings; 128-bit FMA (`vfmadd*ps xmm`) has no binding yet.
//!
//! | Module | Vector | Features | `fused` |
//! |---|---|---|---|
//! | `sse2_f32` / `sse2_f64` | `__m128` / `__m128d` | `sse2` | no |
//! | `avx_f32` / `avx_f64` | `__m256` / `__m256d` | `avx` | no |
//! | `avx_fma_f32` / `avx_fma_f64` | `__m256` / `__m256d` | `avx,fma` | `vfmadd` |
//! | `avx512_f32` / `avx512_f64` | `__m512` / `__m512d` | `avx512f` | `vfmadd` |
//! | `sse2_f32_soft` / `sse2_f64_soft` | `__m128` / `__m128d` | `sse2` | software, in lanes |
//! | `avx2_f32_soft` / `avx2_f64_soft` | `__m256` / `__m256d` | `avx2` | software, in lanes |

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(test)]
use super::{Feature, detect_features};

crate::poly::poly_binding! {
    mod sse2_f32: __m128, f32, 4, "sse2";
    splat = _mm_set1_ps, add = _mm_add_ps, sub = _mm_sub_ps, mul = _mm_mul_ps,
    load = |p| _mm_loadu_ps(p), store = |p, v| _mm_storeu_ps(p, v),
    available = detect_features().contains(Feature::Sse2),
}
crate::poly::poly_binding! {
    mod sse2_f64: __m128d, f64, 2, "sse2";
    splat = _mm_set1_pd, add = _mm_add_pd, sub = _mm_sub_pd, mul = _mm_mul_pd,
    load = |p| _mm_loadu_pd(p), store = |p, v| _mm_storeu_pd(p, v),
    available = detect_features().contains(Feature::Sse2),
}
crate::poly::poly_binding! {
    mod avx_f32: __m256, f32, 8, "avx";
    splat = _mm256_set1_ps, add = _mm256_add_ps, sub = _mm256_sub_ps, mul = _mm256_mul_ps,
    load = |p| _mm256_loadu_ps(p), store = |p, v| _mm256_storeu_ps(p, v),
    available = detect_features().contains(Feature::Avx),
}
crate::poly::poly_binding! {
    mod avx_f64: __m256d, f64, 4, "avx";
    splat = _mm256_set1_pd, add = _mm256_add_pd, sub = _mm256_sub_pd, mul = _mm256_mul_pd,
    load = |p| _mm256_loadu_pd(p), store = |p, v| _mm256_storeu_pd(p, v),
    available = detect_features().contains(Feature::Avx),
}
crate::poly::poly_binding! {
    mod avx_fma_f32: __m256, f32, 8, "avx,fma";
    splat = _mm256_set1_ps, add = _mm256_add_ps, sub = _mm256_sub_ps, mul = _mm256_mul_ps,
    load = |p| _mm256_loadu_ps(p), store = |p, v| _mm256_storeu_ps(p, v),
    available = detect_features().contains(Feature::Avx) && detect_features().contains(Feature::Fma),
    fma = |a, b, c| _mm256_fmadd_ps(a, b, c),
}
crate::poly::poly_binding! {
    mod avx_fma_f64: __m256d, f64, 4, "avx,fma";
    splat = _mm256_set1_pd, add = _mm256_add_pd, sub = _mm256_sub_pd, mul = _mm256_mul_pd,
    load = |p| _mm256_loadu_pd(p), store = |p, v| _mm256_storeu_pd(p, v),
    available = detect_features().contains(Feature::Avx) && detect_features().contains(Feature::Fma),
    fma = |a, b, c| _mm256_fmadd_pd(a, b, c),
}
crate::poly::poly_binding! {
    mod avx512_f32: __m512, f32, 16, "avx512f";
    splat = _mm512_set1_ps, add = _mm512_add_ps, sub = _mm512_sub_ps, mul = _mm512_mul_ps,
    load = |p| _mm512_loadu_ps(p), store = |p, v| _mm512_storeu_ps(p, v),
    available = detect_features().contains(Feature::Avx512f),
    fma = |a, b, c| _mm512_fmadd_ps(a, b, c),
}
crate::poly::poly_binding! {
    mod avx512_f64: __m512d, f64, 8, "avx512f";
    splat = _mm512_set1_pd, add = _mm512_add_pd, sub = _mm512_sub_pd, mul = _mm512_mul_pd,
    load = |p| _mm512_loadu_pd(p), store = |p, v| _mm512_storeu_pd(p, v),
    available = detect_features().contains(Feature::Avx512f),
    fma = |a, b, c| _mm512_fmadd_pd(a, b, c),
}

crate::poly::poly_binding! {
    /// `sse2_f32` with the software `fma` in lanes (`x86::softfma`).
    mod sse2_f32_soft: __m128, f32, 4, "sse2";
    splat = _mm_set1_ps, add = _mm_add_ps, sub = _mm_sub_ps, mul = _mm_mul_ps,
    load = |p| _mm_loadu_ps(p), store = |p, v| _mm_storeu_ps(p, v),
    available = detect_features().contains(Feature::Sse2),
    fma = |a, b, c| crate::x86::softfma::sse2_fma_f32(a, b, c),
}
crate::poly::poly_binding! {
    /// `sse2_f64` with the software `fma` in lanes (`x86::softfma`).
    mod sse2_f64_soft: __m128d, f64, 2, "sse2";
    splat = _mm_set1_pd, add = _mm_add_pd, sub = _mm_sub_pd, mul = _mm_mul_pd,
    load = |p| _mm_loadu_pd(p), store = |p, v| _mm_storeu_pd(p, v),
    available = detect_features().contains(Feature::Sse2),
    fma = |a, b, c| crate::x86::softfma::sse2_fma_f64(a, b, c),
}
crate::poly::poly_binding! {
    /// `avx_f32` with the software `fma` in lanes (needs AVX2).
    mod avx2_f32_soft: __m256, f32, 8, "avx2";
    splat = _mm256_set1_ps, add = _mm256_add_ps, sub = _mm256_sub_ps, mul = _mm256_mul_ps,
    load = |p| _mm256_loadu_ps(p), store = |p, v| _mm256_storeu_ps(p, v),
    available = detect_features().contains(Feature::Avx2),
    fma = |a, b, c| crate::x86::softfma::avx2_fma_f32(a, b, c),
}
crate::poly::poly_binding! {
    /// `avx_f64` with the software `fma` in lanes (needs AVX2).
    mod avx2_f64_soft: __m256d, f64, 4, "avx2";
    splat = _mm256_set1_pd, add = _mm256_add_pd, sub = _mm256_sub_pd, mul = _mm256_mul_pd,
    load = |p| _mm256_loadu_pd(p), store = |p, v| _mm256_storeu_pd(p, v),
    available = detect_features().contains(Feature::Avx2),
    fma = |a, b, c| crate::x86::softfma::avx2_fma_f64(a, b, c),
}

#[cfg(test)]
#[path = "test/poly.rs"]
mod tests;

//! WebAssembly bindings for [`crate::poly::poly!`]: simd128 `f32x4` and
//! `f64x2`. No hardware `fused`: relaxed-simd's `f32x4_relaxed_madd` may or
//! may not fuse (the engine chooses), so it is not an FMA; the `_soft`
//! bindings carry the software `fma` in lanes (`wasm::softfma`) instead.
//!
//! Same gate as `wasm::ops`: `wasm32` with `wasm-simd` (default) or `+simd128`.

use core::arch::wasm32::*;

crate::poly::poly_binding! {
    mod simd128_f32: v128, f32, 4, "simd128";
    splat = f32x4_splat, add = f32x4_add, sub = f32x4_sub, mul = f32x4_mul,
    load = |p| v128_load(p.cast::<v128>()), store = |p, v| v128_store(p.cast::<v128>(), v),
    available = crate::wasm::is_simd128_enabled(),
}
crate::poly::poly_binding! {
    mod simd128_f64: v128, f64, 2, "simd128";
    splat = f64x2_splat, add = f64x2_add, sub = f64x2_sub, mul = f64x2_mul,
    load = |p| v128_load(p.cast::<v128>()), store = |p, v| v128_store(p.cast::<v128>(), v),
    available = crate::wasm::is_simd128_enabled(),
}

crate::poly::poly_binding! {
    /// `simd128_f32` with the software `fma` in lanes.
    mod simd128_f32_soft: v128, f32, 4, "simd128";
    splat = f32x4_splat, add = f32x4_add, sub = f32x4_sub, mul = f32x4_mul,
    load = |p| v128_load(p.cast::<v128>()), store = |p, v| v128_store(p.cast::<v128>(), v),
    available = crate::wasm::is_simd128_enabled(),
    fma = |a, b, c| crate::wasm::softfma::fma_f32(a, b, c),
}
crate::poly::poly_binding! {
    /// `simd128_f64` with the software `fma` in lanes.
    mod simd128_f64_soft: v128, f64, 2, "simd128";
    splat = f64x2_splat, add = f64x2_add, sub = f64x2_sub, mul = f64x2_mul,
    load = |p| v128_load(p.cast::<v128>()), store = |p, v| v128_store(p.cast::<v128>(), v),
    available = crate::wasm::is_simd128_enabled(),
    fma = |a, b, c| crate::wasm::softfma::fma_f64(a, b, c),
}

#[cfg(test)]
#[path = "test/poly.rs"]
mod tests;

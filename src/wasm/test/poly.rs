use crate::poly::tests::check_binding;

#[test]
fn simd128_bindings_match_scalar() {
    check_binding!(crate::wasm::poly::simd128_f32);
    check_binding!(crate::wasm::poly::simd128_f64);
}

#[test]
fn simd128_soft_fma_bindings_match_scalar_and_std_fma() {
    check_binding!(crate::wasm::poly::simd128_f32_soft, fused);
    check_binding!(crate::wasm::poly::simd128_f64_soft, fused);
}

#[test]
fn simd128_soft_fma_lanes_match_std_on_the_edge_cases() {
    use crate::poly::fma::tests::{check_simd_f32, check_simd_f64};
    use crate::wasm::poly::{simd128_f32_soft, simd128_f64_soft};
    // The engine runs simd128 (see `wasm::test`); the flag only gates
    // detection, and wasm `target_feature` functions are safe to call.
    check_simd_f64::<2>(|a, b, c| {
        use simd128_f64_soft as v;
        v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
    });
    check_simd_f32::<4>(|a, b, c| {
        use simd128_f32_soft as v;
        v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
    });
}

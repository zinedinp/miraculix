use crate::poly::tests::check_binding;

#[test]
fn simd128_bindings_match_scalar() {
    check_binding!(crate::wasm::poly::simd128_f32);
    check_binding!(crate::wasm::poly::simd128_f64);
}

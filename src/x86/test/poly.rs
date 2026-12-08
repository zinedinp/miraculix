use crate::poly::tests::check_binding;

#[test]
fn sse2_bindings_match_scalar() {
    check_binding!(crate::x86::poly::sse2_f32);
    check_binding!(crate::x86::poly::sse2_f64);
}

#[test]
fn avx_bindings_match_scalar() {
    check_binding!(crate::x86::poly::avx_f32);
    check_binding!(crate::x86::poly::avx_f64);
}

#[test]
fn avx_fma_bindings_match_scalar_and_std_fma() {
    check_binding!(crate::x86::poly::avx_fma_f32, fused);
    check_binding!(crate::x86::poly::avx_fma_f64, fused);
}

#[test]
fn avx512_bindings_match_scalar_and_std_fma() {
    check_binding!(crate::x86::poly::avx512_f32, fused);
    check_binding!(crate::x86::poly::avx512_f64, fused);
}

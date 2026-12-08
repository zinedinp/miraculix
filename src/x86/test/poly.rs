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

#[test]
fn soft_fma_bindings_match_scalar_and_std_fma() {
    check_binding!(crate::x86::poly::sse2_f32_soft, fused);
    check_binding!(crate::x86::poly::sse2_f64_soft, fused);
    check_binding!(crate::x86::poly::avx2_f32_soft, fused);
    check_binding!(crate::x86::poly::avx2_f64_soft, fused);
}

#[test]
fn soft_fma_lanes_match_std_on_the_edge_cases() {
    use crate::poly::fma::tests::{check_simd_f32, check_simd_f64};
    use crate::x86::poly::{avx2_f32_soft, avx2_f64_soft, sse2_f32_soft, sse2_f64_soft};
    // SAFETY (each block): the binding's features were detected.
    if sse2_f64_soft::available() {
        check_simd_f64::<2>(|a, b, c| unsafe {
            use sse2_f64_soft as v;
            v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
        });
        check_simd_f32::<4>(|a, b, c| unsafe {
            use sse2_f32_soft as v;
            v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
        });
    }
    if avx2_f64_soft::available() {
        check_simd_f64::<4>(|a, b, c| unsafe {
            use avx2_f64_soft as v;
            v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
        });
        check_simd_f32::<8>(|a, b, c| unsafe {
            use avx2_f32_soft as v;
            v::store(v::fma(v::load(&a), v::load(&b), v::load(&c)))
        });
    }
}

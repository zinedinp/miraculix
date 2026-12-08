use crate::poly::tests::check_binding;

#[test]
fn neon_bindings_match_scalar_and_std_fma() {
    check_binding!(crate::aarch64::poly::neon_f32, fused);
    check_binding!(crate::aarch64::poly::neon_f64, fused);
}

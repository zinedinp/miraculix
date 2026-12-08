use crate::poly::tests::check_binding;

// Inputs and coefficients are in (-2, 2), so nothing is subnormal and the
// flush-to-zero of ARMv7 Neon does not show.
#[test]
fn neon_bindings_match_scalar() {
    check_binding!(crate::aarch32::poly::neon_f32);
    check_binding!(crate::aarch32::poly::neon_vfp4_f32, fused);
}

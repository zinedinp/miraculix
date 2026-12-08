use crate::poly::tests::check_binding;

#[test]
fn altivec_binding_matches_scalar_and_std_fma() {
    check_binding!(crate::powerpc::poly::altivec_f32, fused);
}

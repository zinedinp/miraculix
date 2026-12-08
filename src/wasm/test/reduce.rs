//! The circle and calculus kernels on simd128 against the portable path.

use super::*;
use std::vec::Vec;

/// `None` (scalar) and simd128. The token is taken with the flag switched
/// on for the moment (the test engine runs simd128), then the flag goes
/// back, so other tests see the default.
fn tiers() -> Vec<Option<Simd128>> {
    let was = crate::wasm::is_simd128_enabled();
    crate::wasm::enable_simd128();
    let t = Simd128::detect();
    if !was {
        crate::wasm::disable_simd128();
    }
    assert!(t.is_some());
    std::vec![None, t]
}

crate::circle::test_arch::circle_arch_tests!(tiers());

crate::calculus::test_arch::calculus_arch_tests!(tiers());

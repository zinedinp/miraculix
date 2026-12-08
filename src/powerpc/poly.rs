//! PowerPC binding for [`crate::poly::poly!`]: AltiVec `f32x4`
//! (`altivec_f32`), with `fused` (`vmaddfp`, one rounding). `core::arch`
//! exposes no `f64` vector arithmetic for PowerPC (`vector_double` has only
//! permutes), so `f64` polynomials use the scalar `crate::poly::f64s`.
//!
//! Same gate as `ops::altivec`: `nightly-altivec` on `powerpc64` (the
//! intrinsics are unstable). Without VSX, AltiVec float arithmetic follows
//! the VSCR `NJ` bit: with `NJ = 1` it flushes subnormals, so bit equality
//! with the scalar forms holds only for normal values. Everything else in
//! `powerpc` is stable `asm!`, which cannot keep vector values in Rust
//! variables between statements, so it has no binding.

use core::arch::powerpc64::{
    vec_add, vec_madd, vec_mul, vec_splats, vec_sub, vec_xl, vec_xst, vector_float,
};

#[cfg(test)]
use super::ops::altivec::Altivec;

crate::poly::poly_binding! {
    mod altivec_f32: vector_float, f32, 4, "altivec";
    splat = vec_splats, add = vec_add, sub = vec_sub, mul = vec_mul,
    load = |p| vec_xl(0, p), store = |p, v| vec_xst(v, 0, p),
    available = Altivec::detect().is_some(),
    fma = |a, b, c| vec_madd(a, b, c),
}

#[cfg(test)]
#[path = "test/poly.rs"]
mod tests;

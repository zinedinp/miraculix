//! LoongArch and [`crate::poly::poly!`]: scalar only (`crate::poly::f32s` /
//! `f64s`). The LSX / LASX intrinsics in `core::arch::loongarch64` are
//! unstable (`stdarch_loongarch`), this crate has no nightly gate or tokens
//! for LoongArch vector code yet, and `asm!` has no vector register class
//! there.

#[allow(
    unused_imports,
    reason = "the scalar bindings, re-exported for LoongArch code"
)]
pub(crate) use crate::poly::{f32s, f64s};

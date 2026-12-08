//! LoongArch and [`crate::poly::poly!`]: scalar only (`crate::poly::f32s` /
//! `f64s`). The LSX / LASX intrinsics in `core::arch::loongarch64` are
//! unstable (`stdarch_loongarch`), this crate has no nightly gate or tokens
//! for LoongArch vector code yet, and `asm!` has no vector register class
//! there.
//!
//! TODO(lsx): `crate::circle` and `crate::calculus` run their portable scalar
//! path on LoongArch (no `loongarch::reduce` with `_with` forms). LSX has
//! `f64x2` / `f32x4` arithmetic and `vfmadd` (a true FMA), so both families
//! would vectorize like SSE2 (`x86::circle`, `x86::calculus`) once the
//! intrinsics are stable or behind a nightly gate with an `Lsx` token: a
//! binding here, the circle lane ops, `shift_up` (`vshuf4i` / `vpermi`) for
//! the cumulative scan, and dispatchers. LASX the same at 256 bits.

#[allow(
    unused_imports,
    reason = "the scalar bindings, re-exported for LoongArch code"
)]
pub(crate) use crate::poly::{f32s, f64s};

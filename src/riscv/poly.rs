//! RISC-V and [`crate::poly::poly!`]: scalar only (`crate::poly::f32s` /
//! `f64s`). `core::arch::riscv64` has no stable vector intrinsics, and the
//! RVV kernels are `asm!` blocks, which cannot keep a vector register in a
//! Rust variable from one statement to the next, so a binding has no vector
//! type to map to. `Rvv::exp_f32` keeps its own Horner loop in `asm!`.

#[allow(
    unused_imports,
    reason = "the scalar bindings, re-exported for RISC-V code"
)]
pub(crate) use crate::poly::{f32s, f64s};

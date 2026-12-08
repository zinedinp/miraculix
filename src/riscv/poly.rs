//! RISC-V and [`crate::poly::poly!`]: scalar only (`crate::poly::f32s` /
//! `f64s`). `core::arch::riscv64` has no stable vector intrinsics, and the
//! RVV kernels are `asm!` blocks, which cannot keep a vector register in a
//! Rust variable from one statement to the next, so a binding has no vector
//! type to map to. `Rvv::exp_f32` keeps its own Horner loop in `asm!`.
//!
//! TODO(rvv): `crate::circle` and `crate::calculus` run their portable scalar
//! path on RISC-V (no `riscv::reduce` with `_with` forms). A vector tier needs
//! a binding here (`splat`/`add`/`sub`/`mul`/`load`/`store`, `fma` for the
//! fused family: RVV `vfmacc` is a true FMA) plus the circle lane ops (masks,
//! `select`, `quad`) and `shift_up` for the cumulative scan, which needs
//! RVV intrinsics in `core::arch` (or vector values that survive between
//! `asm!` blocks). `vsetvli` would also have to pin a fixed lane count so the
//! 16-lane sum order stays the same as on the other arches.

#[allow(
    unused_imports,
    reason = "the scalar bindings, re-exported for RISC-V code"
)]
pub(crate) use crate::poly::{f32s, f64s};

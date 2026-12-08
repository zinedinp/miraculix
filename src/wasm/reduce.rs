//! Slice math on simd128 with a fixed operation order: `sin` / `cos` /
//! `wrap` in five angle units (see `crate::circle`) and the calculus
//! kernels (see `crate::calculus`), each with a `_with(tier, ..)` form that
//! takes `Option<Simd128>` (`None`: the portable scalar path).
//!
//! The plain forms run the same IEEE operations as on every other target, so
//! they give the same bits; the `_fma` forms use the software `fma` in lanes
//! (wasm has no FMA instruction) and give the bits of a hardware FMA. The
//! default tier is [`Simd128::detect`]: simd128 compiled in, or switched on
//! with [`enable_simd128`](super::enable_simd128).

use super::ops::simd128::Simd128;

fn hw() -> Option<Simd128> {
    Simd128::detect()
}

// `sin_f64`, ..., `wrap_f32_with`: written by `circle_api!` from the kernels
// in `wasm/circle.rs`.
use super::circle::{trig_with, wrap_with};
crate::circle::slices::circle_api!(
    tier = Option<Simd128>,
    best = hw(),
    trig = trig_with,
    wrap = wrap_with,
    fused_tiers = "software `fma` in simd128 lanes"
);

// `poly_eval_f64`, ..., `cumulative_trapezoid_f32_with`: written by
// `calculus_api!` from the kernels in `wasm/calculus.rs`.
use super::calculus::{cumulative_with, poly_with_f32, poly_with_f64, sums_with};
crate::calculus::slices::calculus_api!(
    tier = Option<Simd128>,
    best = hw(),
    poly64 = poly_with_f64,
    poly32 = poly_with_f32,
    sums = sums_with,
    cumulative = cumulative_with,
    fused_tiers = "software `fma` in simd128 lanes"
);

#[cfg(test)]
#[path = "test/reduce.rs"]
mod tests;

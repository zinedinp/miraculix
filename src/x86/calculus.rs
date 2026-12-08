//! x86 kernels for `crate::calculus`: polynomial values on slices (`f32` and
//! `f64` lanes, unfused and fused) and the 16-lane integration sums, with
//! their dispatchers behind `x86::reduce::{poly_eval_f64, .., simpson_f32}`.
//!
//! | Kernel | Tiers |
//! |---|---|
//! | AVX-512F (`vfmadd` for fused) | `Avx512` |
//! | AVX + FMA, fused | `Avx2Fma` |
//! | AVX, unfused | `Avx2Fma`, `Avx2`, `Avx` |
//! | SSE2, unfused | `Sse2` |
//! | scalar (software `fma` for fused) | `Scalar`; fused also on `Avx2`, `Avx`, `Sse2` |

use super::reduce::{Tier, TierKind};
use crate::calculus::integrate::{Sums, lane_sums, sums_scalar};
use crate::calculus::slices::poly_slices;
use crate::lanes::Elem;

/// Polynomial kernels and dispatcher for one element type.
macro_rules! poly_kernels {
    ($with:ident, $t:ty, $sse2:ident, $avx:ident, $avx_fma:ident, $avx512:ident, $s:ident, $sf:ident) => {
        pub(crate) fn $with<const F: bool, const D: bool>(
            tier: Tier,
            c: &[$t],
            x: &[$t],
            p: &mut [$t],
            d: &mut [$t],
        ) {
            #[target_feature(enable = "avx512f")]
            fn k512<const F: bool, const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                if F {
                    poly_slices!(crate::x86::poly::$avx512; fused, D; c, x, p, d);
                } else {
                    poly_slices!(crate::x86::poly::$avx512; plain, D; c, x, p, d);
                }
            }
            #[target_feature(enable = "avx,fma")]
            fn k256f<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$avx_fma; fused, D; c, x, p, d);
            }
            #[target_feature(enable = "avx")]
            fn k256<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$avx; plain, D; c, x, p, d);
            }
            #[target_feature(enable = "sse2")]
            fn k128<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$sse2; plain, D; c, x, p, d);
            }
            // SAFETY (each call): the tier came from detection and the kernel
            // needs no more than its features.
            match (F, tier.0) {
                (_, TierKind::Avx512) => unsafe { k512::<F, D>(c, x, p, d) },
                (true, TierKind::Avx2Fma) => unsafe { k256f::<D>(c, x, p, d) },
                (false, TierKind::Avx2Fma | TierKind::Avx2 | TierKind::Avx) => unsafe { k256::<D>(c, x, p, d) },
                (false, TierKind::Sse2) => unsafe { k128::<D>(c, x, p, d) },
                // Scalar, or fused without an FMA unit: the software `fma`.
                (true, _) => poly_slices!(crate::poly::$sf; fused, D; c, x, p, d),
                (false, TierKind::Scalar) => poly_slices!(crate::poly::$s; plain, D; c, x, p, d),
            }
        }
    };
}
poly_kernels!(
    poly_with_f64,
    f64,
    sse2_f64,
    avx_f64,
    avx_fma_f64,
    avx512_f64,
    f64s,
    f64s_fma
);
poly_kernels!(
    poly_with_f32,
    f32,
    sse2_f32,
    avx_f32,
    avx_fma_f32,
    avx512_f32,
    f32s,
    f32s_fma
);

/// The 16-lane sums of `crate::calculus::integrate` (`f64` lanes; `f32`
/// samples widened on load).
pub(crate) fn sums_with<T: Elem, const COMP: bool>(tier: Tier, a: &[T]) -> Sums {
    #[target_feature(enable = "avx512f")]
    fn s512<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
        lane_sums!(crate::x86::poly::avx512_f64; COMP; a)
    }
    #[target_feature(enable = "avx")]
    fn s256<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
        lane_sums!(crate::x86::poly::avx_f64; COMP; a)
    }
    #[target_feature(enable = "sse2")]
    fn s128<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
        lane_sums!(crate::x86::poly::sse2_f64; COMP; a)
    }
    // SAFETY: as above.
    match tier.0 {
        TierKind::Avx512 => unsafe { s512::<T, COMP>(a) },
        TierKind::Avx2Fma | TierKind::Avx2 | TierKind::Avx => unsafe { s256::<T, COMP>(a) },
        TierKind::Sse2 => unsafe { s128::<T, COMP>(a) },
        TierKind::Scalar => sums_scalar::<T, COMP>(a),
    }
}

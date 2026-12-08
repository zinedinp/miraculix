//! x86 kernels for `crate::calculus`: polynomial values on slices (`f32` and
//! `f64` lanes, unfused and fused) and the 16-lane integration sums, with
//! their dispatchers behind `x86::reduce::{poly_eval_f64, .., simpson_f32}`.
//!
//! | Kernel | Tiers |
//! |---|---|
//! | AVX-512F (`vfmadd` for fused) | `Avx512` |
//! | AVX (+ FMA for fused) polynomials and the `f64` cumulative scan (`valignq`), built with AVX-512VL + DQ | `Avx512Ymm` |
//! | AVX + FMA, fused | `Avx2Fma` |
//! | AVX, unfused | `Avx2Fma`, `Avx2`, `Avx` |
//! | AVX sums, `f32` cumulative scan | `Avx512Ymm` too |
//! | SSE2, unfused | `Sse2` |
//! | AVX2, fused with the software `fma` in lanes (`x86::softfma`) | `Avx2` |
//! | SSE2, fused with the software `fma` in lanes | `Avx`, `Sse2` |
//! | scalar (software `fma` for fused) | `Scalar` |

use super::reduce::{Tier, TierKind};
use crate::calculus::integrate::{
    Sums, cumulative_scalar, cumulative_scan, lane_sums, sums_scalar,
};
use crate::calculus::slices::poly_slices;
use crate::lanes::Elem;

/// The masked tail of the polynomial kernels (`poly_slices!` `tail = ..`):
/// elements `i..i + n`, `n < LANES` or `n == LANES`. `f64` and `f32` at 256
/// bit with `k` masks (`Avx512Ymm`), `zmm::*` at 512 bit, `avx::*` with
/// `vmaskmov` for the AVX kernels.
mod masked {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    macro_rules! io {
        ($t:ident, $feat:literal, $v:ty, $lanes:literal, $M:ty,
         $load:ident, $store:ident, $mload:ident, $mstore:ident) => {
            pub(crate) mod $t {
                use super::*;
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn load_part(x: &[$t], i: usize, n: usize) -> $v {
                    let x = &x[i..i + n];
                    let m = ((1u32 << n) - 1) as $M;
                    // SAFETY: lanes `n..` are masked off (not accessed).
                    unsafe {
                        if n == $lanes {
                            $load(x.as_ptr())
                        } else {
                            $mload(m, x.as_ptr())
                        }
                    }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                pub(crate) fn store_part(out: &mut [$t], i: usize, n: usize, v: $v) {
                    let out = &mut out[i..i + n];
                    let m = ((1u32 << n) - 1) as $M;
                    // SAFETY: as in `load_part`.
                    unsafe {
                        if n == $lanes {
                            $store(out.as_mut_ptr(), v)
                        } else {
                            $mstore(out.as_mut_ptr(), m, v)
                        }
                    }
                }
            }
        };
    }
    io!(
        f64,
        "avx2,fma,avx512f,avx512vl,avx512dq",
        __m256d,
        4,
        __mmask8,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_maskz_loadu_pd,
        _mm256_mask_storeu_pd
    );
    io!(
        f32,
        "avx2,fma,avx512f,avx512vl,avx512dq",
        __m256,
        8,
        __mmask8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_maskz_loadu_ps,
        _mm256_mask_storeu_ps
    );

    /// The same for the AVX kernels (`Avx2Fma`, `Avx2`, `Avx`): `vmaskmovpd`
    /// / `vmaskmovps` (AVX; masked-off lanes are not accessed and load as
    /// zero, any alignment) with the mask of `n` lanes read from a window
    /// of `-1`s then `0`s instead of a padded copy through the stack.
    pub(crate) mod avx {
        use super::*;
        macro_rules! io_avx {
            ($t:ident, $v:ty, $lanes:literal, $mt:ty,
             $load:ident, $store:ident, $mload:ident, $mstore:ident) => {
                pub(crate) mod $t {
                    use super::*;
                    static WINDOW: [$mt; 2 * $lanes] = {
                        let mut w = [0; 2 * $lanes];
                        let mut k = 0;
                        while k < $lanes {
                            w[k] = -1;
                            k += 1;
                        }
                        w
                    };
                    /// Lanes `..n` set (`n <= LANES`).
                    #[inline]
                    #[target_feature(enable = "avx")]
                    fn mask(n: usize) -> __m256i {
                        let w = &WINDOW[$lanes - n..][..$lanes];
                        // SAFETY: `w` is 32 bytes.
                        unsafe { _mm256_loadu_si256(w.as_ptr().cast()) }
                    }
                    #[inline]
                    #[target_feature(enable = "avx")]
                    pub(crate) fn load_part(x: &[$t], i: usize, n: usize) -> $v {
                        let x = &x[i..i + n];
                        // SAFETY: lanes `n..` are masked off (not accessed).
                        unsafe {
                            if n == $lanes {
                                $load(x.as_ptr())
                            } else {
                                $mload(x.as_ptr(), mask(n))
                            }
                        }
                    }
                    #[inline]
                    #[target_feature(enable = "avx")]
                    pub(crate) fn store_part(out: &mut [$t], i: usize, n: usize, v: $v) {
                        let out = &mut out[i..i + n];
                        // SAFETY: as in `load_part`.
                        unsafe {
                            if n == $lanes {
                                $store(out.as_mut_ptr(), v)
                            } else {
                                $mstore(out.as_mut_ptr(), mask(n), v)
                            }
                        }
                    }
                }
            };
        }
        io_avx!(
            f64,
            __m256d,
            4,
            i64,
            _mm256_loadu_pd,
            _mm256_storeu_pd,
            _mm256_maskload_pd,
            _mm256_maskstore_pd
        );
        io_avx!(
            f32,
            __m256,
            8,
            i32,
            _mm256_loadu_ps,
            _mm256_storeu_ps,
            _mm256_maskload_ps,
            _mm256_maskstore_ps
        );
    }

    /// The same for the 512-bit kernels (AVX-512F alone).
    pub(crate) mod zmm {
        use super::*;
        io!(
            f64,
            "avx512f",
            __m512d,
            8,
            __mmask8,
            _mm512_loadu_pd,
            _mm512_storeu_pd,
            _mm512_maskz_loadu_pd,
            _mm512_mask_storeu_pd
        );
        io!(
            f32,
            "avx512f",
            __m512,
            16,
            __mmask16,
            _mm512_loadu_ps,
            _mm512_storeu_ps,
            _mm512_maskz_loadu_ps,
            _mm512_mask_storeu_ps
        );
    }
}

/// Polynomial kernels and dispatcher for one element type.
macro_rules! poly_kernels {
    ($with:ident, $t:ty, $sse2:ident, $avx:ident, $avx_fma:ident, $avx512:ident, $s:ident, $sf:ident,
     $sse2_soft:ident, $avx2_soft:ident, $m:ident) => {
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
                    poly_slices!(crate::x86::poly::$avx512; fused, D; c, x, p, d; tail = masked::zmm::$m);
                } else {
                    poly_slices!(crate::x86::poly::$avx512; plain, D; c, x, p, d; tail = masked::zmm::$m);
                }
            }
            #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
            fn k_ymm<const F: bool, const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                if F {
                    poly_slices!(crate::x86::poly::$avx_fma; fused, D; c, x, p, d; tail = masked::$m);
                } else {
                    poly_slices!(crate::x86::poly::$avx; plain, D; c, x, p, d; tail = masked::$m);
                }
            }
            #[target_feature(enable = "avx,fma")]
            fn k256f<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$avx_fma; fused, D; c, x, p, d; tail = masked::avx::$m);
            }
            #[target_feature(enable = "avx")]
            fn k256<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$avx; plain, D; c, x, p, d; tail = masked::avx::$m);
            }
            #[target_feature(enable = "sse2")]
            fn k128<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$sse2; plain, D; c, x, p, d);
            }
            #[target_feature(enable = "avx2")]
            fn k256s<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$avx2_soft; fused, D; c, x, p, d; tail = masked::avx::$m);
            }
            #[target_feature(enable = "sse2")]
            fn k128s<const D: bool>(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
                poly_slices!(crate::x86::poly::$sse2_soft; fused, D; c, x, p, d);
            }
            // SAFETY (each call): the tier came from detection and the kernel
            // needs no more than its features.
            match (F, tier.0) {
                (_, TierKind::Avx512) => unsafe { k512::<F, D>(c, x, p, d) },
                (_, TierKind::Avx512Ymm) => unsafe { k_ymm::<F, D>(c, x, p, d) },
                (true, TierKind::Avx2Fma) => unsafe { k256f::<D>(c, x, p, d) },
                (false, TierKind::Avx2Fma | TierKind::Avx2 | TierKind::Avx) => unsafe { k256::<D>(c, x, p, d) },
                (false, TierKind::Sse2) => unsafe { k128::<D>(c, x, p, d) },
                // Fused without an FMA unit: the software `fma`, in lanes.
                (true, TierKind::Avx2) => unsafe { k256s::<D>(c, x, p, d) },
                (true, TierKind::Avx | TierKind::Sse2) => unsafe { k128s::<D>(c, x, p, d) },
                (true, TierKind::Scalar) => poly_slices!(crate::poly::$sf; fused, D; c, x, p, d),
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
    f64s_fma,
    sse2_f64_soft,
    avx2_f64_soft,
    f64
);
poly_kernels!(
    poly_with_f32,
    f32,
    sse2_f32,
    avx_f32,
    avx_fma_f32,
    avx512_f32,
    f32s,
    f32s_fma,
    sse2_f32_soft,
    avx2_f32_soft,
    f32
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
        // No VL instruction helps a sum of loads, and the AVX build keeps
        // LLVM from merging the stores of the result into `zmm` ones.
        TierKind::Avx512Ymm | TierKind::Avx2Fma | TierKind::Avx2 | TierKind::Avx => unsafe {
            s256::<T, COMP>(a)
        },
        TierKind::Sse2 => unsafe { s128::<T, COMP>(a) },
        TierKind::Scalar => sums_scalar::<T, COMP>(a),
    }
}

/// `shift_up` (see `cumulative_scan!`) over the `x86::poly` bindings.
mod scan {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[allow(dead_code, reason = "a binding is a complete op set")]
    pub(crate) mod sse2 {
        use super::*;
        pub(crate) use crate::x86::poly::sse2_f64::*;
        /// `s` = 1: `[prev[1], v[0]]`.
        #[inline]
        #[target_feature(enable = "sse2")]
        pub(crate) fn shift_up(prev: __m128d, v: __m128d, _s: usize) -> __m128d {
            _mm_shuffle_pd::<0b01>(prev, v)
        }
    }
    #[allow(dead_code, reason = "a binding is a complete op set")]
    pub(crate) mod avx {
        use super::*;
        pub(crate) use crate::x86::poly::avx_f64::*;
        /// `s` = 1 or 2 (AVX has no cross-lane `f64` shift below AVX2:
        /// `vperm2f128` then `vshufpd`).
        #[inline]
        #[target_feature(enable = "avx")]
        pub(crate) fn shift_up(prev: __m256d, v: __m256d, s: usize) -> __m256d {
            let t = _mm256_permute2f128_pd::<0x21>(prev, v); // [p2, p3, v0, v1]
            if s == 2 {
                t
            } else {
                _mm256_shuffle_pd::<0b0101>(t, v)
            }
        }
    }
    #[allow(dead_code, reason = "a binding is a complete op set")]
    pub(crate) mod ymm {
        use super::*;
        use crate::lanes::Elem;
        pub(crate) use crate::x86::poly::avx_f64::*;
        /// The partial last block by `k`-masked loads (`f32` widened) and
        /// stores (`cumulative_scan!` `tail = ..`): no zero-padded array on
        /// the stack, which LLVM clears with `zmm` stores once AVX-512F is
        /// enabled. Elements `i..i + n`, `n <= LANES`.
        #[inline]
        #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
        pub(crate) fn load_part<E: Elem>(a: &[E], i: usize, n: usize) -> __m256d {
            const { assert!(size_of::<E>() == if E::NARROW { 4 } else { 8 }) };
            let a = &a[i..i + n];
            let m = ((1u32 << n) - 1) as __mmask8;
            // SAFETY: lanes `n..` are masked off (not accessed, read as
            // zero); `E` is `f32` exactly when `NARROW` (its size is checked).
            unsafe {
                if E::NARROW {
                    _mm256_cvtps_pd(_mm_maskz_loadu_ps(m, a.as_ptr().cast()))
                } else {
                    _mm256_maskz_loadu_pd(m, a.as_ptr().cast())
                }
            }
        }
        #[inline]
        #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
        pub(crate) fn store_part<E: Elem>(out: &mut [E], i: usize, n: usize, v: __m256d) {
            const { assert!(size_of::<E>() == if E::NARROW { 4 } else { 8 }) };
            let out = &mut out[i..i + n];
            let m = ((1u32 << n) - 1) as __mmask8;
            // SAFETY: as in `load_part`.
            unsafe {
                if E::NARROW {
                    _mm_mask_storeu_ps(out.as_mut_ptr().cast(), m, _mm256_cvtpd_ps(v));
                } else {
                    _mm256_mask_storeu_pd(out.as_mut_ptr().cast(), m, v);
                }
            }
        }
        /// `s` = 1 or 2 (`valignq ymm`, AVX-512VL).
        #[inline]
        #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
        pub(crate) fn shift_up(prev: __m256d, v: __m256d, s: usize) -> __m256d {
            let (p, v) = (_mm256_castpd_si256(prev), _mm256_castpd_si256(v));
            _mm256_castsi256_pd(if s == 2 {
                _mm256_alignr_epi64::<2>(v, p)
            } else {
                _mm256_alignr_epi64::<3>(v, p)
            })
        }
    }
    #[allow(dead_code, reason = "a binding is a complete op set")]
    pub(crate) mod avx512 {
        use super::*;
        pub(crate) use crate::x86::poly::avx512_f64::*;
        /// `s` = 1, 2 or 4 (`valignq`).
        #[inline]
        #[target_feature(enable = "avx512f")]
        pub(crate) fn shift_up(prev: __m512d, v: __m512d, s: usize) -> __m512d {
            let (p, v) = (_mm512_castpd_si512(prev), _mm512_castpd_si512(v));
            _mm512_castsi512_pd(match s {
                1 => _mm512_alignr_epi64::<7>(v, p),
                2 => _mm512_alignr_epi64::<6>(v, p),
                _ => _mm512_alignr_epi64::<4>(v, p),
            })
        }
    }
}

/// The cumulative trapezoid (`crate::calculus::integrate::cumulative_scan!`).
pub(crate) fn cumulative_with<T: Elem, const COMP: bool>(
    tier: Tier,
    y: &[T],
    h: f64,
    out: &mut [T],
) {
    #[target_feature(enable = "avx512f")]
    fn c512<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan::avx512; COMP; y, h, out);
    }
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512dq")]
    fn c_ymm<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan::ymm; COMP; y, h, out; tail = scan::ymm);
    }
    #[target_feature(enable = "avx")]
    fn c256<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan::avx; COMP; y, h, out);
    }
    #[target_feature(enable = "sse2")]
    fn c128<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
        cumulative_scan!(scan::sse2; COMP; y, h, out);
    }
    // SAFETY: as above.
    match tier.0 {
        TierKind::Avx512 => unsafe { c512::<T, COMP>(y, h, out) },
        // `f32` output: LLVM vectorizes the per-element rounding to `f32`
        // with `zmm` registers once AVX-512 is enabled, so the AVX kernel.
        TierKind::Avx512Ymm if !T::NARROW => unsafe { c_ymm::<T, COMP>(y, h, out) },
        TierKind::Avx512Ymm | TierKind::Avx2Fma | TierKind::Avx2 | TierKind::Avx => unsafe {
            c256::<T, COMP>(y, h, out)
        },
        TierKind::Sse2 => unsafe { c128::<T, COMP>(y, h, out) },
        TierKind::Scalar => cumulative_scalar::<T, COMP>(y, h, out),
    }
}

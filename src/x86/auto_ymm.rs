//! The `auto_up` rung for AVX-512 at 256 bit ([`super::avx512_at_256`]):
//! where 512-bit registers are capped but the CPU has AVX-512VL, the ops
//! whose VL form beats the AVX2 one run here on `ymm` registers. Private;
//! callers go through `x86::auto_up`, which tries this after the `zmm` rung
//! and before AVX2.
//!
//! | Op | VL instruction | AVX2 (and capped scalar) form it replaces |
//! |---|---|---|
//! | `min`/`max` `i64`/`u64` | `vpminsq`, `vpmaxuq`, ... | compare + blend (+ sign flips for `u64`) |
//! | `abs_i64` | `vpabsq` | sign broadcast, xor, subtract |
//! | `mullo` `i64`/`u64` (DQ) | `vpmullq` | three 32-bit products and shifts |
//! | `srav_i64` | `vpsravq` | scalar (AVX2 has no 64-bit arithmetic shift) |
//! | `cmp{gt,lt,le,ge}_u64`, `cmp{le,ge}_i64` | `vpcmpuq` / `vpcmpq` into `k`, then a zero-masked all-ones | sign flips, compare, `not` |
//! | `popcnt` `u32`/`u64` (VPOPCNTDQ), `u8`/`u16` (BITALG) | `vpopcnt{d,q,b,w}` | scalar `popcnt` per element |
//! | `clamp` `i64`/`u64` | `vpmax*q` + `vpmin*q` | two compares, two blends (+ sign flips for `u64`) |
//!
//! Each loop runs whole vectors, then the tail through a masked load and
//! store (no scalar remainder), so nothing here gives LLVM a scalar loop to
//! vectorize at 512 bit. The results are those of the scalar definitions
//! (the tests compare every length against them).

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::ops::avx512::avx512vl::{
    Avx512BitalgVl, Avx512BwVl, Avx512DqVl, Avx512FVl, Avx512VpopcntdqVl,
};

/// BITALG with BW (the byte and word masked loads and stores).
#[derive(Clone, Copy)]
pub(super) struct BitalgBw(Avx512BitalgVl, Avx512BwVl);

impl BitalgBw {
    pub(super) fn from_features(f: super::FeatureSet) -> Option<Self> {
        Some(Self(
            Avx512BitalgVl::from_features(f)?,
            Avx512BwVl::from_features(f)?,
        ))
    }
}

/// The target features of the kernel families: AVX2 under them (they are
/// AVX2 loops with VL instructions on top) plus the AVX-512 subsets.
/// `out[i] = op(a[i], b[i])` for 64-bit lanes, 4 per vector.
macro_rules! binop64 {
    ($(#[$m:meta])* $name:ident, $Tok:ty, $f:literal, $T:ty, |$x:ident, $y:ident| $body:expr) => {
        $(#[$m])*
        pub(super) fn $name(_: $Tok, a: &[$T], b: &[$T], out: &mut [$T]) {
            #[target_feature(enable = $f)]
            fn k(a: &[$T], b: &[$T], out: &mut [$T]) {
                let n = a.len();
                assert!(b.len() == n && out.len() == n);
                let (pa, pb, po) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
                let mut i = 0;
                // SAFETY: `i + 4 <= n` for whole vectors; the tail masks
                // the lanes past `n` (masked-off lanes are not accessed).
                unsafe {
                    while i + 4 <= n {
                        let $x = _mm256_loadu_si256(pa.add(i).cast());
                        let $y = _mm256_loadu_si256(pb.add(i).cast());
                        _mm256_storeu_si256(po.add(i).cast(), $body);
                        i += 4;
                    }
                    if i < n {
                        let m = ((1u32 << (n - i)) - 1) as __mmask8;
                        let $x = _mm256_maskz_loadu_epi64(m, pa.add(i).cast());
                        let $y = _mm256_maskz_loadu_epi64(m, pb.add(i).cast());
                        _mm256_mask_storeu_epi64(po.add(i).cast(), m, $body);
                    }
                }
            }
            // SAFETY: the token proves the features of `k`.
            unsafe { k(a, b, out) }
        }
    };
}

/// `out[i] = op(a[i])`, `$lanes` per vector of `$bits`-bit lanes, with the
/// masked load and store intrinsics of that width.
macro_rules! unop {
    ($(#[$m:meta])* $name:ident, $Tok:ty, $f:literal, $T:ty, $lanes:literal, $M:ty,
     $load:ident, $store:ident, |$x:ident| $body:expr) => {
        $(#[$m])*
        pub(super) fn $name(_: $Tok, a: &[$T], out: &mut [$T]) {
            #[target_feature(enable = $f)]
            fn k(a: &[$T], out: &mut [$T]) {
                let n = a.len();
                assert!(out.len() == n);
                let (pa, po) = (a.as_ptr(), out.as_mut_ptr());
                let mut i = 0;
                // SAFETY: as in `binop64!`.
                unsafe {
                    while i + $lanes <= n {
                        let $x = _mm256_loadu_si256(pa.add(i).cast());
                        _mm256_storeu_si256(po.add(i).cast(), $body);
                        i += $lanes;
                    }
                    if i < n {
                        let m = ((1u64 << (n - i)) - 1) as $M;
                        let $x = $load(m, pa.add(i).cast());
                        $store(po.add(i).cast(), m, $body);
                    }
                }
            }
            // SAFETY: the token proves the features of `k`.
            unsafe { k(a, out) }
        }
    };
}

binop64!(min_i64, Avx512FVl, "avx2,avx512f,avx512vl", i64, |x, y| {
    _mm256_min_epi64(x, y)
});
binop64!(max_i64, Avx512FVl, "avx2,avx512f,avx512vl", i64, |x, y| {
    _mm256_max_epi64(x, y)
});
binop64!(min_u64, Avx512FVl, "avx2,avx512f,avx512vl", u64, |x, y| {
    _mm256_min_epu64(x, y)
});
binop64!(max_u64, Avx512FVl, "avx2,avx512f,avx512vl", u64, |x, y| {
    _mm256_max_epu64(x, y)
});
binop64!(
    mullo_i64,
    Avx512DqVl,
    "avx2,avx512f,avx512vl,avx512dq",
    i64,
    |x, y| _mm256_mullo_epi64(x, y)
);
binop64!(
    mullo_u64,
    Avx512DqVl,
    "avx2,avx512f,avx512vl,avx512dq",
    u64,
    |x, y| _mm256_mullo_epi64(x, y)
);
binop64!(
    /// `count >= 64` (as `u64`) fills with the sign, as the scalar form.
    srav_i64,
    Avx512FVl,
    "avx2,avx512f,avx512vl",
    i64,
    |x, c| _mm256_srav_epi64(x, c)
);

/// A compare into a `k` mask, widened to all-ones / zero lanes.
macro_rules! cmp64 {
    ($name:ident, $T:ty, $cmp:ident, $swap:literal) => {
        binop64!($name, Avx512FVl, "avx2,avx512f,avx512vl", $T, |x, y| {
            let k = if $swap { $cmp(y, x) } else { $cmp(x, y) };
            _mm256_maskz_set1_epi64(k, -1)
        });
    };
}
cmp64!(cmpgt_u64, u64, _mm256_cmpgt_epu64_mask, false);
cmp64!(cmplt_u64, u64, _mm256_cmpgt_epu64_mask, true);
cmp64!(cmple_u64, u64, _mm256_cmple_epu64_mask, false);
cmp64!(cmpge_u64, u64, _mm256_cmpge_epu64_mask, false);
cmp64!(cmple_i64, i64, _mm256_cmple_epi64_mask, false);
cmp64!(cmpge_i64, i64, _mm256_cmpge_epi64_mask, false);

unop!(
    abs_i64,
    Avx512FVl,
    "avx2,avx512f,avx512vl",
    i64,
    4,
    __mmask8,
    _mm256_maskz_loadu_epi64,
    _mm256_mask_storeu_epi64,
    |x| _mm256_abs_epi64(x)
);
unop!(
    popcnt_u64,
    Avx512VpopcntdqVl,
    "avx2,avx512f,avx512vl,avx512vpopcntdq",
    u64,
    4,
    __mmask8,
    _mm256_maskz_loadu_epi64,
    _mm256_mask_storeu_epi64,
    |x| _mm256_popcnt_epi64(x)
);
unop!(
    popcnt_u32,
    Avx512VpopcntdqVl,
    "avx2,avx512f,avx512vl,avx512vpopcntdq",
    u32,
    8,
    __mmask8,
    _mm256_maskz_loadu_epi32,
    _mm256_mask_storeu_epi32,
    |x| _mm256_popcnt_epi32(x)
);
unop!(
    popcnt_u16,
    BitalgBw,
    "avx2,avx512f,avx512vl,avx512bw,avx512bitalg",
    u16,
    16,
    __mmask16,
    _mm256_maskz_loadu_epi16,
    _mm256_mask_storeu_epi16,
    |x| _mm256_popcnt_epi16(x)
);
unop!(
    popcnt_u8,
    BitalgBw,
    "avx2,avx512f,avx512vl,avx512bw,avx512bitalg",
    u8,
    32,
    __mmask32,
    _mm256_maskz_loadu_epi8,
    _mm256_mask_storeu_epi8,
    |x| _mm256_popcnt_epi8(x)
);

/// `out[i] = min(max(a[i], lo[i]), hi[i])` on 64-bit lanes: `vpmax*q` then
/// `vpmin*q` in one pass (AVX2 needs two compares and two blends, plus
/// sign flips for `u64`).
macro_rules! clamp64 {
    ($name:ident, $T:ty, $max:ident, $min:ident) => {
        pub(super) fn $name(_: Avx512FVl, a: &[$T], lo: &[$T], hi: &[$T], out: &mut [$T]) {
            #[target_feature(enable = "avx2,avx512f,avx512vl")]
            fn k(a: &[$T], lo: &[$T], hi: &[$T], out: &mut [$T]) {
                let n = a.len();
                assert!(lo.len() == n && hi.len() == n && out.len() == n);
                let (pa, pl, ph, po) = (a.as_ptr(), lo.as_ptr(), hi.as_ptr(), out.as_mut_ptr());
                let mut i = 0;
                // SAFETY: as in `binop64!`.
                unsafe {
                    while i + 4 <= n {
                        let x = _mm256_loadu_si256(pa.add(i).cast());
                        let l = _mm256_loadu_si256(pl.add(i).cast());
                        let h = _mm256_loadu_si256(ph.add(i).cast());
                        _mm256_storeu_si256(po.add(i).cast(), $min($max(x, l), h));
                        i += 4;
                    }
                    if i < n {
                        let m = ((1u32 << (n - i)) - 1) as __mmask8;
                        let x = _mm256_maskz_loadu_epi64(m, pa.add(i).cast());
                        let l = _mm256_maskz_loadu_epi64(m, pl.add(i).cast());
                        let h = _mm256_maskz_loadu_epi64(m, ph.add(i).cast());
                        _mm256_mask_storeu_epi64(po.add(i).cast(), m, $min($max(x, l), h));
                    }
                }
            }
            // SAFETY: the token proves the features of `k`.
            unsafe { k(a, lo, hi, out) }
        }
    };
}
clamp64!(clamp_i64, i64, _mm256_max_epi64, _mm256_min_epi64);
clamp64!(clamp_u64, u64, _mm256_max_epu64, _mm256_min_epu64);

#[cfg(test)]
#[path = "test/auto_ymm.rs"]
mod tests;

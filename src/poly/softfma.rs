//! The software `fma` in SIMD lanes, for vector tiers without an FMA unit
//! (x86 SSE2 / AVX / AVX2, wasm `simd128`): the same bits as the scalar
//! [`fma_f64`](super::fma::fma_f64) / [`fma_f32`](super::fma::fma_f32) and as
//! `f64::mul_add` / `f32::mul_add`, at a fraction of their cost.
//!
//! **`f64`** (Boldo and Melquiond, "Emulation of FMA and correctly rounded
//! sums: proved algorithms using rounding to odd", IEEE TC 57(4), 2008):
//!
//! 1. `uh + ul = a * b` exactly (Dekker's product, Veltkamp's split),
//! 2. `th + tl = c + uh` exactly (two-sum),
//! 3. `v = RO(tl + ul)`, rounded to odd (emulated below),
//! 4. `RN(th + v)` is `RN(a * b + c)`.
//!
//! The theorem needs every step free of overflow and of rounding in the
//! subnormal range. A lane is taken when `2^-450 <= |a|, |b| <= 2^450` and
//! `c = 0` or `2^-900 <= |c| <= 2^900`: then every value is a multiple of
//! `2^-1004` below `2^902`, so nothing overflows and a sum in the subnormal
//! range is exact. A lane with `a = 0` or `b = 0` is `c + a*b` (exact
//! product, the IEEE zero signs). Any other lane (huge, tiny, inf, NaN)
//! sends the whole vector to the scalar `fma_f64`, lane by lane; in the
//! polynomial kernels that is rare (an argument within `2^-450` of zero).
//!
//! **`f32`** (as the scalar `fma_f32`, which needs no fallback): the product
//! is exact in `f64`, `RO(p + c)` in `f64` carries 53 >= 24 + 2 bits, so the
//! one rounding to `f32` is correct; inf and NaN pass through (the
//! round-to-odd step is ordered and skips them).
//!
//! **Round to odd** of `x + y`: `s = RN(x + y)` and its two-sum error `e`;
//! if `e != 0` and `s` is even, `s` moves one ulp towards the exact sum (to
//! the odd neighbour): `bits(s) + 1` if `e` and `s` share a sign, else
//! `bits(s) - 1` (integer lanes, so binade edges come out right).
//!
//! The ops module `$o` is a `crate::poly` binding plus `abs`, `min`, `max`,
//! the ordered compares `eq`, `lt`, `gt`, `le`, `ge` (full-lane masks of
//! the vector type), bitwise `and`, `or`, `xor`, `andnot(a, b) = !a & b`,
//! `select(m, yes, no)`, `all(m)`, and the 64-bit integer `iadd`, `isub` on
//! the lanes' bits.

#![cfg_attr(
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(
            target_arch = "wasm32",
            any(feature = "wasm-simd", target_feature = "simd128")
        )
    )),
    allow(
        dead_code,
        unused_macros,
        unused_imports,
        reason = "used by the x86 and wasm SIMD bindings"
    )
)]

/// `RO(x + y)` in `f64` lanes (see the module docs).
macro_rules! ro_add_f64 {
    ($($o:ident)::+ ; $x:expr, $y:expr) => {{
        use $($o)::+ as o;
        let (x, y) = ($x, $y);
        let s = o::add(x, y);
        let bb = o::sub(s, x);
        let err = o::add(o::sub(x, o::sub(s, bb)), o::sub(y, bb));
        let zero = o::splat(0.0);
        let below = o::lt(err, zero);
        let inexact = o::or(below, o::gt(err, zero));
        // 1 in the lanes that must move (inexact, `s` even), else 0.
        let adj = o::and(inexact, o::andnot(s, o::splat(f64::from_bits(1))));
        // All ones where the move is towards zero: `(adj ^ m) - m` is `-adj`.
        let m = o::xor(below, o::lt(s, zero));
        o::iadd(s, o::isub(o::xor(adj, m), m))
    }};
}
pub(crate) use ro_add_f64;

/// `fma(a, b, c)` in `f64` lanes, correctly rounded (see the module docs);
/// `$fallback(a, b, c)` serves a vector with a lane out of range.
macro_rules! soft_fma_f64 {
    ($($o:ident)::+ ; $fallback:path; $a:expr, $b:expr, $c:expr) => {{
        use $($o)::+ as o;
        let (a, b, c) = ($a, $b, $c);
        let p = o::mul(a, b);
        let (aa, ab, ac) = (o::abs(a), o::abs(b), o::abs(c));
        let lo = o::min(aa, ab);
        let zero = o::splat(0.0);
        let zp = o::eq(lo, zero);
        let ok = o::and(
            o::and(
                o::ge(lo, o::splat(f64::from_bits(0x23D0_0000_0000_0000))), // 2^-450
                o::le(o::max(aa, ab), o::splat(f64::from_bits(0x5C10_0000_0000_0000))), // 2^450
            ),
            o::and(
                o::le(ac, o::splat(f64::from_bits(0x7830_0000_0000_0000))), // 2^900
                o::or(o::ge(ac, o::splat(f64::from_bits(0x07B0_0000_0000_0000))), o::eq(c, zero)), // 2^-900
            ),
        );
        if o::all(o::or(ok, zp)) {
            // a * b = p + e (Veltkamp split by 2^27 + 1, Dekker's product).
            let k = o::splat(134_217_729.0);
            let t = o::mul(a, k);
            let ah = o::sub(t, o::sub(t, a));
            let al = o::sub(a, ah);
            let t = o::mul(b, k);
            let bh = o::sub(t, o::sub(t, b));
            let bl = o::sub(b, bh);
            let e = o::add(
                o::add(o::add(o::sub(o::mul(ah, bh), p), o::mul(ah, bl)), o::mul(al, bh)),
                o::mul(al, bl),
            );
            // c + p = th + tl.
            let th = o::add(c, p);
            let bb = o::sub(th, c);
            let tl = o::add(o::sub(c, o::sub(th, bb)), o::sub(p, bb));
            let v = $crate::poly::softfma::ro_add_f64!(o; tl, e);
            o::select(zp, th, o::add(th, v))
        } else {
            $fallback(a, b, c)
        }
    }};
}
pub(crate) use soft_fma_f64;

/// The `f32` `fma` of `f32` lanes widened to `f64` lanes `(a, b, c)`:
/// `RO(a*b + c)` in `f64` (`a*b` is exact), still in `f64` lanes; the
/// caller narrows it (one rounding to `f32`).
macro_rules! soft_fma_f32_wide {
    ($($o:ident)::+ ; $a:expr, $b:expr, $c:expr) => {{
        use $($o)::+ as o;
        $crate::poly::softfma::ro_add_f64!(o; o::mul($a, $b), $c)
    }};
}
pub(crate) use soft_fma_f32_wide;

/// The lanes of `a`, `b`, `c` through the scalar `fma_f64`: the fallback of
/// [`soft_fma_f64!`] for a vector with a lane out of its range.
#[cold]
#[inline(never)]
pub(crate) fn fma_lanes<const L: usize>(a: [f64; L], b: [f64; L], c: [f64; L]) -> [f64; L] {
    core::array::from_fn(|j| super::fma::fma_f64(a[j], b[j], c[j]))
}

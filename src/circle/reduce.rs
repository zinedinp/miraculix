//! Argument reduction by π/2 for radians: Cody-Waite (`sincos_reduce!`,
//! every SIMD lane and the scalar path) below [`MEDIUM_MAX`], Payne-Hanek
//! ([`reduce_large`], scalar, per element) above.
//!
//! 1. **Cody-Waite** for `|x| < MEDIUM_MAX` (2^21): `n = rint(x * 2/pi)`, then
//!    `x - n * pi/2` with `pi/2` split in four parts (`consts::f64::PIO2_SPLIT`).
//!    The first three have at most 32 significant bits, so `n * part` is exact
//!    for `|n| < 2^21`; the two subtractions that can round are done as exact
//!    two-sums, so the reduced argument comes out as a double-double
//!    `y0 + y1` with a relative error far below 2^-53.
//! 2. **Payne-Hanek** for finite `|x| >= MEDIUM_MAX`: 192 bits of `2/pi` from
//!    the table below, starting at the first bit that can still affect
//!    `x * 2/pi mod 4`, multiplied in integer arithmetic.

/// `|x|` below this takes the Cody-Waite path: `|n| <= 2^21 * 2/pi < 2^21`
/// keeps every `n * PIO2_k` (k = 1..3) exact.
pub(crate) const MEDIUM_MAX: f64 = 2_097_152.0;

/// `2/pi` rounded to `f64`.
pub(crate) const INV_PIO2: f64 = super::consts::f64::FRAC_2_PI;
/// `1.5 * 2^52`: `(t + MAGIC) - MAGIC` rounds `t` to the nearest integer
/// (ties to even) for `|t| < 2^51`, and `t + MAGIC` holds that integer in its
/// low mantissa bits (two's complement, so `n mod 4` is its low two bits).
pub(crate) const MAGIC: f64 = 6_755_399_441_055_744.0;
/// `pi/2 = PIO2_1 + PIO2_2 + PIO2_3 + PIO2_4` (error ~7e-49). The first three
/// have 31, 32 and 28 significant bits (fdlibm's `pio2_1`, `pio2_2`, `pio2_3`),
/// the last is fdlibm's `pio2_3t`.
pub(crate) const PIO2_1: f64 = super::consts::f64::PIO2_SPLIT[0];
pub(crate) const PIO2_2: f64 = super::consts::f64::PIO2_SPLIT[1];
pub(crate) const PIO2_3: f64 = super::consts::f64::PIO2_SPLIT[2];
pub(crate) const PIO2_4: f64 = super::consts::f64::PIO2_SPLIT[3];

/// Sign bit of an `f64`.
pub(crate) const SIGN: u64 = 1 << 63;

/// Cody-Waite reduction of `$x` (`|x| < MEDIUM_MAX`) in the ops of binding
/// `B` (see `crate::poly`). Evaluates to `(y0, y1, big)`:
/// `x = n * pi/2 + y0 + y1` with `|y1| <= ulp(y0) / 2`, and the low mantissa bits of `big` hold
/// `n` (see `MAGIC`).
macro_rules! sincos_reduce {
    ($($b:ident)::+ ; $x:expr) => {{
        use $crate::circle::reduce as k;
        use $($b)::+ as b;
        let x = $x;
        let big = b::add(b::mul(x, b::splat(k::INV_PIO2)), b::splat(k::MAGIC));
        let n = b::sub(big, b::splat(k::MAGIC));
        // Exact: `n * PIO2_1` fits 53 bits, and the difference by Sterbenz
        // (`x` is within a factor 2 of `n * PIO2_1` for `n != 0`).
        // No `vreducepd` here (unlike `unit_rem!`): pi/2 is not a power of
        // two, so `x - n*pi/2` needs the split constant on every tier.
        let r1 = b::sub(x, b::mul(n, b::splat(k::PIO2_1)));
        // r1 - p2 = r2 + e2 exactly (two-sum).
        let p2 = b::mul(n, b::splat(k::PIO2_2));
        let r2 = b::sub(r1, p2);
        let bb = b::sub(r2, r1);
        let e2 = b::sub(b::sub(r1, b::sub(r2, bb)), b::add(p2, bb));
        // r2 - p3 = s + e3 exactly.
        let p3 = b::mul(n, b::splat(k::PIO2_3));
        let s = b::sub(r2, p3);
        let bb = b::sub(s, r2);
        let e3 = b::sub(b::sub(r2, b::sub(s, bb)), b::add(p3, bb));
        let lo = b::sub(b::add(e2, e3), b::mul(n, b::splat(k::PIO2_4)));
        let y0 = b::add(s, lo);
        let y1 = b::sub(lo, b::sub(y0, s));
        (y0, y1, big)
    }};
}
pub(crate) use sincos_reduce;

/// [`consts::f64::PIO2_SPLIT24`](super::consts::f64::PIO2_SPLIT24): π/2 for
/// `f32` arguments.
pub(crate) const PIO2_24: [f64; 4] = super::consts::f64::PIO2_SPLIT24;

/// Cody-Waite reduction of an `f32` argument `$x` (held in an `f64` lane,
/// `|x| < MEDIUM_MAX`). Evaluates to `(y, big)`: `x = n * pi/2 + y` with
/// `y` good to a few `f64` ulps (no tail), `big` as in [`sincos_reduce!`].
///
/// `n * PIO2_24[k]` is exact for `k < 3` (24-bit parts, `|n| < 2^21`);
/// `x - n*P1` is exact by Sterbenz, and the next difference too (both are
/// multiples of `2^-48` below 2 in magnitude). The third rounds only when
/// the result is above `2^-20`, the fourth part is below `2^-46`, so `y` is
/// within about 2 ulps (`2^-52` relative) of `x - n*pi/2` at every `f32`.
macro_rules! sincos_reduce_f32 {
    ($($b:ident)::+ ; $x:expr) => {{
        use $crate::circle::reduce as k;
        use $($b)::+ as b;
        let x = $x;
        let big = b::add(b::mul(x, b::splat(k::INV_PIO2)), b::splat(k::MAGIC));
        let n = b::sub(big, b::splat(k::MAGIC));
        let r = b::sub(x, b::mul(n, b::splat(k::PIO2_24[0])));
        let r = b::sub(r, b::mul(n, b::splat(k::PIO2_24[1])));
        let r = b::sub(r, b::mul(n, b::splat(k::PIO2_24[2])));
        (b::sub(r, b::mul(n, b::splat(k::PIO2_24[3]))), big)
    }};
}
pub(crate) use sincos_reduce_f32;

// ------------------------------------------------------------ Payne-Hanek

use crate::cast::Cast;

/// Bits of `2/pi` after the binary point, most significant first
/// (`2/pi = 0.A2F9836E...`). 1280 bits; the reduction reads at most bit 1216.
/// Generated with exact integer arithmetic (Machin's formula at 1600 bits);
/// the first words match the `ipio2` table of fdlibm / musl.
pub(crate) const TWO_OVER_PI: [u64; 20] = [
    0xA2F9_836E_4E44_1529,
    0xFC27_57D1_F534_DDC0,
    0xDB62_9599_3C43_9041,
    0xFE51_63AB_DEBB_C561,
    0xB724_6E3A_424D_D2E0,
    0x0649_2EEA_09D1_921C,
    0xFE1D_EB1C_B129_A73E,
    0xE882_35F5_2EBB_4484,
    0xE99C_7026_B45F_7E41,
    0x3991_D639_8353_39F4,
    0x9C84_5F8B_BDF9_283B,
    0x1FF8_97FF_DE05_980F,
    0xEF2F_118B_5A0A_6D1F,
    0x6D36_7ECF_27CB_09B7,
    0x4F46_3F66_9E5F_EA2D,
    0x7527_BAC7_EBE5_F17B,
    0x3D07_39F7_8A52_92EA,
    0x6BFB_5FB1_1F8D_5D08,
    0x5603_3046_FC7B_6BAB,
    0xF0CF_BC20_9AF4_361D,
];

/// `pi/2` as a double-double.
const PIO2_HI: f64 = super::consts::f64::FRAC_PI_2;
const PIO2_LO: f64 = super::consts::f64::FRAC_PI_2_LO;

/// `2^k` for `-1022 <= k <= 1023`.
fn pow2(k: i32) -> f64 {
    f64::from_bits(u64::from(k.wrapping_add(1023).cast_unsigned()) << 52)
}

/// Dekker's exact product without FMA: `a * b = p + e`.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, crate::poly::two_prod_err(a, b, p))
}

/// Payne-Hanek reduction of a finite `|x| >= MEDIUM_MAX`: returns `(y0, y1, q)`
/// with `x = n * pi/2 + y0 + y1`, `|y0 + y1| <= pi/4`, `n mod 4 = q mod 4`.
pub(crate) fn reduce_large(x: f64) -> (f64, f64, u64) {
    let bits = x.to_bits();
    let m = (bits & ((1 << 52) - 1)) | (1 << 52);
    // x = +-m * 2^e, e >= -31 here. Biased exponent fits 11 bits.
    let e = ((bits >> 52) & 0x7ff).wrapping_as::<i32>() - 1075;
    // x * 2/pi = m * sum(b_i 2^(e - i)): bits with i <= e - 2 only add
    // multiples of 4, so the window of 192 bits starts at i0.
    let i0 = (e - 1).max(1);
    let p = (i0 - 1).wrapping_as::<usize>();
    let (w, off) = (p / 64, p % 64);
    let word = |j: usize| {
        if off == 0 {
            TWO_OVER_PI[w + j]
        } else {
            (TWO_OVER_PI[w + j] << off) | (TWO_OVER_PI[w + j + 1] >> (64 - off))
        }
    };
    // m * window, 256 bits, most significant word first.
    let m = u128::from(m);
    let t = m * u128::from(word(2));
    let r3 = t.wrapping_as::<u64>();
    let t = m * u128::from(word(1)) + (t >> 64);
    let r2 = t.wrapping_as::<u64>();
    let t = m * u128::from(word(0)) + (t >> 64);
    let (r0, r1) = ((t >> 64).wrapping_as::<u64>(), t.wrapping_as::<u64>());
    // The product is `x * 2/pi` scaled by 2^pt: pt fraction bits, 190..=223
    // for |x| >= 2^21 (up to 253 down to |x| = 2^-8, still fine below).
    // Shift so the two integer bits that matter (n mod 4) are on top.
    let pt = i0 + 191 - e;
    let sh = (254 - pt).cast_unsigned(); // 1..=64
    let (a0, a1, a2, a3) = if sh == 64 {
        (r1, r2, r3, 0)
    } else {
        (
            (r0 << sh) | (r1 >> (64 - sh)),
            (r1 << sh) | (r2 >> (64 - sh)),
            (r2 << sh) | (r3 >> (64 - sh)),
            r3 << sh,
        )
    };
    let mut q = a0 >> 62;
    // 192 fraction bits, read as two's complement: rounds n to nearest.
    let mut f = [
        (a0 << 2) | (a1 >> 62),
        (a1 << 2) | (a2 >> 62),
        (a2 << 2) | (a3 >> 62),
    ];
    let neg = f[0] >> 63 == 1;
    if neg {
        q += 1;
        let (l2, c2) = (!f[2]).overflowing_add(1);
        let (l1, c1) = (!f[1]).overflowing_add(u64::from(c2));
        f = [(!f[0]).wrapping_add(u64::from(c1)), l1, l2];
    }
    // Normalise the magnitude so its top bit is set; `lz` counts the shift.
    let mut lz = 0;
    while f[0] == 0 {
        if lz >= 128 {
            // Not reachable for a double (the closest one to a multiple of
            // pi/2 is ~2^-61 away), kept so the loop always ends.
            return (0.0, 0.0, q);
        }
        f = [f[1], f[2], 0];
        lz += 64;
    }
    let s = f[0].leading_zeros();
    if s > 0 {
        f = [
            (f[0] << s) | (f[1] >> (64 - s)),
            (f[1] << s) | (f[2] >> (64 - s)),
            f[2] << s,
        ];
    }
    let lz = (lz + s).cast_signed();
    // fraction = (f0 * 2^64 + f1) * 2^-(128 + lz) = hi + lo, hi exact.
    let hi = (f[0] >> 11).nearest_as::<f64>() * pow2(-53 - lz);
    let lo =
        ((u128::from(f[0] & 0x7ff) << 64) | u128::from(f[1])).nearest_as::<f64>() * pow2(-128 - lz);
    // Times pi/2, as a double-double.
    let (p, e) = two_prod(hi, PIO2_HI);
    let t = e + (hi * PIO2_LO + lo * PIO2_HI);
    let mut y0 = p + t;
    let mut y1 = t - (y0 - p);
    if neg != (x < 0.0) {
        y0 = -y0;
        y1 = -y1;
    }
    if x < 0.0 {
        q = q.wrapping_neg();
    }
    (y0, y1, q)
}

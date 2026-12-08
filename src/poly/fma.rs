//! Correctly rounded fused multiply-add in software (`no_std`, integer
//! arithmetic), for the `fused` scalar bindings on CPUs without an FMA unit,
//! plus Dekker's exact product. Slow (tens of nanoseconds per call) but
//! bit-identical to a hardware FMA: one rounding, to nearest even.

use crate::cast::Cast;

/// The rounding error of `p = a * b` (`a * b = p + e` exactly), by Dekker's
/// splitting. Needs `|a|, |b| < 2^995` and `|e|` above the subnormal range.
#[inline]
pub(crate) fn two_prod_err(a: f64, b: f64, p: f64) -> f64 {
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// Veltkamp split: `a = h + l`, each half fits 26 bits.
#[inline]
pub(crate) const fn split(a: f64) -> (f64, f64) {
    let c = 134_217_729.0 * a; // 2^27 + 1
    let h = c - (c - a);
    (h, a - h)
}

/// `a * b + c` rounded once (to nearest even), like a hardware FMA.
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    let (fa, fb) = (a.is_finite(), b.is_finite());
    if !fa || !fb || c.is_nan() {
        // inf * 0, NaN, inf + -inf: the plain expression gets these right.
        return a * b + c;
    }
    if c.is_infinite() {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        // The product is an exact (signed) zero.
        return a * b + c;
    }
    if c == 0.0 {
        // The exact product is nonzero; rounding it once is the answer, and
        // `+-0` added after rounding would only change the sign of a zero.
        return a * b;
    }
    let (sa, ma, ea) = decompose(a);
    let (sb, mb, eb) = decompose(b);
    let (sc, mc, ec) = decompose(c);
    // Product: < 2^106, lowest bit worth 2^(ea + eb).
    let p = u128::from(ma) * u128::from(mb);
    let ep = ea + eb;
    let sp = sa ^ sb;
    let c128 = u128::from(mc);
    // Put the operand with the higher top bit in the frame with its top bit at
    // 125; align the other to it, folding bits shifted out into a sticky bit.
    let top_p = ep + 127 - p.leading_zeros().cast_signed();
    let top_c = ec + 127 - c128.leading_zeros().cast_signed();
    let ((sx, x, ex), (sy, y, ey)) = if top_p >= top_c {
        ((sp, p, ep), (sc, c128, ec))
    } else {
        ((sc, c128, ec), (sp, p, ep))
    };
    let shift = 125 - (127 - x.leading_zeros().cast_signed());
    let x = x << shift;
    let e = ex - shift; // weight of bit 0
    let y = align(y, ey - e);
    let (neg, s) = if sx == sy {
        (sx, x + y)
    } else if x >= y {
        (sx, x - y)
    } else {
        (sy, y - x)
    };
    if s == 0 {
        // Exact cancellation rounds to +0.
        return 0.0;
    }
    round_f64(neg, s, e)
}

/// `(sign, mantissa, exponent of its lowest bit)` of a finite nonzero `f64`.
fn decompose(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff).wrapping_as::<i32>();
    let frac = bits & ((1 << 52) - 1);
    if exp == 0 {
        (bits >> 63 == 1, frac, -1074)
    } else {
        (bits >> 63 == 1, frac | (1 << 52), exp - 1075)
    }
}

/// `y * 2^k` as an integer in the frame (k may be negative: shift right with
/// a sticky bit). Callers keep the result below 2^126.
fn align(y: u128, k: i32) -> u128 {
    if k >= 0 {
        y << k.cast_unsigned()
    } else if k <= -128 {
        u128::from(y != 0)
    } else {
        let k = (-k).cast_unsigned();
        let out = y >> k;
        out | u128::from(out << k != y)
    }
}

/// Rounds `s * 2^e` (`s != 0`) to the nearest `f64`, ties to even.
fn round_f64(neg: bool, s: u128, e: i32) -> f64 {
    let top = 127 - s.leading_zeros().cast_signed(); // bit index of the MSB
    // Keep 53 bits, or fewer where the result is subnormal (lowest bit 2^-1074).
    let drop = (top - 52).max(-1074 - e);
    let (mut q, mut lsb_exp) = if drop <= 0 {
        (s << (-drop).cast_unsigned(), e + drop)
    } else {
        let d = drop.cast_unsigned();
        let q = if d >= 128 { 0 } else { s >> d };
        let rem = if d >= 128 { s } else { s - (q << d) };
        let half = if d > 128 {
            None
        } else {
            Some(1u128 << (d - 1))
        };
        let up = match half {
            None => false,
            Some(h) => rem > h || (rem == h && q & 1 == 1),
        };
        (q + u128::from(up), e + drop)
    };
    if q >> 53 != 0 {
        q >>= 1;
        lsb_exp += 1;
    }
    let sign = u64::from(neg) << 63;
    // q < 2^53: normal if bit 52 is set (lowest bit 2^lsb_exp, lsb_exp >= -1074).
    let biased = lsb_exp + 1074; // exponent field minus one, when bit 52 is set
    if biased + i32::from(q >> 52 != 0) >= 2047 {
        return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
    }
    let field = u64::from(biased.cast_unsigned()) << 52;
    f64::from_bits(sign | (q.wrapping_as::<u64>() + field))
}

/// `a * b + c` for `f32`, rounded once: the product is exact in `f64`, the
/// sum is formed exactly as a double-double and rounded to `f32` through
/// round-to-odd, which makes the two roundings act as one.
pub(crate) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    let p = f64::from(a) * f64::from(b); // exact: 48 bits, no over/underflow
    let c = f64::from(c);
    let s = p + c;
    if !s.is_finite() || s == 0.0 {
        return s.nearest_as::<f32>();
    }
    // Two-sum: p + c = s + err exactly.
    let bb = s - p;
    let err = (p - (s - bb)) + (c - bb);
    let mut bits = s.to_bits();
    if err != 0.0 && bits & 1 == 0 {
        // Round to odd: step towards the exact value.
        if (err > 0.0) == (s > 0.0) {
            bits += 1;
        } else {
            bits -= 1;
        }
    }
    f64::from_bits(bits).nearest_as::<f32>()
}

#[cfg(test)]
#[path = "fma_tests.rs"]
mod tests;

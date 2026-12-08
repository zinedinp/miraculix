//! The sine and cosine kernels: fdlibm `__kernel_sin` / `__kernel_cos`
//! (FreeBSD coefficients) on `[-pi/4, pi/4]` with the reduced argument's tail,
//! the quadrant step, and `trig_eval!`, the whole per-lane pipeline.
//!
//! Every path (the scalar one and each SIMD binding) expands the same macros
//! with its own binding (a `crate::poly` op set plus the lane ops listed in
//! `circle::scalar::lanes`), so all lanes perform the same IEEE-754 operations in the
//! same order. The `plain` family never fuses (bit-identical on every CPU);
//! the `fused` family evaluates the two polynomials with `fma` (bit-identical
//! on every CPU too, with the software `fma` where there is no FMA unit).
//!
//! Zero rules (IEEE 754-2019 9.2.1 for `sinPi`/`cosPi`, and the same for the
//! other units): a zero sine takes the sign of the argument (`sin(-0) = -0`,
//! `sin(+180 deg) = +0`, `sin(-180 deg) = -0`), a zero cosine is `+0`
//! (`cos(90 deg) = cos(-90 deg) = +0`).

/// `__kernel_sin` coefficients (FreeBSD `k_sin.c`).
pub(crate) const S1: f64 = f64::from_bits(0xBFC5_5555_5555_5549);
pub(crate) const S2: f64 = f64::from_bits(0x3F81_1111_1110_F8A6);
pub(crate) const S3: f64 = f64::from_bits(0xBF2A_01A0_19C1_61D5);
pub(crate) const S4: f64 = f64::from_bits(0x3EC7_1DE3_57B1_FE7D);
pub(crate) const S5: f64 = f64::from_bits(0xBE5A_E5E6_8A2B_9CEB);
pub(crate) const S6: f64 = f64::from_bits(0x3DE5_D93A_5ACF_D57C);
/// `__kernel_cos` coefficients (FreeBSD `k_cos.c`).
pub(crate) const C1: f64 = f64::from_bits(0x3FA5_5555_5555_554C);
pub(crate) const C2: f64 = f64::from_bits(0xBF56_C16C_16C1_5177);
pub(crate) const C3: f64 = f64::from_bits(0x3EFA_01A0_19CB_1590);
pub(crate) const C4: f64 = f64::from_bits(0xBE92_7E4F_809C_52AD);
pub(crate) const C5: f64 = f64::from_bits(0x3E21_EE9E_BDB4_B1C4);
pub(crate) const C6: f64 = f64::from_bits(0xBDA8_FAE9_BE88_38D4);

/// fdlibm `__kernel_sin(y0, y1, 1)` and `__kernel_cos(y0, y1)` for
/// `|y0| <= ~pi/4` in the ops of binding `B`; the polynomial parts are
/// `crate::poly` `split` forms. Evaluates to `(sin, cos)`.
macro_rules! sincos_poly {
    ($($b:ident)::+ ; $fam:ident; $y0:expr, $y1:expr) => {{
        use $crate::poly::poly;
        use $crate::circle::kernel as k;
        use $($b)::+ as b;
        let (x, y) = ($y0, $y1);
        let half = b::splat(0.5);
        let one = b::splat(1.0);
        let z = b::mul(x, x);
        let w = b::mul(z, z);
        // sin: x - ((z*(half*y - v*r) - y) - v*S1),
        // r = S2 + z*(S3 + z*S4) + z*w*(S5 + z*S6)
        let r = poly!(b; $fam split(z; [k::S2, k::S3, k::S4] + (b::mul(z, w)) * [k::S5, k::S6]));
        let v = b::mul(z, x);
        let s = b::sub(
            x,
            b::sub(
                b::sub(b::mul(z, b::sub(b::mul(half, y), b::mul(v, r))), y),
                b::mul(v, b::splat(k::S1)),
            ),
        );
        // cos: w + (((1 - w) - hz) + (z*r - x*y)), w = 1 - hz,
        // r = z*(C1 + z*(C2 + z*C3)) + w*w*(C4 + z*(C5 + z*C6))
        let r = poly!(b; $fam split(z; (z) * [k::C1, k::C2, k::C3] + (b::mul(w, w)) * [k::C4, k::C5, k::C6]));
        let hz = b::mul(half, z);
        let w = b::sub(one, hz);
        let c = b::add(w, b::add(b::sub(b::sub(one, w), hz), b::sub(b::mul(z, r), b::mul(x, y))));
        (s, c)
    }};
}
pub(crate) use sincos_poly;

/// [`sincos_poly!`] without the tail, for `f32` arguments (the reduced
/// argument is one `f64`, see `sincos_reduce_f32!`): `sin = y + v*(S1 + z*r)`,
/// `cos = w + (((1 - w) - hz) + z*r)`, the same polynomials.
macro_rules! sincos_poly_f32 {
    ($($b:ident)::+ ; $fam:ident; $y:expr) => {{
        use $crate::poly::poly;
        use $crate::circle::kernel as k;
        use $($b)::+ as b;
        let x = $y;
        let z = b::mul(x, x);
        let w = b::mul(z, z);
        let r = poly!(b; $fam split(z; [k::S2, k::S3, k::S4] + (b::mul(z, w)) * [k::S5, k::S6]));
        let s = b::add(x, b::mul(b::mul(z, x), b::add(b::splat(k::S1), b::mul(z, r))));
        let r = poly!(b; $fam split(z; (z) * [k::C1, k::C2, k::C3] + (b::mul(w, w)) * [k::C4, k::C5, k::C6]));
        let hz = b::mul(b::splat(0.5), z);
        let one = b::splat(1.0);
        let w = b::sub(one, hz);
        (s, b::add(w, b::add(b::sub(b::sub(one, w), hz), b::mul(z, r))))
    }};
}
pub(crate) use sincos_poly_f32;

/// `(sin, cos)` from the reduced `y0 + y1` and `big` (`n mod 4` in its low
/// mantissa bits) for the argument `$x`, with the zero rules above.
macro_rules! circle_finish {
    ($($b:ident)::+ ; $fam:ident; $x:expr, $y0:expr, $y1:expr, $big:expr) => {{
        let (s, c) = $crate::circle::kernel::sincos_poly!($($b)::+; $fam; $y0, $y1);
        $crate::circle::kernel::circle_quadrant!($($b)::+; $x, s, c, $big)
    }};
}
pub(crate) use circle_finish;

/// The quadrant step: `(sin, cos)` of `$x` from the kernel values `$s`, `$c`
/// of the reduced argument and `big`, with the zero rules above.
macro_rules! circle_quadrant {
    ($($b:ident)::+ ; $x:expr, $s:expr, $c:expr, $big:expr) => {{
        use $($b)::+ as b;
        let (x, s, c, big) = ($x, $s, $c, $big);
        // n mod 4: bit 0 swaps sin and cos, bit 1 negates sin, bit 0 ^ bit 1 cos.
        let (b0, b1) = b::quad(big);
        let zero = b::splat(0.0);
        let sn = b::select(b0, c, s);
        let cn = b::select(b0, s, c);
        let sn = b::select(b1, b::neg(sn), sn);
        let cn = b::select(b::mxor(b0, b1), b::neg(cn), cn);
        let sn = b::select(b::eq(sn, zero), b::and_sign(x), sn);
        (sn, b::add(cn, zero))
    }};
}
pub(crate) use circle_quadrant;

/// `(sin, cos)` of `$x` in the unit of `$u` (a `UnitK`; `$rad` says it is
/// radians) for `|x| < $u.lim`: reduction, kernel, quadrant.
macro_rules! trig_eval {
    ($($b:ident)::+ ; $fam:ident; $rad:expr, $u:expr, $x:expr) => {{
        use $($b)::+ as b;
        let x = $x;
        let (y0, y1, big) = if $rad {
            $crate::circle::reduce::sincos_reduce!(b; x)
        } else {
            let u: $crate::circle::units::UnitK = $u;
            let (r, big) = $crate::circle::units::unit_rem!(b; x, u.q, u.inv_q);
            let (y0, y1) = $crate::circle::units::unit_to_rad!(b; r, u);
            (y0, y1, big)
        };
        $crate::circle::kernel::circle_finish!(b; $fam; x, y0, y1, big)
    }};
}
pub(crate) use trig_eval;

/// [`trig_eval!`] for `f32` arguments in `f64` lanes: the shorter
/// reduction (`sincos_reduce_f32!`; for the other units the exact remainder
/// times the unit in radians, `r * c_hi + r * c_lo`) and the kernel without
/// a tail. A few `f64` ulps instead of under one, which the final rounding
/// to `f32` absorbs: every `f32` result is correctly rounded (checked
/// exhaustively, `f32_exhaustive`).
macro_rules! trig_eval_f32 {
    ($($b:ident)::+ ; $fam:ident; $rad:expr, $u:expr, $x:expr) => {{
        use $($b)::+ as b;
        let x = $x;
        let (y, big) = if $rad {
            $crate::circle::reduce::sincos_reduce_f32!(b; x)
        } else {
            let u: $crate::circle::units::UnitK = $u;
            let (r, big) = $crate::circle::units::unit_rem!(b; x, u.q, u.inv_q);
            (b::add(b::mul(r, b::splat(u.c_hi)), b::mul(r, b::splat(u.c_lo))), big)
        };
        let (s, c) = $crate::circle::kernel::sincos_poly_f32!(b; $fam; y);
        $crate::circle::kernel::circle_quadrant!(b; x, s, c, big)
    }};
}
pub(crate) use trig_eval_f32;

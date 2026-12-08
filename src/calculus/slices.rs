//! The polynomial slice loop every binding expands (`poly_slices!`) and
//! `calculus_api!`, which writes the public functions of an arch module.

/// `p[i] = poly(c; x[i])` (and `d[i] = poly'(c; x[i])` if `$D`) over binding
/// `B`, in the element type; the tail is padded to a full vector.
macro_rules! poly_slices {
    ($($b:ident)::+ ; $fam:ident, $D:ident; $c:expr, $x:expr, $p:expr, $d:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        let (c, x, p, d) = ($c, $x, $p, $d);
        let mut i = 0;
        while i < x.len() {
            let n = (x.len() - i).min(L);
            let v = b::load(&$crate::lanes::chunk_native::<_, L>(x, i, n));
            if $D {
                let (pv, dv) = $crate::poly::poly!(b; $fam horner_dyn_d(v; c));
                $crate::lanes::put_native(p, i, n, b::store(pv));
                $crate::lanes::put_native(d, i, n, b::store(dv));
            } else {
                let pv = $crate::poly::poly!(b; $fam horner_dyn(v; c));
                $crate::lanes::put_native(p, i, n, b::store(pv));
            }
            i += n;
        }
    }};
}
pub(crate) use poly_slices;

/// The public calculus functions of an arch module. `$p64::<F, D>(tier, c,
/// x, p, d)` / `$p32` evaluate polynomials, `$sums::<T, COMP>(tier, a)` sums
/// full 16-element blocks into lanes.
macro_rules! calculus_api {
    (tier = $tier:ty, best = $best:expr, poly64 = $p64:ident, poly32 = $p32:ident,
     sums = $sums:ident, fused_tiers = $ft:literal) => {
        $crate::calculus::slices::calculus_api!(@poly $tier, $best, $p64, f64, false, "Unfused (`mul` then `add`): the same bits on every tier and architecture.",
            poly_eval_f64 poly_eval_f64_with poly_eval_deriv_f64 poly_eval_deriv_f64_with);
        $crate::calculus::slices::calculus_api!(@poly $tier, $best, $p64, f64, true, concat!("Fused: every Horner step is one `fma` (", $ft, "; without an FMA unit a correctly rounded software `fma`, much slower). The same bits on every tier, different from the unfused family."),
            poly_eval_f64_fma poly_eval_f64_fma_with poly_eval_deriv_f64_fma poly_eval_deriv_f64_fma_with);
        $crate::calculus::slices::calculus_api!(@poly $tier, $best, $p32, f32, false, "Unfused (`mul` then `add`): the same bits on every tier and architecture.",
            poly_eval_f32 poly_eval_f32_with poly_eval_deriv_f32 poly_eval_deriv_f32_with);
        $crate::calculus::slices::calculus_api!(@poly $tier, $best, $p32, f32, true, concat!("Fused: every Horner step is one `fma` (", $ft, "; without an FMA unit a correctly rounded software `fma`, much slower). The same bits on every tier, different from the unfused family."),
            poly_eval_f32_fma poly_eval_f32_fma_with poly_eval_deriv_f32_fma poly_eval_deriv_f32_fma_with);
        $crate::calculus::slices::calculus_api!(@int $tier, $best, $sums, f64,
            trapezoid_f64 trapezoid_f64_with simpson_f64 simpson_f64_with);
        $crate::calculus::slices::calculus_api!(@int $tier, $best, $sums, f32,
            trapezoid_f32 trapezoid_f32_with simpson_f32 simpson_f32_with);
    };
    (@poly $tier:ty, $best:expr, $k:ident, $t:ty, $f:literal, $fdoc:expr,
     $ev:ident $ev_with:ident $evd:ident $evd_with:ident) => {
        #[doc = concat!("`out[i] = c[0] + c[1] x + .. + c[n] x^n` at `x = x[i]` (`", stringify!($t),
            "`, Horner, coefficients lowest degree first; empty `c` gives 0). ",
            "See [`crate::calculus`] for the accuracy bound.\n\n",
            $fdoc,
            "\n\n# Panics\nIf `x.len() != out.len()`.")]
        pub fn $ev(c: &[$t], x: &[$t], out: &mut [$t]) {
            $ev_with($best, c, x, out);
        }
        #[doc = concat!("[`", stringify!($ev), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `x.len() != out.len()`.")]
        pub fn $ev_with(tier: $tier, c: &[$t], x: &[$t], out: &mut [$t]) {
            assert_eq!(x.len(), out.len(), concat!(stringify!($ev), ": lengths"));
            $k::<$f, false>(tier, c, x, out, &mut []);
        }
        #[doc = concat!("`p[i] = p(x[i])` and `d[i] = p'(x[i])` in one pass (`", stringify!($t),
            "`, Horner for both, as for a Newton step). `p` has the bits of [`",
            stringify!($ev), "`].\n\n",
            $fdoc,
            "\n\n# Panics\nIf `p.len()` or `d.len()` differs from `x.len()`.")]
        pub fn $evd(c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
            $evd_with($best, c, x, p, d);
        }
        #[doc = concat!("[`", stringify!($evd), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `p.len()` or `d.len()` differs from `x.len()`.")]
        pub fn $evd_with(tier: $tier, c: &[$t], x: &[$t], p: &mut [$t], d: &mut [$t]) {
            assert!(
                x.len() == p.len() && x.len() == d.len(),
                concat!(stringify!($evd), ": lengths {} {} {}"),
                x.len(),
                p.len(),
                d.len()
            );
            $k::<$f, true>(tier, c, x, p, d);
        }
    };
    (@int $tier:ty, $best:expr, $sums:ident, $t:ty, $tr:ident $tr_with:ident $si:ident $si_with:ident) => {
        #[doc = concat!("Trapezoid rule over the samples `y` with spacing `h` (`", stringify!($t),
            "`): `h (y0/2 + y1 + .. + y(n-1)/2)`; fewer than 2 samples give 0. Summed in 16 ",
            "fixed lanes (in `f64`), so the result is **bit-identical on every tier**; ",
            "`sum` picks plain or compensated summation. See [`crate::calculus`].")]
        pub fn $tr(y: &[$t], h: $t, sum: $crate::calculus::Summation) -> $t {
            $tr_with($best, y, h, sum)
        }
        #[doc = concat!("[`", stringify!($tr), "`] with a tier resolved once.")]
        pub fn $tr_with(tier: $tier, y: &[$t], h: $t, sum: $crate::calculus::Summation) -> $t {
            use $crate::lanes::Elem;
            <$t>::put($crate::calculus::integrate::trapezoid(y, f64::from(h), sum, |a: &[$t]| {
                if sum == $crate::calculus::Summation::Compensated {
                    $sums::<$t, true>(tier, a)
                } else {
                    $sums::<$t, false>(tier, a)
                }
            }))
        }
        #[doc = concat!("Simpson's rule over the samples `y` with spacing `h` (`", stringify!($t),
            "`). An even number of intervals (odd `y.len()`) is plain Simpson; an odd number ",
            ">= 3 uses Simpson's 3/8 rule on the last three intervals (still exact for ",
            "cubics); one interval is a trapezoid, none gives 0. Summation as [`",
            stringify!($tr), "`]: the same bits on every tier.")]
        pub fn $si(y: &[$t], h: $t, sum: $crate::calculus::Summation) -> $t {
            $si_with($best, y, h, sum)
        }
        #[doc = concat!("[`", stringify!($si), "`] with a tier resolved once.")]
        pub fn $si_with(tier: $tier, y: &[$t], h: $t, sum: $crate::calculus::Summation) -> $t {
            use $crate::lanes::Elem;
            <$t>::put($crate::calculus::integrate::simpson(y, f64::from(h), sum, |a: &[$t]| {
                if sum == $crate::calculus::Summation::Compensated {
                    $sums::<$t, true>(tier, a)
                } else {
                    $sums::<$t, false>(tier, a)
                }
            }))
        }
    };
}
pub(crate) use calculus_api;

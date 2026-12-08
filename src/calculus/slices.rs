//! The polynomial slice loop every binding expands (`poly_slices!`) and
//! `calculus_api!`, which writes the public functions of an arch module.

/// `p[i] = poly(c; x[i])` (and `d[i] = poly'(c; x[i])` if `$D`) over binding
/// `B`, in the element type. The body takes [`poly_k`] vectors at a time
/// (independent Horner chains, one `splat` per coefficient), then one vector
/// at a time with the tail padded to a full vector. Each element sees the
/// operations of `horner_dyn` / `horner_dyn_d` in the same order either way.
/// With `; tail = $io`, the last vector comes from `$io::load_part(x, i, n)`
/// and goes out through `$io::store_part(out, i, n, v)` (masked loads and
/// stores, x86 AVX-512VL) instead of a padded copy.
macro_rules! poly_slices {
    (@load $b:ident, ; $x:expr, $i:expr, $n:expr) => {
        $b::load(&$crate::lanes::chunk_native::<_, L>($x, $i, $n))
    };
    (@load $b:ident, $io:path; $x:expr, $i:expr, $n:expr) => {{
        use $io as io;
        io::load_part($x, $i, $n)
    }};
    (@store $b:ident, ; $o:expr, $i:expr, $n:expr, $v:expr) => {
        $crate::lanes::put_native($o, $i, $n, $b::store($v))
    };
    (@store $b:ident, $io:path; $o:expr, $i:expr, $n:expr, $v:expr) => {{
        use $io as io;
        io::store_part($o, $i, $n, $v)
    }};
    ($($b:ident)::+ ; $fam:ident, $D:ident; $c:expr, $x:expr, $p:expr, $d:expr
     $(; tail = $io:path)?) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        const K: usize = $crate::calculus::slices::poly_k(core::mem::size_of::<b::V>());
        let (c, x, p, d) = ($c, $x, $p, $d);
        let mut i = 0;
        if let Some((&top, rest)) = c.split_last() {
            let zero = b::splat(Default::default());
            while x.len() - i >= K * L {
                let mut xv = [zero; K];
                for j in 0..K {
                    xv[j] = b::load(x[i + j * L..].first_chunk::<L>().unwrap());
                }
                let (mut pv, mut dv) = ([b::splat(top); K], [zero; K]);
                for &k in rest.iter().rev() {
                    let kv = b::splat(k);
                    for j in 0..K {
                        if $D {
                            dv[j] = $crate::poly::poly!(@madd $fam [b] dv[j], xv[j], pv[j]);
                        }
                        pv[j] = $crate::poly::poly!(@madd $fam [b] pv[j], xv[j], kv);
                    }
                }
                for j in 0..K {
                    p[i + j * L..][..L].copy_from_slice(&b::store(pv[j]));
                    if $D {
                        d[i + j * L..][..L].copy_from_slice(&b::store(dv[j]));
                    }
                }
                i += K * L;
            }
        }
        while i < x.len() {
            let n = (x.len() - i).min(L);
            let v = $crate::calculus::slices::poly_slices!(@load b, $($io)?; x, i, n);
            if $D {
                let (pv, dv) = $crate::poly::poly!(b; $fam horner_dyn_d(v; c));
                $crate::calculus::slices::poly_slices!(@store b, $($io)?; p, i, n, pv);
                $crate::calculus::slices::poly_slices!(@store b, $($io)?; d, i, n, dv);
            } else {
                let pv = $crate::poly::poly!(b; $fam horner_dyn(v; c));
                $crate::calculus::slices::poly_slices!(@store b, $($io)?; p, i, n, pv);
            }
            i += n;
        }
    }};
}
pub(crate) use poly_slices;

/// [`poly_slices!`] for vector units that flush subnormals to zero (ARMv7
/// Neon always, AltiVec with `VSCR[NJ] = 1`), keeping the scalar bits: the
/// call goes scalar (`$s`, the scalar binding of the family) if a
/// coefficient is subnormal, and a vector is redone in scalar if any `|x|`,
/// product or sum in it fell below `MIN_POSITIVE` (zero included: a flushed
/// value reads as zero). The binding adds a tracker: `track_init(x)`,
/// `track(lo, v)` (folds `|v|` in) and `flagged(lo)` (some value was below
/// `MIN_POSITIVE`).
/// One vector at a time; the tail is padded with ones (never flagged).
#[cfg_attr(
    not(any(
        all(
            target_arch = "arm",
            feature = "nightly-arm-neon",
            target_feature = "v7"
        ),
        all(target_arch = "powerpc64", feature = "nightly-altivec")
    )),
    allow(unused_macros, reason = "only the arches with flushing f32 vectors")
)]
macro_rules! poly_slices_ftz {
    ($($b:ident)::+, $($s:ident)::+ ; $fam:ident, $D:ident; $c:expr, $x:expr, $p:expr, $d:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        let (c, x, p, d): (&[f32], &[f32], &mut [f32], &mut [f32]) = ($c, $x, $p, $d);
        let scalar = |i: usize, n: usize, p: &mut [f32], d: &mut [f32]| {
            for j in i..i + n {
                if $D {
                    let (pv, dv) = $crate::poly::poly!($($s)::+; $fam horner_dyn_d(x[j]; c));
                    (p[j], d[j]) = (pv, dv);
                } else {
                    p[j] = $crate::poly::poly!($($s)::+; $fam horner_dyn(x[j]; c));
                }
            }
        };
        match c.split_last() {
            Some((&top, rest)) if !c.iter().any(|v| v.is_subnormal()) => {
                let mut i = 0;
                while i < x.len() {
                    let n = (x.len() - i).min(L);
                    let mut xa = [1.0f32; L];
                    xa[..n].copy_from_slice(&x[i..i + n]);
                    let v = b::load(&xa);
                    let mut lo = b::track_init(v);
                    let (mut pv, mut dv) = (b::splat(top), b::splat(0.0));
                    for (step, &k) in rest.iter().rev().enumerate() {
                        if $D {
                            if step == 0 {
                                // d = 0 * x + p: exact, nothing to flush.
                                dv = $crate::poly::poly!(@madd $fam [b] dv, v, pv);
                            } else {
                                $crate::calculus::slices::poly_slices_ftz!(@step $fam b, lo, dv, v, pv);
                            }
                        }
                        $crate::calculus::slices::poly_slices_ftz!(@step $fam b, lo, pv, v, b::splat(k));
                    }
                    if b::flagged(lo) {
                        scalar(i, n, p, d);
                    } else {
                        p[i..i + n].copy_from_slice(&b::store(pv)[..n]);
                        if $D {
                            d[i..i + n].copy_from_slice(&b::store(dv)[..n]);
                        }
                    }
                    i += n;
                }
            }
            _ => scalar(0, x.len(), p, d),
        }
    }};
    (@step plain $b:ident, $lo:ident, $acc:ident, $v:expr, $k:expr) => {{
        let t = $b::mul($acc, $v);
        $acc = $b::add(t, $k);
        $lo = $b::track($b::track($lo, t), $acc);
    }};
    (@step fused $b:ident, $lo:ident, $acc:ident, $v:expr, $k:expr) => {{
        $acc = $b::fma($acc, $v, $k);
        $lo = $b::track($lo, $acc);
    }};
}
#[cfg_attr(
    not(any(
        all(
            target_arch = "arm",
            feature = "nightly-arm-neon",
            target_feature = "v7"
        ),
        all(target_arch = "powerpc64", feature = "nightly-altivec")
    )),
    allow(unused_imports, reason = "only the arches with flushing f32 vectors")
)]
pub(crate) use poly_slices_ftz;

/// Vectors per step of [`poly_slices!`]'s main loop for a vector of
/// `vector_bytes` bytes (measured on Zen 5; 16 registers below AVX-512):
/// enough independent chains to cover the `mul` + `add` (or `fma`) latency.
pub(crate) const fn poly_k(vector_bytes: usize) -> usize {
    match vector_bytes {
        0..=16 => 12,
        17..=32 => 8,
        _ => 4,
    }
}

/// The public calculus functions of an arch module. `$p64::<F, D>(tier, c,
/// x, p, d)` / `$p32` evaluate polynomials, `$sums::<T, COMP>(tier, a)` sums
/// full 16-element blocks into lanes.
macro_rules! calculus_api {
    (tier = $tier:ty, best = $best:expr, poly64 = $p64:ident, poly32 = $p32:ident,
     sums = $sums:ident, cumulative = $cum:ident, fused_tiers = $ft:literal) => {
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
        $crate::calculus::slices::calculus_api!(@cum $tier, $best, $cum, f64,
            cumulative_trapezoid_f64 cumulative_trapezoid_f64_with);
        $crate::calculus::slices::calculus_api!(@cum $tier, $best, $cum, f32,
            cumulative_trapezoid_f32 cumulative_trapezoid_f32_with);
    };
    (@cum $tier:ty, $best:expr, $cum:ident, $t:ty, $name:ident $with:ident) => {
        #[doc = concat!("Running trapezoid integral of the samples `y` (spacing `h`, `",
            stringify!($t), "`): `out[0] = 0`, `out[i] = out[i - 1] + h (y[i-1] + y[i]) / 2`.\n\n",
            "Computed in `f64` in blocks of 16 with a fixed tree inside each block and a ",
            "carry between blocks (see `doc/modules.md#calculus`), so the result is ",
            "**bit-identical on every tier** and vectorizes. Plain error of `out[i]` ",
            "`<= (i/16 + 5) u sum |d|` over the increments `d` up to `i`; `Compensated` ",
            "makes every addition a two-sum and carries the errors (about `2u |out[i]|`).",
            "\n\n# Panics\nIf `out.len() != y.len()`.")]
        pub fn $name(y: &[$t], h: $t, sum: $crate::calculus::Summation, out: &mut [$t]) {
            $with($best, y, h, sum, out);
        }
        #[doc = concat!("[`", stringify!($name), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `out.len() != y.len()`.")]
        pub fn $with(tier: $tier, y: &[$t], h: $t, sum: $crate::calculus::Summation, out: &mut [$t]) {
            assert_eq!(y.len(), out.len(), concat!(stringify!($name), ": lengths"));
            if sum == $crate::calculus::Summation::Compensated {
                $cum::<$t, true>(tier, y, f64::from(h), out);
            } else {
                $cum::<$t, false>(tier, y, f64::from(h), out);
            }
        }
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

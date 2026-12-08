//! The slice loops every SIMD kernel expands (`trig_slices!`, `wrap_slices!`:
//! full vectors, then the tail padded to a full vector so the last elements
//! run the same lane code, then the cold scalar fix-up for slow lanes), and
//! `circle_api!`, which writes the public functions of an arch module.

#![cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(
        dead_code,
        unused_macros,
        unused_imports,
        reason = "used by the arch modules with SIMD kernels"
    )
)]

/// The sin/cos slice loop over binding `B` (a `crate::poly` binding with the
/// lane ops of `circle::scalar::lanes` and `crate::lanes::part_io!`). `$F`, `$S`, `$C`, `$RAD` are the
/// const generics of the calling kernel (fused, write sin, write cos,
/// radians).
macro_rules! trig_slices {
    ($($b:ident)::+ ; $fam:ident, $F:ident, $S:ident, $C:ident, $RAD:ident;
     $a:expr, $unit:expr, $sin:expr, $cos:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        let (a, unit, sin, cos) = ($a, $unit, $sin, $cos);
        let u = $crate::circle::units::UNITS[unit as usize];
        let lim = b::splat(u.lim);
        let mut i = 0;
        while i < a.len() {
            let n = (a.len() - i).min(L);
            let x = b::load_part(a, i, n);
            let (s, c) = if $crate::lanes::narrow(a) {
                $crate::circle::kernel::trig_eval_f32!(b; $fam; $RAD, u, x)
            } else {
                $crate::circle::kernel::trig_eval!(b; $fam; $RAD, u, x)
            };
            if $S {
                b::store_part(sin, i, n, s);
            }
            if $C {
                b::store_part(cos, i, n, c);
            }
            if b::any(b::not_lt(b::abs(x), lim)) {
                $crate::circle::scalar::trig_fixup::<_, $F, $S, $C>(a, unit, sin, cos, i, n);
            }
            i += n;
        }
    }};
}
pub(crate) use trig_slices;

/// The wrap slice loop, as [`trig_slices!`].
macro_rules! wrap_slices {
    ($($b:ident)::+ ; $RAD:ident; $a:expr, $unit:expr, $out:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        let (a, unit, out) = ($a, $unit, $out);
        let u = $crate::circle::units::UNITS[unit as usize];
        let lim = b::splat(u.lim);
        let mut i = 0;
        while i < a.len() {
            let n = (a.len() - i).min(L);
            let x = b::load_part(a, i, n);
            let r = $crate::circle::wrap::wrap_eval!(b; $RAD, u, x);
            b::store_part(out, i, n, r);
            if b::any(b::not_lt(b::abs(x), lim)) {
                $crate::circle::scalar::wrap_fixup(a, unit, out, i, n);
            }
            i += n;
        }
    }};
}
pub(crate) use wrap_slices;

/// The public `sin` / `cos` / `sin_cos` / `wrap` functions of an arch module, for
/// `f64` and `f32`, unfused and fused, each with a `_with(tier, ..)` form.
/// `$trig::<T, FUSED, SIN, COS>(tier, a, unit, sin, cos)` and
/// `$wrap::<T>(tier, a, unit, out)` are the arch's dispatchers.
macro_rules! circle_api {
    (tier = $tier:ty, best = $best:expr, trig = $trig:ident, wrap = $wrap:ident,
     fused_tiers = $ft:literal) => {
        $crate::circle::slices::circle_api!(@trig $tier, $best, $trig, f64, false,
            "Unfused: no FMA, the same IEEE operations on every tier, so the \
             results are **bit-identical on every CPU and architecture** \
             (and to `miraculix::circle`). Error < 1 ulp (measured maximum \
             0.79 ulp).",
            sin_f64 sin_f64_with cos_f64 cos_f64_with sin_cos_f64 sin_cos_f64_with);
        $crate::circle::slices::circle_api!(@trig $tier, $best, $trig, f64, true,
            concat!("Fused: the kernel polynomials use FMA (", $ft, "; \
             without an FMA unit a correctly rounded software `fma`, much \
             slower). Bit-identical across all of these, **not** to the \
             unfused family. Error < 1 ulp."),
            sin_f64_fma sin_f64_fma_with cos_f64_fma cos_f64_fma_with
            sin_cos_f64_fma sin_cos_f64_fma_with);
        $crate::circle::slices::circle_api!(@trig $tier, $best, $trig, f32, false,
            "Computed in `f64` lanes with a reduction and kernel sized for `f32` \
             arguments, then rounded once: **correctly rounded** for every `f32` \
             (checked exhaustively), bit-identical on every CPU.",
            sin_f32 sin_f32_with cos_f32 cos_f32_with sin_cos_f32 sin_cos_f32_with);
        $crate::circle::slices::circle_api!(@trig $tier, $best, $trig, f32, true,
            concat!("As the unfused `f32` family with FMA in the polynomials (", $ft, ", \
             else software `fma`), rounded once: correctly rounded for every `f32` \
             (checked exhaustively), bit-identical across tiers within the fused family."),
            sin_f32_fma sin_f32_fma_with cos_f32_fma cos_f32_fma_with
            sin_cos_f32_fma sin_cos_f32_fma_with);
        $crate::circle::slices::circle_api!(@wrap $tier, $best, $wrap, f64, wrap_f64, wrap_f64_with);
        $crate::circle::slices::circle_api!(@wrap $tier, $best, $wrap, f32, wrap_f32, wrap_f32_with);
    };
    (@trig $tier:ty, $best:expr, $trig:ident, $t:ty, $f:literal, $fam:expr,
     $sin:ident $sin_with:ident $cos:ident $cos_with:ident $sc:ident $sc_with:ident) => {
        #[doc = concat!("`out[i] = sin(a[i])` in `", stringify!($t), "`, the angle in `unit` ",
            "(see [`Angle`](crate::circle::Angle): radians, degrees, turns, half turns, gon).\n\n",
            $fam, "\n\nNon-radian units reduce exactly in their own unit first, so quarter turns ",
            "are exact (`sin(180 deg) = 0`); a zero result takes the sign of the argument. ",
            "`+-inf` and NaN give NaN. Large arguments are reduced exactly (Payne-Hanek for ",
            "radians, integer remainder for the others). See `doc/modules.md#circle`.\n\n",
            "# Panics\nIf `a.len() != out.len()`.")]
        pub fn $sin(a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            $sin_with($best, a, unit, out);
        }
        #[doc = concat!("[`", stringify!($sin), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `a.len() != out.len()`.")]
        pub fn $sin_with(tier: $tier, a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            assert_eq!(a.len(), out.len());
            $trig::<$t, $f, true, false>(tier, a, unit, out, &mut []);
        }
        #[doc = concat!("`out[i] = cos(a[i])` in `", stringify!($t), "`, the angle in `unit`. ",
            "As [`", stringify!($sin), "`]; a zero cosine is `+0` (`cos(90 deg) = +0`).\n\n",
            "# Panics\nIf `a.len() != out.len()`.")]
        pub fn $cos(a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            $cos_with($best, a, unit, out);
        }
        #[doc = concat!("[`", stringify!($cos), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `a.len() != out.len()`.")]
        pub fn $cos_with(tier: $tier, a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            assert_eq!(a.len(), out.len());
            $trig::<$t, $f, false, true>(tier, a, unit, &mut [], out);
        }
        #[doc = concat!("`sin[i] = sin(a[i])`, `cos[i] = cos(a[i])` in one pass (one ",
            "reduction per element); the same bits as [`", stringify!($sin), "`] and [`",
            stringify!($cos), "`].\n\n# Panics\nIf `sin.len()` or `cos.len()` differs from `a.len()`.")]
        pub fn $sc(a: &[$t], unit: $crate::circle::Angle, sin: &mut [$t], cos: &mut [$t]) {
            $sc_with($best, a, unit, sin, cos);
        }
        #[doc = concat!("[`", stringify!($sc), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `sin.len()` or `cos.len()` differs from `a.len()`.")]
        pub fn $sc_with(
            tier: $tier,
            a: &[$t],
            unit: $crate::circle::Angle,
            sin: &mut [$t],
            cos: &mut [$t],
        ) {
            assert!(
                a.len() == sin.len() && a.len() == cos.len(),
                concat!(stringify!($sc), ": lengths {} {} {}"),
                a.len(),
                sin.len(),
                cos.len()
            );
            $trig::<$t, $f, true, true>(tier, a, unit, sin, cos);
        }
    };
    (@wrap $tier:ty, $best:expr, $wrap:ident, $t:ty, $name:ident, $with:ident) => {
        #[doc = concat!("`out[i]` = `a[i]` wrapped into `[-T/2, T/2)` for the turn `T` of `unit` ",
            "(`", stringify!($t), "`): degrees `[-180, 180)`, turns `[-0.5, 0.5)`, half turns ",
            "`[-1, 1)`, gon `[-200, 200)`, radians `[-pi, pi)`. `fmod` semantics plus one ",
            "correction: `180 -> -180`, `-180` stays, `-0` stays `-0`, `+-inf` and NaN give NaN.\n\n",
            "**Exact** (bit for bit `x - k*T`) for degrees, turns, half turns and gon at every ",
            "magnitude; radians round once (`x - 2*pi*m` within 0.5 + 2^-20 ulp). The same bits ",
            "on every tier.\n\n# Panics\nIf `a.len() != out.len()`.")]
        pub fn $name(a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            $with($best, a, unit, out);
        }
        #[doc = concat!("[`", stringify!($name), "`] with a tier resolved once.\n\n",
            "# Panics\nIf `a.len() != out.len()`.")]
        pub fn $with(tier: $tier, a: &[$t], unit: $crate::circle::Angle, out: &mut [$t]) {
            assert_eq!(a.len(), out.len());
            $wrap::<$t>(tier, a, unit, out);
        }
    };
}
pub(crate) use circle_api;

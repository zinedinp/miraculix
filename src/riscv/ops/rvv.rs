//! Base RVV 1.0 slice ops. Token: [`Rvv`].
//!
//! `core::arch::riscv64` has no stable vector intrinsics, so every body is an
//! `asm!` loop strip-mined with `vsetvli` (LMUL 4), correct for any VLEN.
//! All vector registers are declared clobbered.
//!
//! These cover what a kernel needs beyond conversions: elementwise
//! add/mul/FMA, reductions, compare + select-by-index, a widening `i8` dot
//! product, the `f32` dot product, `u16` dequantising and the sliding dot. Names and NaN rules match `x86::reduce` where both exist.
//!
//! Integer row kernels with scalar weights (`vmacc.vx`, wrapping `i32`):
//! [`Rvv::weighted_sum2_i32`] / [`Rvv::weighted_sum3_i32`] (filters across
//! rows, such as vertical resampling) and [`Rvv::split_affine3_i32`] (one
//! output row of a 3x3 fixed-point matrix with offsets, a shift and a clamp,
//! such as a colour matrix).

use core::arch::asm;

use super::super::{Feature, FeatureSet};
use crate::formats::bfp::{BFP_ROW, BfpElem};
use crate::reduce_common::{EXP_HI, EXP_LO, LN2_HI, LN2_LO, LOG2E, P};

/// Proof that the `V` extension is available. Zero-sized, `Copy`.
#[derive(Debug, Clone, Copy)]
pub struct Rvv(());

macro_rules! rvv_asm {
    ($($tt:tt)*) => {
        asm!($($tt)*,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
            out("v30") _, out("v31") _,
            options(nostack))
    };
}

impl Rvv {
    /// `None` if the CPU lacks `V`.
    pub fn detect() -> Option<Self> {
        Self::from_features(crate::riscv::detect_features())
    }

    /// From a raw feature bitset.
    pub fn from_features(set: FeatureSet) -> Option<Self> {
        set.contains(Feature::V).then_some(Rvv(()))
    }
}

macro_rules! binop {
    ($(#[$m:meta])* $name:ident, $t:ty, $ew:literal, $shift:literal, $vop:literal) => {
        $(#[$m])*
        ///
        /// # Panics
        /// If the three slices differ in length.
        pub fn $name(self, a: &[$t], b: &[$t], out: &mut [$t]) {
            assert!(a.len() == b.len() && b.len() == out.len());
            let (mut pa, mut pb, mut po, mut n) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len());
            if n == 0 {
                return;
            }
            // SAFETY: token proves V; each slice has `n` elements.
            unsafe {
                rvv_asm!(
                    ".option push",
                    ".option arch, +v",
                    "2:",
                    concat!("vsetvli {vl}, {n}, ", $ew, ", m4, ta, ma"),
                    concat!("vle", $shift, ".v v8, ({a})"),
                    concat!("vle", $shift, ".v v12, ({b})"),
                    concat!($vop, " v8, v8, v12"),
                    concat!("vse", $shift, ".v v8, ({o})"),
                    "sub {n}, {n}, {vl}",
                    "slli {t}, {vl}, 2",
                    "add {a}, {a}, {t}",
                    "add {b}, {b}, {t}",
                    "add {o}, {o}, {t}",
                    "bnez {n}, 2b",
                    ".option pop",
                    a = inout(reg) pa, b = inout(reg) pb, o = inout(reg) po, n = inout(reg) n,
                    vl = out(reg) _, t = out(reg) _
                );
            }
            let _ = (pa, pb, po, n);
        }
    };
}

impl Rvv {
    binop!(
        /// `out[i] = a[i] + b[i]` (`vfadd.vv`).
        add_f32,
        f32,
        "e32",
        "32",
        "vfadd.vv"
    );
    binop!(
        /// `out[i] = a[i] - b[i]` (`vfsub.vv`).
        sub_f32,
        f32,
        "e32",
        "32",
        "vfsub.vv"
    );
    binop!(
        /// `out[i] = a[i] * b[i]` (`vfmul.vv`).
        mul_f32,
        f32,
        "e32",
        "32",
        "vfmul.vv"
    );
    binop!(
        /// `out[i] = a[i] + b[i]`, wrapping (`vadd.vv`).
        add_i32,
        i32,
        "e32",
        "32",
        "vadd.vv"
    );

    /// `out[i] = a[i] * b[i] + c[i]`, fused (`vfmacc.vv`).
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn fmadd_f32(self, a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
        assert!(a.len() == b.len() && b.len() == c.len() && c.len() == out.len());
        let (mut pa, mut pb, mut pc, mut po, mut n) = (
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            out.as_mut_ptr(),
            a.len(),
        );
        if n == 0 {
            return;
        }
        // SAFETY: token proves V; each slice has `n` elements.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({a})",
                "vle32.v v12, ({b})",
                "vle32.v v16, ({c})",
                "vfmacc.vv v16, v8, v12",
                "vse32.v v16, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {a}, {a}, {t}",
                "add {b}, {b}, {t}",
                "add {c}, {c}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                a = inout(reg) pa, b = inout(reg) pb, c = inout(reg) pc, o = inout(reg) po,
                n = inout(reg) n, vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (pa, pb, pc, po, n);
    }

    /// Sum of all elements (`vfredusum`, unordered: tier-dependent order). NaN propagates.
    pub fn reduce_sum_f32(self, a: &[f32]) -> f32 {
        let (mut p, mut n) = (a.as_ptr(), a.len());
        if n == 0 {
            return 0.0;
        }
        let r: u32;
        // SAFETY: token proves V; reads `n` f32.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m1, ta, ma",
                "vmv.v.i v24, 0",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({p})",
                "vfredusum.vs v24, v8, v24",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p}, {p}, {t}",
                "bnez {n}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s {r}, v24",
                ".option pop",
                p = inout(reg) p, n = inout(reg) n, vl = out(reg) _, t = out(reg) _, r = out(reg) r
            );
        }
        let _ = (p, n);
        f32::from_bits(r)
    }

    /// Largest element, NaN ignored (`vfredmax`); `-inf` if there is none.
    pub fn reduce_max_f32(self, a: &[f32]) -> f32 {
        let (mut p, mut n) = (a.as_ptr(), a.len());
        if n == 0 {
            return f32::NEG_INFINITY;
        }
        let r: u32;
        // SAFETY: as above. `vfredmax` follows IEEE maximumNumber: a NaN lane
        // loses to a number; it returns NaN only if the accumulator is NaN.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m1, ta, ma",
                "vmv.v.x v24, {init}",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({p})",
                "vfredmax.vs v24, v8, v24",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p}, {p}, {t}",
                "bnez {n}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s {r}, v24",
                ".option pop",
                p = inout(reg) p, n = inout(reg) n, vl = out(reg) _, t = out(reg) _,
                init = in(reg) f32::NEG_INFINITY.to_bits(), r = out(reg) r
            );
        }
        let _ = (p, n);
        let r = f32::from_bits(r);
        if r.is_nan() { f32::NEG_INFINITY } else { r }
    }

    /// Smallest element, NaN ignored (`vfredmin`); `+inf` if there is none.
    pub fn reduce_min_f32(self, a: &[f32]) -> f32 {
        let (mut p, mut n) = (a.as_ptr(), a.len());
        if n == 0 {
            return f32::INFINITY;
        }
        let r: u32;
        // SAFETY: as above.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m1, ta, ma",
                "vmv.v.x v24, {init}",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({p})",
                "vfredmin.vs v24, v8, v24",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p}, {p}, {t}",
                "bnez {n}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s {r}, v24",
                ".option pop",
                p = inout(reg) p, n = inout(reg) n, vl = out(reg) _, t = out(reg) _,
                init = in(reg) f32::INFINITY.to_bits(), r = out(reg) r
            );
        }
        let _ = (p, n);
        let r = f32::from_bits(r);
        if r.is_nan() { f32::INFINITY } else { r }
    }

    /// First index of the largest element and its value, NaN ignored.
    /// `None` if the slice is empty or all NaN.
    pub fn argmax_f32(self, a: &[f32]) -> Option<(usize, f32)> {
        let m = self.reduce_max_f32(a);
        let (mut p, mut n) = (a.as_ptr(), a.len());
        if n == 0 {
            return None;
        }
        let found: isize;
        // SAFETY: token proves V; reads at most `n` f32. `base` counts consumed elements.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "li {base}, 0",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({p})",
                "vmv.v.x v16, {m}",
                "vmfeq.vv v0, v8, v16",
                "vfirst.m {t}, v0",
                "bgez {t}, 3f",
                "sub {n}, {n}, {vl}",
                "add {base}, {base}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p}, {p}, {t}",
                "bnez {n}, 2b",
                "li {t}, -1",
                "3:",
                "mv {r}, {t}",
                "bltz {t}, 4f",
                "add {r}, {t}, {base}",
                "4:",
                ".option pop",
                p = inout(reg) p, n = inout(reg) n, vl = out(reg) _, t = out(reg) _,
                base = out(reg) _, m = in(reg) m.to_bits(), r = out(reg) found
            );
        }
        let _ = (p, n);
        (found >= 0).then_some((found as usize, m))
    }

    /// Writes the indices of all `a[i] > threshold` to `out`, ascending, and
    /// returns how many (`vmfgt` + `vcompress`). NaN never matches.
    ///
    /// # Panics
    /// If `out.len() < a.len()`.
    pub fn compress_gt_f32(self, a: &[f32], threshold: f32, out: &mut [u32]) -> usize {
        assert!(out.len() >= a.len(), "out must hold a.len() indices");
        let (mut p, mut o, mut n) = (a.as_ptr(), out.as_mut_ptr(), a.len());
        if n == 0 {
            return 0;
        }
        let total: usize;
        // SAFETY: token proves V; writes at most `a.len()` u32 into `out`.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "li {base}, 0",
                "li {total}, 0",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v8, ({p})",
                "vmv.v.x v20, {thr}",
                "vmflt.vv v0, v20, v8",
                "vid.v v12",
                "vadd.vx v12, v12, {base}",
                "vcompress.vm v16, v12, v0",
                "vcpop.m {c}, v0",
                "vsetvli zero, {c}, e32, m4, ta, ma",
                "vse32.v v16, ({o})",
                "add {total}, {total}, {c}",
                "slli {c}, {c}, 2",
                "add {o}, {o}, {c}",
                "add {base}, {base}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p}, {p}, {t}",
                "sub {n}, {n}, {vl}",
                "bnez {n}, 2b",
                ".option pop",
                p = inout(reg) p, o = inout(reg) o, n = inout(reg) n, vl = out(reg) _,
                t = out(reg) _, c = out(reg) _, base = out(reg) _, total = out(reg) total,
                thr = in(reg) threshold.to_bits()
            );
        }
        let _ = (p, o, n);
        total
    }

    /// The `k = idx.len()` largest elements, NaN ignored, descending, ties to
    /// the lower index. See `x86::reduce::topk_f32`.
    ///
    /// # Panics
    /// If `idx.len() != val.len()`.
    pub fn topk_f32(self, a: &[f32], idx: &mut [u32], val: &mut [f32]) -> usize {
        crate::reduce_common::topk_with(a, idx, val, |c, t, b| self.compress_gt_f32(c, t, b))
    }

    /// Dot product of two `i8` slices into `i32` (`vwmul` + `vwredsum`). Wraps on overflow.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn dot_i8_i32(self, a: &[i8], b: &[i8]) -> i32 {
        assert_eq!(a.len(), b.len());
        let (mut pa, mut pb, mut n) = (a.as_ptr(), b.as_ptr(), a.len());
        if n == 0 {
            return 0;
        }
        let r: isize;
        // SAFETY: token proves V; reads `n` i8 from each.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m1, ta, ma",
                "vmv.v.i v24, 0",
                "2:",
                "vsetvli {vl}, {n}, e8, m2, ta, ma",
                "vle8.v v8, ({a})",
                "vle8.v v10, ({b})",
                "vwmul.vv v16, v8, v10",
                "vsetvli zero, {vl}, e16, m4, ta, ma",
                "vwredsum.vs v24, v16, v24",
                "sub {n}, {n}, {vl}",
                "add {a}, {a}, {vl}",
                "add {b}, {b}, {vl}",
                "bnez {n}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s {r}, v24",
                ".option pop",
                a = inout(reg) pa, b = inout(reg) pb, n = inout(reg) n, vl = out(reg) _,
                t = out(reg) _, r = out(reg) r
            );
        }
        let _ = (pa, pb, n);
        r as i32
    }
}

impl Rvv {
    /// Dot product `sum(a[i] * b[i])`: fused per lane across the strips
    /// (`vfmacc.vv`, tail undisturbed), then `vfredusum` (unordered, so the
    /// last bits depend on VLEN). NaN and inf propagate.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn dot_f32(self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let (mut pa, mut pb, mut n) = (a.as_ptr(), b.as_ptr(), a.len());
        if n == 0 {
            return 0.0;
        }
        let r: u32;
        // SAFETY: token proves V; reads `n` f32 from each.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m4, ta, ma",
                "vmv.v.i v8, 0",
                "2:",
                // `tu`: a short last strip keeps the other lanes' sums.
                "vsetvli {vl}, {n}, e32, m4, tu, ma",
                "vle32.v v16, ({a})",
                "vle32.v v20, ({b})",
                "vfmacc.vv v8, v16, v20",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {a}, {a}, {t}",
                "add {b}, {b}, {t}",
                "bnez {n}, 2b",
                "vsetvli {t}, zero, e32, m4, ta, ma",
                "vmv.s.x v24, zero",
                "vfredusum.vs v24, v8, v24",
                "vmv.x.s {r}, v24",
                ".option pop",
                a = inout(reg) pa, b = inout(reg) pb, n = inout(reg) n, vl = out(reg) _,
                t = out(reg) _, r = out(reg) r
            );
        }
        let _ = (pa, pb, n);
        f32::from_bits(r)
    }

    /// `out[i] = a * q[i] + b`, `q[i]` an unsigned 16-bit integer: widened
    /// exactly (`vfwcvt.f.xu.v`), then multiplied and added with two roundings,
    /// as the portable code does.
    ///
    /// # Panics
    /// If `q.len() != out.len()`.
    pub fn affine_u16_f32(self, q: &[u16], a: f32, b: f32, out: &mut [f32]) {
        assert_eq!(q.len(), out.len());
        let (mut pq, mut po, mut n) = (q.as_ptr(), out.as_mut_ptr(), q.len());
        if n == 0 {
            return;
        }
        // SAFETY: token proves V; reads `n` u16, writes `n` f32.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m4, ta, ma",
                "vmv.v.x v24, {a}",
                "vmv.v.x v28, {b}",
                "2:",
                "vsetvli {vl}, {n}, e16, m2, ta, ma",
                "vle16.v v8, ({q})",
                "vfwcvt.f.xu.v v16, v8",
                // Same SEW/LMUL ratio, so `vl` stays.
                "vsetvli zero, zero, e32, m4, ta, ma",
                "vfmul.vv v16, v16, v24",
                "vfadd.vv v16, v16, v28",
                "vse32.v v16, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 1",
                "add {q}, {q}, {t}",
                "slli {t}, {vl}, 2",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                q = inout(reg) pq, o = inout(reg) po, n = inout(reg) n, a = in(reg) a.to_bits(),
                b = in(reg) b.to_bits(), vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (pq, po, n);
    }

    /// `out[i] = (a[i] * (den - num) + b[i] * num) / den` rounded to the
    /// nearest (halves up), same contract as `x86::reduce::lerp_u8`: bytes
    /// widened to `f32` at LMUL 4 (`vzext.vf4`), blended, divided, truncated
    /// and narrowed back. Exact.
    ///
    /// # Panics
    /// If the lengths differ, `den` is 0 or over 32767, or `num > den`.
    pub fn lerp_u8(self, a: &[u8], b: &[u8], num: u16, den: u16, out: &mut [u8]) {
        crate::reduce_common::lerp_check(a, b, num, den, out);
        let [wa, wb, d, d2] = crate::reduce_common::lerp_operands(num, den);
        let (mut pa, mut pb, mut po, mut n) = (a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), out.len());
        if n == 0 {
            return;
        }
        // SAFETY: token proves V; `lerp_check` makes the three lengths `n`; reads
        // `n` bytes of `a` and `b`, writes `n` bytes of `out`.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {t}, zero, e32, m4, ta, ma",
                "vmv.v.x v12, {wa}",
                "vmv.v.x v20, {wb}",
                "vmv.v.x v24, {d}",
                "vmv.v.x v28, {d2}",
                "2:",
                "vsetvli {vl}, {n}, e8, m1, ta, ma",
                "vle8.v v1, ({a})",
                "vle8.v v2, ({b})",
                // e8/m1, e16/m2 and e32/m4 share the SEW/LMUL ratio, so `vl` stays.
                "vsetvli zero, zero, e32, m4, ta, ma",
                "vzext.vf4 v4, v1",
                "vzext.vf4 v8, v2",
                "vfcvt.f.xu.v v4, v4",
                "vfcvt.f.xu.v v8, v8",
                "vfmul.vv v4, v4, v12",
                "vfmul.vv v8, v8, v20",
                "vfadd.vv v4, v4, v8",
                "vfadd.vv v4, v4, v4",
                "vfadd.vv v4, v4, v24",
                "vfdiv.vv v4, v4, v28",
                "vfcvt.rtz.xu.f.v v4, v4",
                "vsetvli zero, zero, e16, m2, ta, ma",
                "vnsrl.wi v16, v4, 0",
                "vsetvli zero, zero, e8, m1, ta, ma",
                "vnsrl.wi v1, v16, 0",
                "vse8.v v1, ({o})",
                "sub {n}, {n}, {vl}",
                "add {a}, {a}, {vl}",
                "add {b}, {b}, {vl}",
                "add {o}, {o}, {vl}",
                "bnez {n}, 2b",
                ".option pop",
                a = inout(reg) pa, b = inout(reg) pb, o = inout(reg) po, n = inout(reg) n,
                wa = in(reg) wa.to_bits(), wb = in(reg) wb.to_bits(), d = in(reg) d.to_bits(),
                d2 = in(reg) d2.to_bits(), vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (pa, pb, po, n);
    }

    /// `out[i] = sum_k(signal[i + k] * taps[k])`, same contract as
    /// `x86::reduce::sliding_dot_f32`: strip-mined across the outputs, each
    /// tap broadcast and fused into the whole strip (`vfmacc.vv`), k ascending.
    /// NaN and inf propagate.
    ///
    /// # Panics
    /// If `out` is not empty and `signal.len() + 1 < out.len() + taps.len()`.
    pub fn sliding_dot_f32(self, signal: &[f32], taps: &[f32], out: &mut [f32]) {
        crate::reduce_common::sliding_check(signal, taps, out);
        let (mut ps, mut po, mut n) = (signal.as_ptr(), out.as_mut_ptr(), out.len());
        if n == 0 {
            return;
        }
        // SAFETY: token proves V; `sliding_check` keeps `signal[i..i + taps.len()]`
        // in bounds for every `i < n`; writes `n` f32 and reads `taps.len()` taps.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vmv.v.i v8, 0",
                "mv {s}, {ps}",
                "mv {tp}, {taps}",
                "mv {k}, {nt}",
                "beqz {k}, 4f",
                "3:",
                "lw {t}, 0({tp})",
                "vle32.v v16, ({s})",
                "vmv.v.x v20, {t}",
                "vfmacc.vv v8, v20, v16",
                "addi {s}, {s}, 4",
                "addi {tp}, {tp}, 4",
                "addi {k}, {k}, -1",
                "bnez {k}, 3b",
                "4:",
                "vse32.v v8, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {ps}, {ps}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                ps = inout(reg) ps, o = inout(reg) po, n = inout(reg) n,
                taps = in(reg) taps.as_ptr(), nt = in(reg) taps.len(), vl = out(reg) _,
                s = out(reg) _, tp = out(reg) _, k = out(reg) _, t = out(reg) _
            );
        }
        let _ = (ps, po, n);
    }
}

impl Rvv {
    /// `out[i] = exp(a[i])`, an approximation. Same algorithm, constants and
    /// contract as `x86::reduce::exp_f32`: relative error <= 3e-7 for inputs in
    /// `[-87.3, 88.7]`, `0` below `-87.33655`, `+inf` above `88.72283`, NaN
    /// stays NaN. The polynomial is fused (`vfmadd`/`vfnmsac`), so the last bit
    /// can differ from the portable scalar path.
    ///
    /// # Panics
    /// If `a.len() != out.len()`.
    pub fn exp_f32(self, a: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), out.len());
        let (mut pa, mut po, mut n) = (a.as_ptr(), out.as_mut_ptr(), a.len());
        if n == 0 {
            return;
        }
        // The scalar operands as bit patterns, loaded with `lw` and broadcast with `vmv.v.x`:
        // no float registers, so the same code builds for soft-float targets.
        let c: [u32; 13] = [
            EXP_LO.to_bits(),
            EXP_HI.to_bits(),
            f32::INFINITY.to_bits(),
            1.0f32.to_bits(),
            LOG2E.to_bits(),
            LN2_HI.to_bits(),
            LN2_LO.to_bits(),
            P[0].to_bits(),
            P[1].to_bits(),
            P[2].to_bits(),
            P[3].to_bits(),
            P[4].to_bits(),
            P[5].to_bits(),
        ];
        // SAFETY: token proves V; reads and writes `n` f32, reads the 13 words of `c`.
        // Note the rounding:
        // `vfcvt.x.f.v` uses `frm` (nearest even by default, as `asm!` code
        // must assume the ABI default).
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                // lo v28, hi v30, inf v6, one v4, log2e v2, for every element of every trip.
                "vsetvli {t}, zero, e32, m2, ta, ma",
                "lw {t}, 0({c})",
                "vmv.v.x v28, {t}",
                "lw {t}, 4({c})",
                "vmv.v.x v30, {t}",
                "lw {t}, 8({c})",
                "vmv.v.x v6, {t}",
                "lw {t}, 12({c})",
                "vmv.v.x v4, {t}",
                "lw {t}, 16({c})",
                "vmv.v.x v2, {t}",
                "2:",
                "vsetvli {vl}, {n}, e32, m2, ta, ma",
                "vle32.v v8, ({a})",
                "vfmax.vv v10, v8, v28",
                "vfmin.vv v10, v10, v30",
                "vfmul.vv v12, v10, v2",
                "vfcvt.x.f.v v12, v12",
                "vfcvt.f.x.v v14, v12",
                "vmv.v.v v16, v10",
                "lw {t}, 20({c})",
                "vmv.v.x v24, {t}",
                "vfnmsac.vv v16, v24, v14",
                "lw {t}, 24({c})",
                "vmv.v.x v24, {t}",
                "vfnmsac.vv v16, v24, v14",
                "lw {t}, 28({c})",
                "vmv.v.x v18, {t}",
                "lw {t}, 32({c})",
                "vmv.v.x v20, {t}",
                "vfmadd.vv v18, v16, v20",
                "lw {t}, 36({c})",
                "vmv.v.x v20, {t}",
                "vfmadd.vv v18, v16, v20",
                "lw {t}, 40({c})",
                "vmv.v.x v20, {t}",
                "vfmadd.vv v18, v16, v20",
                "lw {t}, 44({c})",
                "vmv.v.x v20, {t}",
                "vfmadd.vv v18, v16, v20",
                "lw {t}, 48({c})",
                "vmv.v.x v20, {t}",
                "vfmadd.vv v18, v16, v20",
                "vfmul.vv v22, v16, v16",
                "vfadd.vv v20, v16, v4",
                "vfmacc.vv v20, v18, v22",
                "vsra.vi v24, v12, 1",
                "vsub.vv v26, v12, v24",
                "li {t}, 127",
                "vadd.vx v24, v24, {t}",
                "vadd.vx v26, v26, {t}",
                "vsll.vi v24, v24, 23",
                "vsll.vi v26, v26, 23",
                "vfmul.vv v20, v20, v24",
                "vfmul.vv v20, v20, v26",
                "vmflt.vv v0, v8, v28",
                "vmerge.vim v20, v20, 0, v0",
                "vmflt.vv v0, v30, v8",
                "vmerge.vvm v20, v20, v6, v0",
                "vmfne.vv v0, v8, v8",
                "vmerge.vvm v20, v20, v8, v0",
                "vse32.v v20, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {a}, {a}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                a = inout(reg) pa, o = inout(reg) po, n = inout(reg) n, vl = out(reg) _, t = out(reg) _,
                c = in(reg) c.as_ptr()
            );
        }
        let _ = (pa, po, n);
    }
}

/// One BFP_B row (16 values) per call. `LOAD` leaves the 16 `f32` bit patterns
/// in `v8` (e32, m4, vl 16). The rest follows `bfp_simd::row_scalar` step for
/// step; `PACK` narrows the codes in `v24` and stores `row_bytes` bytes.
macro_rules! bfp_row {
    ($name:ident, $load:expr, $bits:literal, $shift:literal, $rnd:literal, $limit:literal, $pack:expr) => {
        /// # Safety
        /// `V` available; `s` has 16 source values, `e` one byte, `o` the row's data bytes.
        unsafe fn $name(s: *const u8, e: *mut u8, o: *mut u8) {
            unsafe {
                rvv_asm!(
                    ".option push",
                    ".option arch, +v",
                    $load,
                    "vsrl.vi v12, v8, 23",
                    "li {t}, 255",
                    "vand.vx v12, v12, {t}",
                    "vmv.s.x v24, zero",
                    "vredmaxu.vs v24, v12, v24",
                    "vmv.x.s {sh}, v24",
                    "sb {sh}, 0({e})",
                    "vrsub.vx v16, v12, {sh}",
                    "li {t}, 31",
                    "vminu.vx v16, v16, {t}",
                    "li {t}, 0x7fffff",
                    "vand.vx v20, v8, {t}",
                    "li {t}, 0x800000",
                    "vor.vx v20, v20, {t}",
                    "vsrl.vv v20, v20, v16",
                    concat!("li {t}, ", $shift),
                    "vsrl.vx v28, v20, {t}",
                    "vand.vi v28, v28, 1",
                    "vadd.vv v20, v20, v28",
                    concat!("li {t}, ", $rnd),
                    "vadd.vx v20, v20, {t}",
                    concat!("li {t}, ", $shift),
                    "vsrl.vx v20, v20, {t}",
                    concat!("li {t}, ", $limit),
                    "vminu.vx v20, v20, {t}",
                    "vmsne.vi v0, v12, 0",
                    "vmsne.vi v1, v20, 0",
                    "vmand.mm v0, v0, v1",
                    "vsrl.vi v28, v8, 31",
                    concat!("li {t}, ", $bits),
                    "vsll.vx v28, v28, {t}",
                    "vor.vv v20, v20, v28",
                    "vmv.v.i v24, 0",
                    "vmerge.vvm v24, v24, v20, v0",
                    $pack,
                    ".option pop",
                    s = in(reg) s, e = in(reg) e, o = in(reg) o, t = out(reg) _, sh = out(reg) _
                );
            }
        }
    };
}

macro_rules! load_f32 {
    () => {
        "vsetivli zero, 16, e32, m4, ta, ma\nvle32.v v8, ({s})"
    };
}
macro_rules! load_bf16 {
    () => {
        "vsetivli zero, 16, e16, m2, ta, ma\nvle16.v v16, ({s})\nvsetivli zero, 16, e32, m4, ta, ma\nvzext.vf2 v8, v16\nvsll.vi v8, v8, 16"
    };
}
// Narrow the 16 codes in v24 (e32) to 16 bytes in v12.
macro_rules! narrow_to_bytes {
    () => {
        "vsetivli zero, 16, e16, m2, ta, ma\nvnsrl.wi v16, v24, 0\nvsetivli zero, 16, e8, m1, ta, ma\nvnsrl.wi v12, v16, 0\n"
    };
}
macro_rules! pack7 {
    () => {
        concat!(narrow_to_bytes!(), "vse8.v v12, ({o})")
    };
}
macro_rules! pack3 {
    () => {
        concat!(
            narrow_to_bytes!(),
            "vsetivli zero, 8, e16, m1, ta, ma\nli {t}, 15\nvand.vx v14, v12, {t}\nvsrl.vi v15, v12, 4\n",
            "li {t}, 240\nvand.vx v15, v15, {t}\nvor.vv v14, v14, v15\n",
            "vsetivli zero, 8, e8, mf2, ta, ma\nvnsrl.wi v16, v14, 0\nvse8.v v16, ({o})"
        )
    };
}
macro_rules! pack1 {
    () => {
        concat!(
            narrow_to_bytes!(),
            "vsetivli zero, 4, e32, m1, ta, ma\nvand.vi v14, v12, 3\n",
            "li {t}, 12\nvsrl.vi v15, v12, 6\nvand.vx v15, v15, {t}\n",
            "li {t}, 48\nvsrl.vi v16, v12, 12\nvand.vx v16, v16, {t}\n",
            "li {t}, 192\nvsrl.vi v17, v12, 18\nvand.vx v17, v17, {t}\n",
            "vor.vv v14, v14, v15\nvor.vv v16, v16, v17\nvor.vv v14, v14, v16\n",
            "vsetivli zero, 4, e16, mf2, ta, ma\nvnsrl.wi v18, v14, 0\n",
            "vsetivli zero, 4, e8, mf4, ta, ma\nvnsrl.wi v19, v18, 0\nvse8.v v19, ({o})"
        )
    };
}

bfp_row!(row_m7_f32, load_f32!(), "7", "17", "65535", "127", pack7!());
bfp_row!(row_m3_f32, load_f32!(), "3", "21", "1048575", "7", pack3!());
bfp_row!(row_m1_f32, load_f32!(), "1", "23", "4194303", "1", pack1!());
bfp_row!(
    row_m7_bf16,
    load_bf16!(),
    "7",
    "17",
    "65535",
    "127",
    pack7!()
);
bfp_row!(
    row_m3_bf16,
    load_bf16!(),
    "3",
    "21",
    "1048575",
    "7",
    pack3!()
);
bfp_row!(
    row_m1_bf16,
    load_bf16!(),
    "1",
    "23",
    "4194303",
    "1",
    pack1!()
);

impl Rvv {
    /// Encodes `f32` rows as Tenstorrent `BFP_B` (see [`crate::formats::bfp`]);
    /// bit-exact with the portable encoder. One row (16 values) per loop trip.
    ///
    /// # Panics
    /// If `src.len()` is not a multiple of 16, or `exps` / `data` have the wrong length.
    pub fn bfp_encode_rows(self, elem: BfpElem, src: &[f32], exps: &mut [u8], data: &mut [u8]) {
        let rb = elem.row_bytes();
        assert_eq!(src.len() % BFP_ROW, 0);
        assert!(exps.len() == src.len() / BFP_ROW && data.len() == exps.len() * rb);
        for (r, e) in exps.iter_mut().enumerate() {
            let s = src[r * BFP_ROW..][..BFP_ROW].as_ptr() as *const u8;
            let d = data[r * rb..][..rb].as_mut_ptr();
            // SAFETY: token proves V; `s` has 16 `f32`, `d` has `rb` bytes.
            unsafe {
                match elem {
                    BfpElem::M7 => row_m7_f32(s, e, d),
                    BfpElem::M3 => row_m3_f32(s, e, d),
                    BfpElem::M1 => row_m1_f32(s, e, d),
                }
            }
        }
    }

    /// Token-taking [`crate::formats::bfp::bfp_decode_rows`] (portable decoder).
    pub fn bfp_decode_rows(self, elem: BfpElem, exps: &[u8], data: &[u8], out: &mut [f32]) {
        crate::formats::bfp::bfp_decode_rows(elem, exps, data, out);
    }

    /// Token-taking [`crate::formats::bfp::bfp_decode_rows_bf16`] (portable decoder).
    pub fn bfp_decode_rows_bf16(self, elem: BfpElem, exps: &[u8], data: &[u8], out: &mut [u16]) {
        crate::formats::bfp::bfp_decode_rows_bf16(elem, exps, data, out);
    }

    /// Token-taking [`crate::formats::bfp::bfp_decode_rows_tensix`] (portable decoder).
    pub fn bfp_decode_rows_tensix(self, elem: BfpElem, exps: &[u8], data: &[u8], out: &mut [u16]) {
        crate::formats::bfp::bfp_decode_rows_tensix(elem, exps, data, out);
    }

    /// Token-taking [`crate::formats::bfp::bfp_decode_rows_tensix_f32`] (portable decoder).
    pub fn bfp_decode_rows_tensix_f32(
        self,
        elem: BfpElem,
        exps: &[u8],
        data: &[u8],
        out: &mut [f32],
    ) {
        crate::formats::bfp::bfp_decode_rows_tensix_f32(elem, exps, data, out);
    }

    /// [`Self::bfp_encode_rows`] for bfloat16 input (`u16` bit patterns).
    ///
    /// # Panics
    /// If `src.len()` is not a multiple of 16, or `exps` / `data` have the wrong length.
    pub fn bfp_encode_rows_bf16(
        self,
        elem: BfpElem,
        src: &[u16],
        exps: &mut [u8],
        data: &mut [u8],
    ) {
        let rb = elem.row_bytes();
        assert_eq!(src.len() % BFP_ROW, 0);
        assert!(exps.len() == src.len() / BFP_ROW && data.len() == exps.len() * rb);
        for (r, e) in exps.iter_mut().enumerate() {
            let s = src[r * BFP_ROW..][..BFP_ROW].as_ptr() as *const u8;
            let d = data[r * rb..][..rb].as_mut_ptr();
            // SAFETY: token proves V; `s` has 16 `u16`, `d` has `rb` bytes.
            unsafe {
                match elem {
                    BfpElem::M7 => row_m7_bf16(s, e, d),
                    BfpElem::M3 => row_m3_bf16(s, e, d),
                    BfpElem::M1 => row_m1_bf16(s, e, d),
                }
            }
        }
    }
}

/// One output row of [`Rvv::split_affine3_i32`]: a 3-input affine map in
/// two-part fixed point, each coefficient split into a `high` and a `low`
/// part (`a = high * 2^low_shift + low`), so the sums of products stay in
/// `i32` where one-part coefficients with that many fractional bits would
/// overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SplitAffineRow {
    /// High parts of the three coefficients.
    pub high: [i32; 3],
    /// Low parts of the three coefficients.
    pub low: [i32; 3],
    /// Offset of the high sum (a rounding half included, if wanted).
    pub c: i32,
    /// Offset of the low sum.
    pub c_low: i32,
    /// Arithmetic right shift of the low sum before it joins the high sum
    /// (taken mod 32).
    pub low_shift: u32,
    /// Arithmetic right shift of the joined sum (taken mod 32).
    pub shift: u32,
    /// Lower clamp bound.
    pub min: i32,
    /// Upper clamp bound.
    pub max: i32,
}

impl SplitAffineRow {
    /// The scalar definition of one output of [`Rvv::split_affine3_i32`]
    /// (the reference its tests compare with, usable as a remainder or
    /// fallback path elsewhere).
    #[must_use]
    #[inline]
    pub const fn eval(&self, x: [i32; 3]) -> i32 {
        let (h, l) = (self.high, self.low);
        let high = self
            .c
            .wrapping_add(h[0].wrapping_mul(x[0]))
            .wrapping_add(h[1].wrapping_mul(x[1]))
            .wrapping_add(h[2].wrapping_mul(x[2]));
        let low = self
            .c_low
            .wrapping_add(l[0].wrapping_mul(x[0]))
            .wrapping_add(l[1].wrapping_mul(x[1]))
            .wrapping_add(l[2].wrapping_mul(x[2]));
        let v = high
            .wrapping_add(low.wrapping_shr(self.low_shift))
            .wrapping_shr(self.shift);
        let v = if v > self.max { self.max } else { v };
        if v < self.min { self.min } else { v }
    }
}

impl Rvv {
    /// `out[i] = w[0] * x[0][i] + w[1] * x[1][i]`, wrapping (`vmul.vx` +
    /// `vmacc.vx`, LMUL 8).
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn weighted_sum2_i32(self, x: [&[i32]; 2], w: [i32; 2], out: &mut [i32]) {
        let n = out.len();
        assert!(x[0].len() == n && x[1].len() == n);
        if n == 0 {
            return;
        }
        let (mut pa, mut pb, mut po, mut n) = (x[0].as_ptr(), x[1].as_ptr(), out.as_mut_ptr(), n);
        // SAFETY: token proves V; reads `n` i32 from each input, writes `n`.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "2:",
                "vsetvli {vl}, {n}, e32, m8, ta, ma",
                "vle32.v v8, ({a})",
                "vle32.v v16, ({b})",
                "vmul.vx v8, v8, {wa}",
                "vmacc.vx v8, {wb}, v16",
                "vse32.v v8, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {a}, {a}, {t}",
                "add {b}, {b}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                a = inout(reg) pa, b = inout(reg) pb, o = inout(reg) po, n = inout(reg) n,
                wa = in(reg) w[0], wb = in(reg) w[1], vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (pa, pb, po, n);
    }

    /// `out[i] = w[0] * x[0][i] + w[1] * x[1][i] + w[2] * x[2][i]`, wrapping
    /// (`vmul.vx` + two `vmacc.vx`, LMUL 4).
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn weighted_sum3_i32(self, x: [&[i32]; 3], w: [i32; 3], out: &mut [i32]) {
        let n = out.len();
        assert!(x.iter().all(|r| r.len() == n));
        if n == 0 {
            return;
        }
        let (mut p0, mut p1, mut p2, mut po, mut n) = (
            x[0].as_ptr(),
            x[1].as_ptr(),
            x[2].as_ptr(),
            out.as_mut_ptr(),
            n,
        );
        // SAFETY: token proves V; reads `n` i32 from each input, writes `n`.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v4, ({p0})",
                "vle32.v v8, ({p1})",
                "vle32.v v12, ({p2})",
                "vmul.vx v16, v4, {w0}",
                "vmacc.vx v16, {w1}, v8",
                "vmacc.vx v16, {w2}, v12",
                "vse32.v v16, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p0}, {p0}, {t}",
                "add {p1}, {p1}, {t}",
                "add {p2}, {p2}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                p0 = inout(reg) p0, p1 = inout(reg) p1, p2 = inout(reg) p2, o = inout(reg) po,
                n = inout(reg) n, w0 = in(reg) w[0], w1 = in(reg) w[1], w2 = in(reg) w[2],
                vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (p0, p1, p2, po, n);
    }

    /// One output row of a 3x3 fixed-point matrix, [`SplitAffineRow::eval`]
    /// for every `i`: with `H = c + sum high[j] x[j][i]` and
    /// `L = c_low + sum low[j] x[j][i]` (wrapping),
    /// `out[i] = clamp((H + (L >> low_shift)) >> shift, min, max)`, arithmetic
    /// shifts taken mod 32, the clamp as `max(min(v, max), min)` (`min` wins
    /// if `min > max`). Six `vmacc.vx`, `vsra`, `vmin`/`vmax`, LMUL 4.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn split_affine3_i32(self, row: &SplitAffineRow, x: [&[i32]; 3], out: &mut [i32]) {
        let n = out.len();
        assert!(x.iter().all(|r| r.len() == n));
        if n == 0 {
            return;
        }
        let ([h0, h1, h2], [l0, l1, l2]) = (row.high, row.low);
        let (mut p0, mut p1, mut p2, mut po, mut n) = (
            x[0].as_ptr(),
            x[1].as_ptr(),
            x[2].as_ptr(),
            out.as_mut_ptr(),
            n,
        );
        // SAFETY: token proves V; reads `n` i32 from each input, writes `n`.
        unsafe {
            rvv_asm!(
                ".option push",
                ".option arch, +v",
                "2:",
                "vsetvli {vl}, {n}, e32, m4, ta, ma",
                "vle32.v v4, ({p0})",
                "vle32.v v8, ({p1})",
                "vle32.v v12, ({p2})",
                // H = c + h0 x0 + h1 x1 + h2 x2
                "vmv.v.x v16, {c}",
                "vmacc.vx v16, {h0}, v4",
                "vmacc.vx v16, {h1}, v8",
                "vmacc.vx v16, {h2}, v12",
                // L = c_low + l0 x0 + l1 x1 + l2 x2
                "vmv.v.x v20, {cl}",
                "vmacc.vx v20, {l0}, v4",
                "vmacc.vx v20, {l1}, v8",
                "vmacc.vx v20, {l2}, v12",
                // (H + (L >> low_shift)) >> shift, clamped
                "vsra.vx v20, v20, {ls}",
                "vadd.vv v16, v16, v20",
                "vsra.vx v16, v16, {sh}",
                "vmin.vx v16, v16, {hi}",
                "vmax.vx v16, v16, {lo}",
                "vse32.v v16, ({o})",
                "sub {n}, {n}, {vl}",
                "slli {t}, {vl}, 2",
                "add {p0}, {p0}, {t}",
                "add {p1}, {p1}, {t}",
                "add {p2}, {p2}, {t}",
                "add {o}, {o}, {t}",
                "bnez {n}, 2b",
                ".option pop",
                p0 = inout(reg) p0, p1 = inout(reg) p1, p2 = inout(reg) p2, o = inout(reg) po,
                n = inout(reg) n, c = in(reg) row.c, cl = in(reg) row.c_low,
                h0 = in(reg) h0, h1 = in(reg) h1, h2 = in(reg) h2,
                l0 = in(reg) l0, l1 = in(reg) l1, l2 = in(reg) l2,
                ls = in(reg) row.low_shift, sh = in(reg) row.shift,
                hi = in(reg) row.max, lo = in(reg) row.min,
                vl = out(reg) _, t = out(reg) _
            );
        }
        let _ = (p0, p1, p2, po, n);
    }
}

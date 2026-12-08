//! Integrals of sampled data: trapezoid and Simpson sums (vector lanes, a
//! fixed order), and the cumulative trapezoid (a blocked prefix sum, a fixed
//! order too).
//!
//! # Summation order (the same on every tier and architecture)
//!
//! The samples are summed in **16 lanes**: element `j` of every block of 16
//! goes to lane `j`, whatever the vector width (AVX-512 holds the 16 lanes in
//! 2 vectors of `f64`, AVX in 4, SSE2 and Neon in 8, the scalar path in 16
//! variables). The lanes are then combined in a fixed scalar order and the
//! remaining `len % 16` elements added one by one. So every tier performs the
//! same additions in the same order: **bit-identical results everywhere**
//! (unlike `reduce_sum_f32`, whose order follows the vector width). `f32`
//! samples are summed in `f64` lanes and the result rounded once.
//!
//! # Compensated summation
//!
//! [`Summation::Compensated`](super::Summation) replaces every lane addition
//! by Knuth's two-sum (6 additions, no branch, exact error) and carries the
//! errors in a second set of lanes: the result is as if summed in about twice
//! the precision, error `<= 2u |S| + O(n u^2) sum |y|`. Plain summation has
//! the usual bound `(n/16 + 16) u sum |y|`. Compensation costs about 3x the
//! additions; for slices that stream from memory it is close to free.
//!
//! # Cumulative order
//!
//! `out[i] = out[i-1] + d[i]`, `d[i] = (h/2)(y[i-1] + y[i])`, is computed
//! in blocks of 16 increments (`cumulative_scan!`): each block's inclusive
//! prefix by a fixed log-step tree (Hillis-Steele: for `s` = 1, 2, 4, 8,
//! `v[j] += v[j - s]` for `j >= s`, all `j` at once), then `out = carry +
//! v[j]`, the carry being the block's last output; the last block is padded
//! with zeros. Every tier and the scalar path run exactly this order, so
//! the results are bit-identical everywhere. Error of `out[i]`: at most
//! `(i/16 + 5) u sum_{k<=i} |d[k]|` plain (`i/16` carries, 4 tree levels,
//! one add), where a sequential loop has `i u sum |d|`; compensated (every
//! addition a two-sum, errors carried) about `2u |out[i]|` plus `O(i u^2)`.

use super::Summation;
use crate::lanes::Elem;

/// The 16 lane sums and (compensated) their error terms.
pub(crate) type Sums = ([f64; 16], [f64; 16]);

/// Sums the first `len / 16 * 16` elements of `$a` into 16 lanes with
/// binding `B` (`f64` lanes, `16 % LANES == 0`).
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused_macros, reason = "expanded by the SIMD kernels too")
)]
macro_rules! lane_sums {
    ($($b:ident)::+ ; $COMP:ident; $a:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        const K: usize = 16 / L;
        let a = $a;
        let zero = b::splat(0.0);
        let (mut acc, mut err) = ([zero; K], [zero; K]);
        let mut i = 0;
        while i + 16 <= a.len() {
            for k in 0..K {
                let x = b::load(&$crate::lanes::chunk::<_, L>(a, i + k * L, L));
                if $COMP {
                    // Two-sum: acc + x = t + e exactly.
                    let t = b::add(acc[k], x);
                    let bp = b::sub(t, acc[k]);
                    let e = b::add(b::sub(acc[k], b::sub(t, bp)), b::sub(x, bp));
                    err[k] = b::add(err[k], e);
                    acc[k] = t;
                } else {
                    acc[k] = b::add(acc[k], x);
                }
            }
            i += 16;
        }
        let (mut s, mut c) = ([0.0f64; 16], [0.0f64; 16]);
        for k in 0..K {
            s[k * L..(k + 1) * L].copy_from_slice(&b::store(acc[k]));
            c[k * L..(k + 1) * L].copy_from_slice(&b::store(err[k]));
        }
        (s, c)
    }};
}
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused_imports, reason = "used by the SIMD kernels")
)]
pub(crate) use lane_sums;

/// [`lane_sums!`] on the scalar binding: the portable path.
pub(crate) fn sums_scalar<T: Elem, const COMP: bool>(a: &[T]) -> Sums {
    lane_sums!(crate::poly::f64s; COMP; a)
}

/// A running sum, plain or compensated (two-sum, errors kept apart).
#[derive(Clone, Copy)]
struct Acc {
    s: f64,
    e: f64,
    comp: bool,
}

impl Acc {
    fn new(comp: bool) -> Acc {
        Acc {
            s: 0.0,
            e: 0.0,
            comp,
        }
    }
    #[inline]
    fn add(&mut self, x: f64) {
        if self.comp {
            let t = self.s + x;
            let bp = t - self.s;
            self.e += (self.s - (t - bp)) + (x - bp);
            self.s = t;
        } else {
            self.s += x;
        }
    }
    fn value(self) -> f64 {
        self.s + self.e
    }
}

/// The lanes `first, first + step, ..` combined: plain as a pairwise tree
/// (`step` 1: 16 lanes, 4 levels; `step` 2: 8 lanes, 3 levels), compensated
/// left to right with their error terms.
fn combine((s, c): &Sums, first: usize, step: usize, comp: bool) -> Acc {
    let mut acc = Acc::new(comp);
    if comp {
        for j in (first..16).step_by(step) {
            acc.add(s[j]);
            acc.e += c[j];
        }
    } else {
        let mut v: [f64; 16] = [0.0; 16];
        let mut n = 0;
        for j in (first..16).step_by(step) {
            v[n] = s[j];
            n += 1;
        }
        while n > 1 {
            for j in 0..n / 2 {
                v[j] = v[2 * j] + v[2 * j + 1];
            }
            n /= 2;
        }
        acc.s = v[0];
    }
    acc
}

/// `h * (y0/2 + y1 + .. + y(n-2) + y(n-1)/2)`; `sums` sums the full blocks
/// of a slice (a tier's kernel or [`sums_scalar`]).
pub(crate) fn trapezoid<T: Elem>(
    y: &[T],
    h: f64,
    sum: Summation,
    sums: impl Fn(&[T]) -> Sums,
) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    let comp = sum == Summation::Compensated;
    let inner = &y[1..n - 1];
    let mut acc = combine(&sums(inner), 0, 1, comp);
    for x in &inner[inner.len() / 16 * 16..] {
        acc.add(x.get());
    }
    acc.add((y[0].get() + y[n - 1].get()) * 0.5);
    h * acc.value()
}

/// Simpson's rule over `n - 1` intervals: `h/3 (y0 + 4 y1 + 2 y2 + .. + 4
/// y(N-1) + yN)` for an even count `N`; for an odd `N >= 3` Simpson on the
/// first `N - 3` intervals plus Simpson's 3/8 rule on the last three (also
/// exact for cubics, fourth order); `N = 1` is one trapezoid, `N = 0` is 0.
pub(crate) fn simpson<T: Elem>(
    y: &[T],
    h: f64,
    sum: Summation,
    sums: impl Fn(&[T]) -> Sums,
) -> f64 {
    let n = y.len();
    match n {
        0 | 1 => return 0.0,
        2 => return h * ((y[0].get() + y[1].get()) * 0.5),
        _ => {}
    }
    let intervals = n - 1;
    let (even, tail38) = if intervals.is_multiple_of(2) {
        (intervals, false)
    } else {
        (intervals - 3, true)
    };
    let comp = sum == Summation::Compensated;
    let mut total = 0.0;
    if even > 0 {
        // Interior y[1..even]: lane j holds y[1 + 16m + j], an odd index
        // (weight 4) for even j and an even index (weight 2) for odd j.
        let inner = &y[1..even];
        let s = sums(inner);
        let (mut odd, mut evn) = (combine(&s, 0, 2, comp), combine(&s, 1, 2, comp));
        let done = inner.len() / 16 * 16;
        for (p, x) in inner.iter().enumerate().skip(done) {
            if p % 2 == 0 {
                odd.add(x.get())
            } else {
                evn.add(x.get())
            }
        }
        let mut acc = Acc::new(comp);
        acc.add(y[0].get());
        acc.add(y[even].get());
        acc.add(4.0 * odd.s);
        acc.add(2.0 * evn.s);
        acc.e += 4.0 * odd.e + 2.0 * evn.e;
        total = h * acc.value() / 3.0;
    }
    if tail38 {
        let k = n - 4;
        let s = (y[k].get() + y[k + 3].get()) + 3.0 * (y[k + 1].get() + y[k + 2].get());
        total += 3.0 * h * s / 8.0;
    }
    total
}

/// The running trapezoid integral of `$y` (spacing `$h`, an `f64`) into
/// `$out` with binding `B` (`f64` lanes, `16 % LANES == 0`, plus
/// `shift_up(prev, v, s)`: the lanes of `v` moved up by `s < LANES`, the
/// top `s` lanes of `prev` coming in at the bottom). The order, the same
/// for every binding (see the module docs, "Cumulative order"):
///
/// 1. increments `d[i] = (h/2) (y[i-1] + y[i])`, 16 per block (the last
///    block zero-padded);
/// 2. an inclusive prefix of the block by the fixed Hillis-Steele tree:
///    for `s` = 1, 2, 4, 8, `v[j] = v[j] + v[j - s]` for `j >= s`;
/// 3. `out[i] = carry + v[j]`; the carry becomes the block's last output.
///
/// `$COMP` makes every addition a two-sum (6 operations) and carries the
/// errors: `e[j] = (e[j] + e[j - s]) + err` in the tree, and
/// `out = t + ((carry_e + e[j]) + err)` where `carry_s + v[j] = t + err`.
macro_rules! cumulative_scan {
    ($($b:ident)::+ ; $COMP:ident; $y:expr, $h:expr, $out:expr) => {{
        use $($b)::+ as b;
        const L: usize = b::LANES;
        const K: usize = 16 / L;
        let (y, out) = ($y, $out);
        let h: f64 = $h;
        let half = b::splat(h * 0.5);
        let zero = b::splat(0.0);
        if let Some(o) = out.first_mut() {
            *o = $crate::lanes::Elem::put(0.0);
        }
        let (mut cs, mut ce) = (zero, zero);
        let mut i = 1;
        while i < y.len() {
            let n = (y.len() - i).min(16);
            let (mut v, mut e) = ([zero; K], [zero; K]);
            if n == 16 {
                let blk = y[i - 1..].first_chunk::<17>().unwrap();
                for k in 0..K {
                    let lo = b::load(&core::array::from_fn(|j| $crate::lanes::Elem::get(blk[k * L + j])));
                    let hi = b::load(&core::array::from_fn(|j| $crate::lanes::Elem::get(blk[k * L + j + 1])));
                    v[k] = b::mul(half, b::add(lo, hi));
                }
            } else {
                for k in 0..K {
                    let m = n.saturating_sub(k * L).min(L);
                    if m > 0 {
                        let j = i + k * L;
                        let lo = b::load(&$crate::lanes::chunk::<_, L>(y, j - 1, m));
                        let hi = b::load(&$crate::lanes::chunk::<_, L>(y, j, m));
                        v[k] = b::mul(half, b::add(lo, hi));
                    }
                }
            }
            $crate::calculus::integrate::scan_step!(b; $COMP; v, e, zero, 1);
            $crate::calculus::integrate::scan_step!(b; $COMP; v, e, zero, 2);
            $crate::calculus::integrate::scan_step!(b; $COMP; v, e, zero, 4);
            $crate::calculus::integrate::scan_step!(b; $COMP; v, e, zero, 8);
            let (mut ts, mut te) = (zero, zero);
            let mut r = [zero; K];
            for k in 0..K {
                if $COMP {
                    let t = b::add(cs, v[k]);
                    let bp = b::sub(t, cs);
                    let err = b::add(b::sub(cs, b::sub(t, bp)), b::sub(v[k], bp));
                    let c = b::add(b::add(ce, e[k]), err);
                    r[k] = b::add(t, c);
                    (ts, te) = (t, c);
                } else {
                    r[k] = b::add(cs, v[k]);
                    ts = r[k];
                }
            }
            if n == 16 {
                let o = out[i..].first_chunk_mut::<16>().unwrap();
                for k in 0..K {
                    let w = b::store(r[k]);
                    for j in 0..L {
                        o[k * L + j] = $crate::lanes::Elem::put(w[j]);
                    }
                }
            } else {
                for k in 0..K {
                    let m = n.saturating_sub(k * L).min(L);
                    if m > 0 {
                        $crate::lanes::put(out, i + k * L, m, b::store(r[k]));
                    }
                }
            }
            cs = b::splat(b::store(ts)[L - 1]);
            ce = b::splat(b::store(te)[L - 1]);
            i += n;
        }
    }};
}
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused_imports, reason = "used by the SIMD kernels")
)]
pub(crate) use cumulative_scan;

/// One level of [`cumulative_scan!`]'s tree: `v[j] += v[j - $s]` over the
/// `K` vectors `$v` (errors `$e` if compensated), written out per level so
/// every index is a constant.
macro_rules! scan_step {
    ($b:ident; $COMP:ident; $v:ident, $e:ident, $zero:ident, $s:literal) => {{
        const S: usize = $s;
        let (pv, pe) = ($v, $e);
        for k in 0..K {
            let (sv, se) = if S >= L {
                let q = S / L;
                if k >= q { (pv[k - q], pe[k - q]) } else { ($zero, $zero) }
            } else {
                let (qv, qe) = if k > 0 { (pv[k - 1], pe[k - 1]) } else { ($zero, $zero) };
                ($b::shift_up(qv, pv[k], S), $b::shift_up(qe, pe[k], S))
            };
            if $COMP {
                let t = $b::add(pv[k], sv);
                let bp = $b::sub(t, pv[k]);
                let err = $b::add($b::sub(pv[k], $b::sub(t, bp)), $b::sub(sv, bp));
                $e[k] = $b::add($b::add(pe[k], se), err);
                $v[k] = t;
            } else {
                $v[k] = $b::add(pv[k], sv);
            }
        }
    }};
}
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused_imports, reason = "used by the SIMD kernels")
)]
pub(crate) use scan_step;

/// The scalar binding with the (unused: one lane) `shift_up`.
mod scan_scalar {
    pub(crate) use crate::poly::f64s::*;
    pub(crate) fn shift_up(_: f64, v: f64, _: usize) -> f64 {
        v
    }
}

/// [`cumulative_scan!`] on the scalar binding: the portable path.
pub(crate) fn cumulative_scalar<T: Elem, const COMP: bool>(y: &[T], h: f64, out: &mut [T]) {
    cumulative_scan!(scan_scalar; COMP; y, h, out);
}

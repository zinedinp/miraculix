//! Slice <-> lane helpers shared by the SIMD slice kernels (`circle`,
//! `calculus`): element conversion to the lane type, and loading or storing a
//! chunk with the tail padded to a full vector, so the last elements run the
//! same lane code as the rest (one code path, the same bits).

#![cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")),
    allow(
        dead_code,
        unused_macros,
        unused_imports,
        reason = "used by the arch modules with SIMD kernels"
    )
)]

use crate::cast::Cast;

/// An element type computed in `f64` lanes: `f64`, or `f32` widened on load
/// and rounded once on store.
pub(crate) trait Elem: Copy {
    /// `f32`: the kernels may use the shorter `f32` paths (the result is
    /// rounded to `f32` anyway).
    const NARROW: bool;
    fn get(self) -> f64;
    fn put(v: f64) -> Self;
}
impl Elem for f64 {
    const NARROW: bool = false;
    #[inline(always)] // inlined into each `#[target_feature]` kernel
    #[allow(
        clippy::inline_always,
        reason = "must inline into the target-feature kernels"
    )]
    fn get(self) -> f64 {
        self
    }
    #[inline(always)] // inlined into each `#[target_feature]` kernel
    #[allow(
        clippy::inline_always,
        reason = "must inline into the target-feature kernels"
    )]
    fn put(v: f64) -> f64 {
        v
    }
}
impl Elem for f32 {
    const NARROW: bool = true;
    #[inline(always)] // inlined into each `#[target_feature]` kernel
    #[allow(
        clippy::inline_always,
        reason = "must inline into the target-feature kernels"
    )]
    fn get(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)] // inlined into each `#[target_feature]` kernel
    #[allow(
        clippy::inline_always,
        reason = "must inline into the target-feature kernels"
    )]
    fn put(v: f64) -> f32 {
        v.nearest_as::<f32>()
    }
}

/// [`Elem::NARROW`] of the slice's element type (for the slice macros,
/// which do not name the type).
#[inline(always)] // inlined into each `#[target_feature]` kernel
#[allow(
    clippy::inline_always,
    reason = "must inline into the target-feature kernels"
)]
pub(crate) const fn narrow<T: Elem>(_: &[T]) -> bool {
    T::NARROW
}

/// Elements `i..i + n` of `a` in `f64`, padded with zeros to `L`.
#[inline(always)] // inlined into each `#[target_feature]` kernel
#[allow(
    clippy::inline_always,
    reason = "must inline into the target-feature kernels"
)]
pub(crate) fn chunk<T: Elem, const L: usize>(a: &[T], i: usize, n: usize) -> [f64; L] {
    match a[i..].first_chunk::<L>() {
        Some(c) if n == L => c.map(Elem::get),
        _ => {
            let mut x = [0.0; L];
            for j in 0..n {
                x[j] = a[i + j].get();
            }
            x
        }
    }
}

/// Writes the first `n` values of `v` to `out[i..]`.
#[inline(always)] // inlined into each `#[target_feature]` kernel
#[allow(
    clippy::inline_always,
    reason = "must inline into the target-feature kernels"
)]
pub(crate) fn put<T: Elem, const L: usize>(out: &mut [T], i: usize, n: usize, v: [f64; L]) {
    match out[i..].first_chunk_mut::<L>() {
        Some(o) if n == L => *o = v.map(T::put),
        _ => {
            for j in 0..n {
                out[i + j] = T::put(v[j]);
            }
        }
    }
}

/// The slice I/O of a circle lane binding (`trig_slices!`, `wrap_slices!`),
/// written into the binding with its target feature: `load_part(a, i, n)`
/// (elements `i..i + n`, `n <= LANES`, zero-padded) and `store_part(out, i,
/// n, v)` (the first `n` lanes). This default goes through [`chunk`] and
/// [`put`]; a binding with masked loads and stores (x86 AVX-512) has its own.
macro_rules! part_io {
    ($feat:literal) => {
        #[inline]
        #[target_feature(enable = $feat)]
        pub(crate) fn load_part<E: $crate::lanes::Elem>(a: &[E], i: usize, n: usize) -> V {
            load(&$crate::lanes::chunk::<E, LANES>(a, i, n))
        }
        #[inline]
        #[target_feature(enable = $feat)]
        pub(crate) fn store_part<E: $crate::lanes::Elem>(out: &mut [E], i: usize, n: usize, v: V) {
            $crate::lanes::put::<E, LANES>(out, i, n, store(v))
        }
    };
}
pub(crate) use part_io;

/// Elements `i..i + n` of `a`, padded with `T::default()` to `L` (no
/// conversion: for kernels that compute in the element type).
#[inline(always)] // inlined into each `#[target_feature]` kernel
#[allow(
    clippy::inline_always,
    reason = "must inline into the target-feature kernels"
)]
pub(crate) fn chunk_native<T: Copy + Default, const L: usize>(
    a: &[T],
    i: usize,
    n: usize,
) -> [T; L] {
    match a[i..].first_chunk::<L>() {
        Some(c) if n == L => *c,
        _ => {
            let mut x = [T::default(); L];
            x[..n].copy_from_slice(&a[i..i + n]);
            x
        }
    }
}

/// Writes the first `n` values of `v` to `out[i..]` (no conversion).
#[inline(always)] // inlined into each `#[target_feature]` kernel
#[allow(
    clippy::inline_always,
    reason = "must inline into the target-feature kernels"
)]
pub(crate) fn put_native<T: Copy, const L: usize>(out: &mut [T], i: usize, n: usize, v: [T; L]) {
    out[i..i + n].copy_from_slice(&v[..n]);
}

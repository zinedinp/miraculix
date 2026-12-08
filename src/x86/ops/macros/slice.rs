//! Whole-slice elementwise kernels: one `#[target_feature]` function per
//! op holding the full loop (vectors, then the tail), so the vector body is
//! inlined and register-resident. The per-chunk alternative (a slice method
//! calling the fixed-width method once per vector) cannot inline across the
//! `#[target_feature]` boundary and pays a call plus an array round trip per
//! vector.

/// `unsafe fn $name(a, b, ..; out)`: `out[i] = body(a[i], b[i], ..)` for
/// equal-length slices of one element type.
///
/// ```text
/// slice_kernel! {
///     unsafe fn cmpgt_u8_k(a => x, b => y; out) [u8; 32],
///     target_feature = "avx2", vec = __m256i,
///     load = _mm256_loadu_si256, store = _mm256_storeu_si256,
///     tail = overlap(if x > y { !0 } else { 0 }),
///     body = ..vector expression over x, y..,
/// }
/// ```
///
/// `tail` (the elements after the last whole vector):
/// - `scalar(expr)`: a scalar loop, `expr` over the same names bound to
///   elements.
/// - `overlap(expr)`: one more vector ending at the slice end (it recomputes
///   some outputs with the same values; inputs and `out` cannot alias), or
///   the scalar loop for a slice shorter than one vector.
/// - `masked(load, store, M)`: one AVX-512 masked load per input and a
///   masked store (`load(k, ptr)`, `store(ptr, k, v)`, `k: M`).
/// - `maskmov(load, store, mask)`: AVX / AVX2 `vmaskmov` / `vpmaskmov`
///   (`load(ptr, m)`, `store(ptr, m, v)`), `mask(rem)` the lane mask of the
///   first `rem` lanes.
///
/// The masked forms do not touch the lanes past the end: masked-off lanes
/// are not accessed and cannot fault.
///
/// # Panics
/// The generated function panics if the lengths differ.
macro_rules! slice_kernel {
    (
        $(#[$m:meta])*
        $vis:vis unsafe fn $name:ident($($in:ident => $x:ident),+ ; $out:ident) [$Elem:ty; $L:literal],
        target_feature = $tf:literal, vec = $Vec:ty, load = $load:path, store = $store:path,
        tail = $kind:ident $targs:tt,
        body = $body:expr $(,)?
    ) => {
        $(#[$m])*
        /// # Safety
        /// The caller proved the target features.
        #[target_feature(enable = $tf)]
        $vis unsafe fn $name($($in: &[$Elem],)+ $out: &mut [$Elem]) {
            let n = $out.len();
            $(assert_eq!($in.len(), n);)+
            let mut i = 0;
            // SAFETY: `i + $L <= n` for every whole vector.
            unsafe {
                while i + $L <= n {
                    $(let $x: $Vec = $load($in.as_ptr().add(i).cast());)+
                    $store($out.as_mut_ptr().add(i).cast(), $body);
                    i += $L;
                }
            }
            slice_kernel!(@tail $kind $targs; i, n, $L, $Vec, $load, $store,
                ($($in => $x),+), $out, $body);
        }
    };
    (@tail scalar ($s:expr); $i:ident, $n:ident, $L:literal, $Vec:ty, $load:path, $store:path,
     ($($in:ident => $x:ident),+), $out:ident, $body:expr) => {
        slice_kernel!(@scalar $s; $i, $n, ($($in => $x),+), $out);
    };
    // Re-sliced to `i..n` so the indexing needs no bounds checks and LLVM
    // can vectorize the loop.
    (@scalar $s:expr; $i:ident, $n:ident, ($($in:ident => $x:ident),+), $out:ident) => {{
        let out = &mut $out[$i..$n];
        $(let $in = &$in[$i..$n];)+
        for j in 0..out.len() {
            $(let $x = $in[j];)+
            out[j] = $s;
        }
    }};
    (@tail overlap ($s:expr); $i:ident, $n:ident, $L:literal, $Vec:ty, $load:path, $store:path,
     ($($in:ident => $x:ident),+), $out:ident, $body:expr) => {
        if $i < $n {
            if $n >= $L {
                let j = $n - $L;
                // SAFETY: `j + $L == n`.
                unsafe {
                    $(let $x: $Vec = $load($in.as_ptr().add(j).cast());)+
                    $store($out.as_mut_ptr().add(j).cast(), $body);
                }
            } else {
                slice_kernel!(@scalar $s; $i, $n, ($($in => $x),+), $out);
            }
        }
    };
    (@tail masked ($mload:path, $mstore:path, $M:ty); $i:ident, $n:ident, $L:literal, $Vec:ty,
     $load:path, $store:path, ($($in:ident => $x:ident),+), $out:ident, $body:expr) => {
        if $i < $n {
            let k = ((1u64 << ($n - $i)) - 1) as $M;
            // SAFETY: only the lanes below `n` are enabled.
            unsafe {
                $(let $x: $Vec = $mload(k, $in.as_ptr().add($i).cast());)+
                $mstore($out.as_mut_ptr().add($i).cast(), k, $body);
            }
        }
    };
    (@tail maskmov ($mload:path, $mstore:path, $mask:path); $i:ident, $n:ident, $L:literal, $Vec:ty,
     $load:path, $store:path, ($($in:ident => $x:ident),+), $out:ident, $body:expr) => {
        if $i < $n {
            // SAFETY: only the lanes below `n` are enabled.
            unsafe {
                let m = $mask($n - $i);
                $(let $x: $Vec = $mload($in.as_ptr().add($i).cast(), m);)+
                $mstore($out.as_mut_ptr().add($i).cast(), m, $body);
            }
        }
    };
}

pub(crate) use slice_kernel;

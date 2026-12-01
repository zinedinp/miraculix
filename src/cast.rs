//! # Scalar casts with their rounding and overflow in the name
//!
//! For code that lints `as` (Clippy's `cast_*` lints): each method says what
//! happens to a value that doesn't fit, so the cast reads as intended rather
//! than as a slip. Lossless conversions stay [`From`].
//!
//! | Method | From → to | A value that doesn't fit | As |
//! |---|---|---|---|
//! | [`nearest_as`](Cast::nearest_as) | int → float, `f64` -> `f32` | rounds to nearest, ties to even; past `f32` -> ±∞ | `as` |
//! | [`saturating_as`](Cast::saturating_as) | float -> int | fraction dropped, clamped; NaN -> 0 | `as` |
//! | [`saturating_as`](Cast::saturating_as) | int -> int | clamped to `MIN`/`MAX` | `try_from`, else the bound |
//! | [`wrapping_as`](Cast::wrapping_as) | int -> int | keeps the low bits | `as` |
//! | [`checked_as`](Cast::checked_as) | int -> int, float -> int | `None` (a float's fraction is dropped first) | `try_from` |
//!
//! ```
//! use miraculix::cast::Cast;
//! assert_eq!(0.1f64.nearest_as::<f32>(), 0.1f32);
//! assert_eq!(300.7f32.saturating_as::<u8>(), 255);
//! assert_eq!((-3i32).saturating_as::<u16>(), 0);
//! assert_eq!(0x1234i32.wrapping_as::<u8>(), 0x34);
//! assert_eq!(256u32.checked_as::<u8>(), None);
//! assert_eq!((-0.5f32).checked_as::<u8>(), Some(0));
//! ```

/// `Self` from `S`, rounded to nearest (ties to even), as `as` rounds.
pub trait NearestFrom<S>: Sized {
    /// See [`Cast::nearest_as`].
    fn nearest_from(src: S) -> Self;
}

/// `Self` from `S`, clamped to `Self`'s range.
pub trait SaturatingFrom<S>: Sized {
    /// See [`Cast::saturating_as`].
    fn saturating_from(src: S) -> Self;
}

/// `Self` from `S`'s low bits.
pub trait WrappingFrom<S>: Sized {
    /// See [`Cast::wrapping_as`].
    fn wrapping_from(src: S) -> Self;
}

/// `Self` from `S` when it fits.
pub trait CheckedFrom<S>: Sized {
    /// See [`Cast::checked_as`].
    fn checked_from(src: S) -> Option<Self>;
}

/// The casts as methods on every primitive number: `x.nearest_as::<f32>()`.
pub trait Cast: Copy {
    /// Int → float or `f64` → `f32`, rounded to nearest (ties to even);
    /// an `f64` past `f32`'s range becomes ±∞. The same value as `as`.
    #[inline(always)]
    fn nearest_as<T: NearestFrom<Self>>(self) -> T {
        T::nearest_from(self)
    }

    /// Float → int: the fraction dropped, then clamped, NaN → 0 (the same
    /// value as `as`). Int → int: clamped to `T::MIN`/`T::MAX`.
    #[inline(always)]
    fn saturating_as<T: SaturatingFrom<Self>>(self) -> T {
        T::saturating_from(self)
    }

    /// Int → int: the low bits, reinterpreted as `T` (the same value as `as`).
    #[inline(always)]
    fn wrapping_as<T: WrappingFrom<Self>>(self) -> T {
        T::wrapping_from(self)
    }

    /// Int → int or float → int when the value fits; a float's fraction is
    /// dropped first, NaN and ±∞ give `None`.
    #[inline(always)]
    fn checked_as<T: CheckedFrom<Self>>(self) -> Option<T> {
        T::checked_from(self)
    }
}

macro_rules! cast_for {
    ($($t:ty),*) => { $(impl Cast for $t {})* };
}
cast_for!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

/// Whether an integer is below zero; false for every unsigned one.
trait Negative: Copy {
    fn negative(self) -> bool;
}

macro_rules! negative {
    (signed: $($s:ty),*; unsigned: $($u:ty),*) => {
        $(impl Negative for $s {
            #[inline(always)]
            fn negative(self) -> bool {
                self < 0
            }
        })*
        $(impl Negative for $u {
            #[inline(always)]
            fn negative(self) -> bool {
                false
            }
        })*
    };
}
negative!(signed: i8, i16, i32, i64, i128, isize; unsigned: u8, u16, u32, u64, u128, usize);

/// Int → int, for every pair of distinct types.
macro_rules! int_to_int {
    ($s:ty, $d:ty) => {
        impl WrappingFrom<$s> for $d {
            #[inline(always)]
            fn wrapping_from(src: $s) -> Self {
                src as $d
            }
        }
        impl SaturatingFrom<$s> for $d {
            #[inline(always)]
            fn saturating_from(src: $s) -> Self {
                match <$d>::try_from(src) {
                    Ok(v) => v,
                    Err(_) if src.negative() => <$d>::MIN,
                    Err(_) => <$d>::MAX,
                }
            }
        }
        impl CheckedFrom<$s> for $d {
            #[inline(always)]
            fn checked_from(src: $s) -> Option<Self> {
                <$d>::try_from(src).ok()
            }
        }
    };
}

/// Calls `$m!(a, b)` and `$m!(b, a)` for every two distinct types listed.
macro_rules! distinct_pairs {
    ($m:ident; $head:ty $(, $tail:ty)*) => {
        $($m!($head, $tail); $m!($tail, $head);)*
        distinct_pairs!($m; $($tail),*);
    };
    ($m:ident;) => {};
}
distinct_pairs!(int_to_int; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

/// Int ↔ float.
macro_rules! int_and_float {
    ($f:ty; $($i:ty),*) => {$(
        impl NearestFrom<$i> for $f {
            #[inline(always)]
            fn nearest_from(src: $i) -> Self {
                src as $f
            }
        }
        impl SaturatingFrom<$f> for $i {
            #[inline(always)]
            fn saturating_from(src: $f) -> Self {
                src as $i
            }
        }
        impl CheckedFrom<$f> for $i {
            #[inline(always)]
            fn checked_from(src: $f) -> Option<Self> {
                // `MIN` is 0 or a power of two, so exact; `MAX + 1` is exact
                // or rounds to the power of two above `MAX`, as it should.
                // Without `trunc` (not in `core`): `(lo - 1, lo)` holds no
                // float when `lo - 1` rounds to `lo`, and truncates into range
                // otherwise.
                let lo = <$i>::MIN as $f;
                let hi = <$i>::MAX as $f + 1.0;
                ((src >= lo || src > lo - 1.0) && src < hi).then(|| src as $i)
            }
        }
    )*};
}
int_and_float!(f32; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
int_and_float!(f64; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

impl NearestFrom<f64> for f32 {
    #[inline(always)]
    fn nearest_from(src: f64) -> Self {
        src as f32
    }
}

#[cfg(test)]
mod tests {
    use super::Cast;

    #[test]
    fn nearest_rounds_as_as_does() {
        assert_eq!(0.1f64.nearest_as::<f32>(), 0.1f64 as f32);
        assert_eq!(1e300f64.nearest_as::<f32>(), f32::INFINITY);
        assert!(f64::NAN.nearest_as::<f32>().is_nan());
        assert_eq!(16_777_217u32.nearest_as::<f32>(), 16_777_216.0);
        assert_eq!(u64::MAX.nearest_as::<f64>(), 18_446_744_073_709_551_616.0);
        assert_eq!((-5i64).nearest_as::<f32>(), -5.0);
    }

    #[test]
    fn saturating_float_to_int_matches_as() {
        for &x in &[
            -1.5f32,
            -0.5,
            0.0,
            0.9,
            127.5,
            255.9,
            256.0,
            1e10,
            f32::NAN,
            f32::INFINITY,
        ] {
            assert_eq!(x.saturating_as::<u8>(), x as u8, "{x}");
            assert_eq!(x.saturating_as::<i8>(), x as i8, "{x}");
            assert_eq!(x.saturating_as::<i64>(), x as i64, "{x}");
        }
    }

    #[test]
    fn saturating_int_to_int_clamps() {
        assert_eq!(300i32.saturating_as::<u8>(), 255);
        assert_eq!((-300i32).saturating_as::<i8>(), -128);
        assert_eq!((-1i64).saturating_as::<usize>(), 0);
        assert_eq!(u64::MAX.saturating_as::<i64>(), i64::MAX);
        assert_eq!(42u16.saturating_as::<i8>(), 42);
    }

    #[test]
    fn wrapping_keeps_the_low_bits() {
        assert_eq!(0x1234i32.wrapping_as::<u8>(), 0x34);
        assert_eq!((-1i32).wrapping_as::<u32>(), u32::MAX);
        assert_eq!(u32::MAX.wrapping_as::<i32>(), -1);
        assert_eq!(0xff_u8.wrapping_as::<i8>(), -1);
    }

    #[test]
    fn checked_int_is_try_from() {
        assert_eq!(255i32.checked_as::<u8>(), Some(255));
        assert_eq!(256i32.checked_as::<u8>(), None);
        assert_eq!((-1i32).checked_as::<u32>(), None);
        assert_eq!(
            usize::MAX.checked_as::<u64>(),
            u64::try_from(usize::MAX).ok()
        );
    }

    #[test]
    fn checked_float_takes_what_truncates_into_range() {
        assert_eq!(255.9f32.checked_as::<u8>(), Some(255));
        assert_eq!(256.0f32.checked_as::<u8>(), None);
        assert_eq!((-0.5f32).checked_as::<u8>(), Some(0));
        assert_eq!((-1.0f32).checked_as::<u8>(), None);
        assert_eq!((-128.9f64).checked_as::<i8>(), Some(-128));
        assert_eq!((-129.0f64).checked_as::<i8>(), None);
        assert_eq!(f32::NAN.checked_as::<i32>(), None);
        assert_eq!(f64::INFINITY.checked_as::<u64>(), None);
        // The bounds that round in the float: 2^63 doesn't fit an i64, -2^63 does.
        assert_eq!(9_223_372_036_854_775_808.0f64.checked_as::<i64>(), None);
        assert_eq!(
            (-9_223_372_036_854_775_808.0f64).checked_as::<i64>(),
            Some(i64::MIN)
        );
        assert_eq!(f32::MAX.checked_as::<u128>(), Some(f32::MAX as u128));
        assert_eq!(4_294_967_296.0f32.checked_as::<u32>(), None);
    }
}

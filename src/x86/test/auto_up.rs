use super::super::ops::{avx::avx::Avx, sse::sse41::Sse41};
use super::*;

macro_rules! matches_scalar_across_lengths_test {
    ($test_name:ident, $fn_name:ident, $scalar:expr, $Elem:ty) => {
        #[test]
        fn $test_name() {
            for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
                let a: Vec<$Elem> = (0..len).map(|i| i as $Elem + 1 as $Elem).collect();
                let b: Vec<$Elem> = (0..len).map(|i| (len - i) as $Elem + 1 as $Elem).collect();
                let mut out = vec![Default::default(); len];
                $fn_name(&a, &b, &mut out);

                let op: fn($Elem, $Elem) -> $Elem = $scalar;
                let expect: Vec<$Elem> = a.iter().zip(&b).map(|(&x, &y)| op(x, y)).collect();
                assert_eq!(out, expect, "len={len}");
            }
        }
    };
}

macro_rules! panics_on_length_mismatch_test {
    ($test_name:ident, $fn_name:ident, $Elem:ty) => {
        #[test]
        #[should_panic]
        fn $test_name() {
            let a: [$Elem; 2] = [1 as $Elem, 2 as $Elem];
            let b: [$Elem; 3] = [1 as $Elem, 2 as $Elem, 3 as $Elem];
            let mut out: [$Elem; 2] = [Default::default(); 2];
            $fn_name(&a, &b, &mut out);
        }
    };
}

matches_scalar_across_lengths_test!(
    add_f32_matches_scalar_across_lengths,
    add_f32,
    |x, y| x + y,
    f32
);
matches_scalar_across_lengths_test!(
    sub_f32_matches_scalar_across_lengths,
    sub_f32,
    |x, y| x - y,
    f32
);
matches_scalar_across_lengths_test!(
    mul_f32_matches_scalar_across_lengths,
    mul_f32,
    |x, y| x * y,
    f32
);
matches_scalar_across_lengths_test!(
    div_f32_matches_scalar_across_lengths,
    div_f32,
    |x, y| x / y,
    f32
);
matches_scalar_across_lengths_test!(
    min_f32_matches_scalar_across_lengths,
    min_f32,
    |x, y| x.min(y),
    f32
);
matches_scalar_across_lengths_test!(
    max_f32_matches_scalar_across_lengths,
    max_f32,
    |x, y| x.max(y),
    f32
);
panics_on_length_mismatch_test!(add_f32_panics_on_length_mismatch, add_f32, f32);
panics_on_length_mismatch_test!(sub_f32_panics_on_length_mismatch, sub_f32, f32);
panics_on_length_mismatch_test!(mul_f32_panics_on_length_mismatch, mul_f32, f32);
panics_on_length_mismatch_test!(div_f32_panics_on_length_mismatch, div_f32, f32);
panics_on_length_mismatch_test!(min_f32_panics_on_length_mismatch, min_f32, f32);
panics_on_length_mismatch_test!(max_f32_panics_on_length_mismatch, max_f32, f32);

matches_scalar_across_lengths_test!(
    add_f64_matches_scalar_across_lengths,
    add_f64,
    |x, y| x + y,
    f64
);
matches_scalar_across_lengths_test!(
    sub_f64_matches_scalar_across_lengths,
    sub_f64,
    |x, y| x - y,
    f64
);
matches_scalar_across_lengths_test!(
    mul_f64_matches_scalar_across_lengths,
    mul_f64,
    |x, y| x * y,
    f64
);
matches_scalar_across_lengths_test!(
    div_f64_matches_scalar_across_lengths,
    div_f64,
    |x, y| x / y,
    f64
);
matches_scalar_across_lengths_test!(
    min_f64_matches_scalar_across_lengths,
    min_f64,
    |x, y| x.min(y),
    f64
);
matches_scalar_across_lengths_test!(
    max_f64_matches_scalar_across_lengths,
    max_f64,
    |x, y| x.max(y),
    f64
);
panics_on_length_mismatch_test!(add_f64_panics_on_length_mismatch, add_f64, f64);
panics_on_length_mismatch_test!(sub_f64_panics_on_length_mismatch, sub_f64, f64);
panics_on_length_mismatch_test!(mul_f64_panics_on_length_mismatch, mul_f64, f64);
panics_on_length_mismatch_test!(div_f64_panics_on_length_mismatch, div_f64, f64);
panics_on_length_mismatch_test!(min_f64_panics_on_length_mismatch, min_f64, f64);
panics_on_length_mismatch_test!(max_f64_panics_on_length_mismatch, max_f64, f64);

/// Bit-exact variant: arbitrary floats OR/XORed bitwise routinely land in the NaN exponent
/// range, and NaN != NaN under `PartialEq` even when the bit patterns are identical.
macro_rules! bitop_matches_scalar_across_lengths_test {
    ($test_name:ident, $fn_name:ident, $scalar:expr, $Elem:ty) => {
        #[test]
        fn $test_name() {
            for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
                let a: Vec<$Elem> = (0..len).map(|i| i as $Elem + 1 as $Elem).collect();
                let b: Vec<$Elem> = (0..len).map(|i| (len - i) as $Elem + 1 as $Elem).collect();
                let mut out = vec![Default::default(); len];
                $fn_name(&a, &b, &mut out);

                let op: fn($Elem, $Elem) -> $Elem = $scalar;
                let expect: Vec<$Elem> = a.iter().zip(&b).map(|(&x, &y)| op(x, y)).collect();
                let out_bits: Vec<_> = out.iter().map(|x| x.to_bits()).collect();
                let expect_bits: Vec<_> = expect.iter().map(|x| x.to_bits()).collect();
                assert_eq!(out_bits, expect_bits, "len={len}");
            }
        }
    };
}

bitop_matches_scalar_across_lengths_test!(
    and_f32_matches_scalar_across_lengths,
    and_f32,
    |x: f32, y: f32| f32::from_bits(x.to_bits() & y.to_bits()),
    f32
);
bitop_matches_scalar_across_lengths_test!(
    or_f32_matches_scalar_across_lengths,
    or_f32,
    |x: f32, y: f32| f32::from_bits(x.to_bits() | y.to_bits()),
    f32
);
bitop_matches_scalar_across_lengths_test!(
    xor_f32_matches_scalar_across_lengths,
    xor_f32,
    |x: f32, y: f32| f32::from_bits(x.to_bits() ^ y.to_bits()),
    f32
);
bitop_matches_scalar_across_lengths_test!(
    andnot_f32_matches_scalar_across_lengths,
    andnot_f32,
    |x: f32, y: f32| f32::from_bits(!x.to_bits() & y.to_bits()),
    f32
);
bitop_matches_scalar_across_lengths_test!(
    and_f64_matches_scalar_across_lengths,
    and_f64,
    |x: f64, y: f64| f64::from_bits(x.to_bits() & y.to_bits()),
    f64
);
bitop_matches_scalar_across_lengths_test!(
    or_f64_matches_scalar_across_lengths,
    or_f64,
    |x: f64, y: f64| f64::from_bits(x.to_bits() | y.to_bits()),
    f64
);
bitop_matches_scalar_across_lengths_test!(
    xor_f64_matches_scalar_across_lengths,
    xor_f64,
    |x: f64, y: f64| f64::from_bits(x.to_bits() ^ y.to_bits()),
    f64
);
bitop_matches_scalar_across_lengths_test!(
    andnot_f64_matches_scalar_across_lengths,
    andnot_f64,
    |x: f64, y: f64| f64::from_bits(!x.to_bits() & y.to_bits()),
    f64
);
bitop_matches_scalar_across_lengths_test!(
    cmpeq_f32_matches_scalar_across_lengths,
    cmpeq_f32,
    |x, y| if x == y {
        f32::from_bits(!0)
    } else {
        f32::from_bits(0)
    },
    f32
);
bitop_matches_scalar_across_lengths_test!(
    cmpgt_f32_matches_scalar_across_lengths,
    cmpgt_f32,
    |x, y| if x > y {
        f32::from_bits(!0)
    } else {
        f32::from_bits(0)
    },
    f32
);
bitop_matches_scalar_across_lengths_test!(
    cmple_f64_matches_scalar_across_lengths,
    cmple_f64,
    |x, y| if x <= y {
        f64::from_bits(!0)
    } else {
        f64::from_bits(0)
    },
    f64
);

matches_scalar_across_lengths_test!(
    and_i64_matches_scalar_across_lengths,
    and_i64,
    |x, y| x & y,
    i64
);
matches_scalar_across_lengths_test!(
    xor_u64_matches_scalar_across_lengths,
    xor_u64,
    |x, y| x ^ y,
    u64
);

#[test]
fn abs_i32_wrapping_abs_of_min() {
    let a = [i32::MIN, -5, 0, 7];
    let mut out = [0i32; 4];
    abs_i32(&a, &mut out);
    assert_eq!(out, [i32::MIN, 5, 0, 7]);
}

#[test]
fn clamp_i32_bounds_lanes() {
    let a = [-10i32, 0, 5, 100];
    let lo = [0i32, 0, 0, 0];
    let hi = [10i32, 10, 10, 10];
    let mut out = [0i32; 4];
    clamp_i32(&a, &lo, &hi, &mut out);
    assert_eq!(out, [0, 0, 5, 10]);
}

#[test]
fn clamp_f32_bounds_lanes() {
    let a = [-1.0f32, 0.5, 2.0, 100.0];
    let lo = [0.0f32; 4];
    let hi = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    clamp_f32(&a, &lo, &hi, &mut out);
    assert_eq!(out, [0.0, 0.5, 1.0, 1.0]);
}

#[test]
fn sllv_i64_shifts_by_the_count_vector() {
    let a = [1i64, 1, 1, 1];
    let count = [0i64, 1, 2, 64];
    let mut out = [0i64; 4];
    sllv_i64(&a, &count, &mut out);
    assert_eq!(out, [1, 2, 4, 0]);
}

#[test]
fn srav_i64_sign_fills_past_bit_width() {
    let a = [-8i64, -8, -8, -8];
    let count = [0i64, 1, 2, 64];
    let mut out = [0i64; 4];
    srav_i64(&a, &count, &mut out);
    assert_eq!(out, [-8, -4, -2, -1]);
}
panics_on_length_mismatch_test!(and_f32_panics_on_length_mismatch, and_f32, f32);
panics_on_length_mismatch_test!(and_f64_panics_on_length_mismatch, and_f64, f64);

#[test]
fn mullo_i64_wraps_on_overflow() {
    let a = [i64::MAX, 3];
    let b = [2, 4];
    let mut out = [0i64; 2];
    mullo_i64(&a, &b, &mut out);
    assert_eq!(out, [i64::MAX.wrapping_mul(2), 12]);
}

#[test]
fn mullo_u64_wraps_on_overflow() {
    let a = [u64::MAX, 3];
    let b = [2, 4];
    let mut out = [0u64; 2];
    mullo_u64(&a, &b, &mut out);
    assert_eq!(out, [u64::MAX.wrapping_mul(2), 12]);
}

#[test]
fn mullo_i64_matches_scalar_for_cross_term_carry_values() {
    let a = [0xFFFF_FFFF_FFFF_FFFFu64 as i64, 0x1_0000_0002];
    let b = [0xFFFF_FFFF_FFFF_FFFFu64 as i64, 0x1_0000_0003];
    let mut out = [0i64; 2];
    mullo_i64(&a, &b, &mut out);
    let expect: [i64; 2] = core::array::from_fn(|i| a[i].wrapping_mul(b[i]));
    assert_eq!(out, expect);
}

matches_scalar_across_lengths_test!(
    mullo_i64_matches_scalar_across_lengths,
    mullo_i64,
    |x: i64, y: i64| x.wrapping_mul(y),
    i64
);
matches_scalar_across_lengths_test!(
    mullo_u64_matches_scalar_across_lengths,
    mullo_u64,
    |x: u64, y: u64| x.wrapping_mul(y),
    u64
);
panics_on_length_mismatch_test!(mullo_i64_panics_on_length_mismatch, mullo_i64, i64);
panics_on_length_mismatch_test!(mullo_u64_panics_on_length_mismatch, mullo_u64, u64);

matches_scalar_across_lengths_test!(
    mul_i8_matches_scalar_across_lengths,
    mul_i8,
    |x: i8, y: i8| x.wrapping_mul(y),
    i8
);
matches_scalar_across_lengths_test!(
    mul_u8_matches_scalar_across_lengths,
    mul_u8,
    |x: u8, y: u8| x.wrapping_mul(y),
    u8
);
panics_on_length_mismatch_test!(mul_i8_panics_on_length_mismatch, mul_i8, i8);
panics_on_length_mismatch_test!(mul_u8_panics_on_length_mismatch, mul_u8, u8);

#[test]
fn mul_i8_wraps_on_overflow() {
    let a = [i8::MIN, 3];
    let b = [i8::MIN, 4];
    let mut out = [0i8; 2];
    mul_i8(&a, &b, &mut out);
    assert_eq!(out, [i8::MIN.wrapping_mul(i8::MIN), 12]);
}

#[test]
fn shl_i8_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17, 32, 33, 100] {
        let a: Vec<i8> = (0..len)
            .map(|i| (i as i8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let mut out = vec![0i8; len];
        shl_i8::<3>(&a, &mut out);
        let expect: Vec<i8> = a.iter().map(|&x| x.wrapping_shl(3)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn shl_u8_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17, 32, 33, 100] {
        let a: Vec<u8> = (0..len)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let mut out = vec![0u8; len];
        shl_u8::<3>(&a, &mut out);
        let expect: Vec<u8> = a.iter().map(|&x| x.wrapping_shl(3)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn shr_i8_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17, 32, 33, 100] {
        let a: Vec<i8> = (0..len)
            .map(|i| (i as i8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let mut out = vec![0i8; len];
        shr_i8::<2>(&a, &mut out);
        let expect: Vec<i8> = a
            .iter()
            .map(|&x| ((x as u8).wrapping_shr(2)) as i8)
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn shr_u8_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17, 32, 33, 100] {
        let a: Vec<u8> = (0..len)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let mut out = vec![0u8; len];
        shr_u8::<2>(&a, &mut out);
        let expect: Vec<u8> = a.iter().map(|&x| x.wrapping_shr(2)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn sra_i8_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17, 32, 33, 100] {
        let a: Vec<i8> = (0..len)
            .map(|i| (i as i8).wrapping_mul(5).wrapping_sub(20))
            .collect();
        let mut out = vec![0i8; len];
        sra_i8::<1>(&a, &mut out);
        let expect: Vec<i8> = a.iter().map(|&x| x.wrapping_shr(1)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn sra_i8_of_i8_min_matches_scalar() {
    let a = [i8::MIN; 4];
    let mut out = [0i8; 4];
    sra_i8::<3>(&a, &mut out);
    assert_eq!(out, [i8::MIN.wrapping_shr(3); 4]);
}

#[test]
fn abs_i64_wrapping_abs_of_min() {
    let a = [i64::MIN, -5, 0, 7];
    let mut out = [0i64; 4];
    abs_i64(&a, &mut out);
    assert_eq!(out, [i64::MIN, 5, 0, 7]);
}

#[test]
fn abs_i64_matches_scalar_across_lengths() {
    for len in [0usize, 1, 7, 8, 9, 16, 17, 100] {
        let a: Vec<i64> = (0..len)
            .map(|i| (i as i64 - len as i64 / 2) * 0x1_0000_0007)
            .collect();
        let mut out = vec![0i64; len];
        abs_i64(&a, &mut out);
        let expect: Vec<i64> = a.iter().map(|&x| x.wrapping_abs()).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

matches_scalar_across_lengths_test!(
    add_i32_matches_scalar_across_lengths,
    add_i32,
    |x: i32, y: i32| x.wrapping_add(y),
    i32
);
matches_scalar_across_lengths_test!(
    sub_i32_matches_scalar_across_lengths,
    sub_i32,
    |x: i32, y: i32| x.wrapping_sub(y),
    i32
);
matches_scalar_across_lengths_test!(
    mul_i32_matches_scalar_across_lengths,
    mul_i32,
    |x: i32, y: i32| x.wrapping_mul(y),
    i32
);
matches_scalar_across_lengths_test!(
    div_i32_matches_scalar_across_lengths,
    div_i32,
    |x: i32, y: i32| x / y,
    i32
);
matches_scalar_across_lengths_test!(
    min_i32_matches_scalar_across_lengths,
    min_i32,
    |x, y| x.min(y),
    i32
);
matches_scalar_across_lengths_test!(
    max_i32_matches_scalar_across_lengths,
    max_i32,
    |x, y| x.max(y),
    i32
);
panics_on_length_mismatch_test!(add_i32_panics_on_length_mismatch, add_i32, i32);
panics_on_length_mismatch_test!(sub_i32_panics_on_length_mismatch, sub_i32, i32);
panics_on_length_mismatch_test!(mul_i32_panics_on_length_mismatch, mul_i32, i32);
panics_on_length_mismatch_test!(div_i32_panics_on_length_mismatch, div_i32, i32);
panics_on_length_mismatch_test!(min_i32_panics_on_length_mismatch, min_i32, i32);
panics_on_length_mismatch_test!(max_i32_panics_on_length_mismatch, max_i32, i32);

matches_scalar_across_lengths_test!(
    add_u32_matches_scalar_across_lengths,
    add_u32,
    |x: u32, y: u32| x.wrapping_add(y),
    u32
);
matches_scalar_across_lengths_test!(
    sub_u32_matches_scalar_across_lengths,
    sub_u32,
    |x: u32, y: u32| x.wrapping_sub(y),
    u32
);
matches_scalar_across_lengths_test!(
    mul_u32_matches_scalar_across_lengths,
    mul_u32,
    |x: u32, y: u32| x.wrapping_mul(y),
    u32
);
matches_scalar_across_lengths_test!(
    div_u32_matches_scalar_across_lengths,
    div_u32,
    |x: u32, y: u32| x / y,
    u32
);
matches_scalar_across_lengths_test!(
    min_u32_matches_scalar_across_lengths,
    min_u32,
    |x, y| x.min(y),
    u32
);
matches_scalar_across_lengths_test!(
    max_u32_matches_scalar_across_lengths,
    max_u32,
    |x, y| x.max(y),
    u32
);
panics_on_length_mismatch_test!(add_u32_panics_on_length_mismatch, add_u32, u32);
panics_on_length_mismatch_test!(sub_u32_panics_on_length_mismatch, sub_u32, u32);
panics_on_length_mismatch_test!(mul_u32_panics_on_length_mismatch, mul_u32, u32);
panics_on_length_mismatch_test!(div_u32_panics_on_length_mismatch, div_u32, u32);
panics_on_length_mismatch_test!(min_u32_panics_on_length_mismatch, min_u32, u32);
panics_on_length_mismatch_test!(max_u32_panics_on_length_mismatch, max_u32, u32);

macro_rules! branch_matches_scalar_test {
	($test_name:ident, $Tier:ty, $from:expr, $len:literal, $Elem:ty; $(($scalar:expr, $slice_fn:path)),+ $(,)?) => {
		#[test]
		fn $test_name() {
			let level = super::super::detect_level();
			let Some(t) = $from(level) else { return };
			let a: Vec<$Elem> = (0..$len).map(|i| i as $Elem + 1 as $Elem).collect();
			let b: Vec<$Elem> = (0..$len).map(|i| ($len - i) as $Elem + 1 as $Elem).collect();

			type ScalarFn = fn($Elem, $Elem) -> $Elem;
			type SliceFn = fn($Tier, &[$Elem], &[$Elem], &mut [$Elem]);
			let ops: &[(ScalarFn, SliceFn)] = &[$(($scalar, $slice_fn)),+];

			for (scalar, slice_fn) in ops {
				let mut out = vec![Default::default(); $len];
				slice_fn(t, &a, &b, &mut out);
				let expect: Vec<$Elem> = a.iter().zip(&b).map(|(&x, &y)| scalar(x, y)).collect();
				assert_eq!(out, expect);
			}
		}
	};
}

branch_matches_scalar_test!(
    avx_branch_matches_scalar_for_all_f32_ops, Avx, Avx::from_level, 9, f32;
    (|x, y| x + y, Avx::add_f32_slice),
    (|x, y| x - y, Avx::sub_f32_slice),
    (|x, y| x * y, Avx::mul_f32_slice),
    (|x, y| x / y, Avx::div_f32_slice),
    (|x, y| x.min(y), Avx::min_f32_slice),
    (|x, y| x.max(y), Avx::max_f32_slice),
);
branch_matches_scalar_test!(
    avx512_branch_matches_scalar_for_all_f32_ops, Avx512f, Avx512f::from_level, 17, f32;
    (|x, y| x + y, Avx512f::add_f32_slice),
    (|x, y| x - y, Avx512f::sub_f32_slice),
    (|x, y| x * y, Avx512f::mul_f32_slice),
    (|x, y| x / y, Avx512f::div_f32_slice),
    (|x, y| x.min(y), Avx512f::min_f32_slice),
    (|x, y| x.max(y), Avx512f::max_f32_slice),
);

branch_matches_scalar_test!(
    avx_branch_matches_scalar_for_all_f64_ops, Avx, Avx::from_level, 9, f64;
    (|x, y| x + y, Avx::add_f64_slice),
    (|x, y| x - y, Avx::sub_f64_slice),
    (|x, y| x * y, Avx::mul_f64_slice),
    (|x, y| x / y, Avx::div_f64_slice),
    (|x, y| x.min(y), Avx::min_f64_slice),
    (|x, y| x.max(y), Avx::max_f64_slice),
);
branch_matches_scalar_test!(
    avx512_branch_matches_scalar_for_all_f64_ops, Avx512f, Avx512f::from_level, 17, f64;
    (|x, y| x + y, Avx512f::add_f64_slice),
    (|x, y| x - y, Avx512f::sub_f64_slice),
    (|x, y| x * y, Avx512f::mul_f64_slice),
    (|x, y| x / y, Avx512f::div_f64_slice),
    (|x, y| x.min(y), Avx512f::min_f64_slice),
    (|x, y| x.max(y), Avx512f::max_f64_slice),
);

branch_matches_scalar_test!(
    avx2_branch_matches_scalar_for_all_i32_ops, Avx2, Avx2::from_level, 9, i32;
    (|x: i32, y: i32| x.wrapping_add(y), Avx2::add_i32_slice),
    (|x: i32, y: i32| x.wrapping_sub(y), Avx2::sub_i32_slice),
    (|x: i32, y: i32| x.wrapping_mul(y), Avx2::mul_i32_slice),
    (|x: i32, y: i32| x / y, Avx2::div_i32_slice),
    (|x, y| x.min(y), Avx2::min_i32_slice),
    (|x, y| x.max(y), Avx2::max_i32_slice),
);
branch_matches_scalar_test!(
    avx512_branch_matches_scalar_for_all_i32_ops, Avx512f, Avx512f::from_level, 17, i32;
    (|x: i32, y: i32| x.wrapping_add(y), Avx512f::add_i32_slice),
    (|x: i32, y: i32| x.wrapping_sub(y), Avx512f::sub_i32_slice),
    (|x: i32, y: i32| x.wrapping_mul(y), Avx512f::mul_i32_slice),
    (|x: i32, y: i32| x / y, Avx512f::div_i32_slice),
    (|x, y| x.min(y), Avx512f::min_i32_slice),
    (|x, y| x.max(y), Avx512f::max_i32_slice),
);

branch_matches_scalar_test!(
    avx2_branch_matches_scalar_for_all_u32_ops, Avx2, Avx2::from_level, 9, u32;
    (|x: u32, y: u32| x.wrapping_add(y), Avx2::add_u32_slice),
    (|x: u32, y: u32| x.wrapping_sub(y), Avx2::sub_u32_slice),
    (|x: u32, y: u32| x.wrapping_mul(y), Avx2::mul_u32_slice),
    (|x: u32, y: u32| x / y, Avx2::div_u32_slice),
    (|x, y| x.min(y), Avx2::min_u32_slice),
    (|x, y| x.max(y), Avx2::max_u32_slice),
);
branch_matches_scalar_test!(
    avx512_branch_matches_scalar_for_all_u32_ops, Avx512f, Avx512f::from_level, 17, u32;
    (|x: u32, y: u32| x.wrapping_add(y), Avx512f::add_u32_slice),
    (|x: u32, y: u32| x.wrapping_sub(y), Avx512f::sub_u32_slice),
    (|x: u32, y: u32| x.wrapping_mul(y), Avx512f::mul_u32_slice),
    (|x: u32, y: u32| x / y, Avx512f::div_u32_slice),
    (|x, y| x.min(y), Avx512f::min_u32_slice),
    (|x, y| x.max(y), Avx512f::max_u32_slice),
);

/// Directly exercises the SSE4.1 bottom rung for i32/u32 mul (min/max now
/// baseline SSE2-composed; mul still needs the probe).
#[test]
fn sse41_branch_matches_scalar_for_i32_and_u32_mul() {
    let Some(t) = Sse41::detect() else { return };
    let a_i: [i32; 4] = [1, 2, 3, 4];
    let b_i: [i32; 4] = [4, 3, 2, 1];
    let mut out_i = [0i32; 4];
    t.mul_i32_slice(&a_i, &b_i, &mut out_i);
    assert_eq!(out_i, [4, 6, 6, 4]);

    let a_u: [u32; 4] = [1, 2, 3, 4];
    let b_u: [u32; 4] = [4, 3, 2, 1];
    let mut out_u = [0u32; 4];
    t.mul_u32_slice(&a_u, &b_u, &mut out_u);
    assert_eq!(out_u, [4, 6, 6, 4]);
}

matches_scalar_across_lengths_test!(
    and_i32_matches_scalar_across_lengths,
    and_i32,
    |x, y| x & y,
    i32
);
matches_scalar_across_lengths_test!(
    xor_u32_matches_scalar_across_lengths,
    xor_u32,
    |x, y| x ^ y,
    u32
);
matches_scalar_across_lengths_test!(
    cmpeq_i32_matches_scalar_across_lengths,
    cmpeq_i32,
    |x, y| if x == y { -1 } else { 0 },
    i32
);
matches_scalar_across_lengths_test!(
    cmpgt_i32_matches_scalar_across_lengths,
    cmpgt_i32,
    |x, y| if x > y { -1 } else { 0 },
    i32
);
matches_scalar_across_lengths_test!(
    cmplt_i32_matches_scalar_across_lengths,
    cmplt_i32,
    |x, y| if x < y { -1 } else { 0 },
    i32
);
matches_scalar_across_lengths_test!(
    cmple_i32_matches_scalar_across_lengths,
    cmple_i32,
    |x, y| if x <= y { -1 } else { 0 },
    i32
);
matches_scalar_across_lengths_test!(
    cmpge_i32_matches_scalar_across_lengths,
    cmpge_i32,
    |x, y| if x >= y { -1 } else { 0 },
    i32
);
matches_scalar_across_lengths_test!(
    cmplt_u32_matches_scalar_across_lengths,
    cmplt_u32,
    |x, y| if x < y { !0 } else { 0 },
    u32
);
panics_on_length_mismatch_test!(and_i32_panics_on_length_mismatch, and_i32, i32);

matches_scalar_across_lengths_test!(
    cmpeq_i64_matches_scalar_across_lengths,
    cmpeq_i64,
    |x, y| if x == y { -1 } else { 0 },
    i64
);
matches_scalar_across_lengths_test!(
    cmpgt_i64_matches_scalar_across_lengths,
    cmpgt_i64,
    |x, y| if x > y { -1 } else { 0 },
    i64
);
matches_scalar_across_lengths_test!(
    cmplt_i64_matches_scalar_across_lengths,
    cmplt_i64,
    |x, y| if x < y { -1 } else { 0 },
    i64
);
matches_scalar_across_lengths_test!(
    cmple_u64_matches_scalar_across_lengths,
    cmple_u64,
    |x, y| if x <= y { !0 } else { 0 },
    u64
);
matches_scalar_across_lengths_test!(
    cmpge_i64_matches_scalar_across_lengths,
    cmpge_i64,
    |x, y| if x >= y { -1 } else { 0 },
    i64
);

#[test]
fn select_i32_picks_b_where_mask_set() {
    let a = [1, 2, 3, 4];
    let b = [10, 20, 30, 40];
    let mask = [-1, 0, -1, 0];
    let mut out = [0i32; 4];
    select_i32(&a, &b, &mask, &mut out);
    assert_eq!(out, [10, 2, 30, 4]);
}

#[test]
fn select_f32_uses_sign_bit_not_zero_test() {
    let a = [1.0f32; 4];
    let b = [2.0f32; 4];
    let mask = [-0.0f32; 4];
    let mut out = [0f32; 4];
    select_f32(&a, &b, &mask, &mut out);
    assert_eq!(out, [2.0; 4]);
}

#[test]
fn select_i64_picks_b_where_mask_set() {
    let a = [1i64, 2, 3, 4];
    let b = [10i64, 20, 30, 40];
    let mask = [-1i64, 0, -1, 0];
    let mut out = [0i64; 4];
    select_i64(&a, &b, &mask, &mut out);
    assert_eq!(out, [10, 2, 30, 4]);
}

#[test]
fn select_f64_uses_sign_bit_not_zero_test() {
    let a = [1.0f64; 4];
    let b = [2.0f64; 4];
    let mask = [-0.0f64; 4];
    let mut out = [0f64; 4];
    select_f64(&a, &b, &mask, &mut out);
    assert_eq!(out, [2.0; 4]);
}

#[test]
fn select_i8_picks_b_where_mask_set() {
    let a = [1i8, 2, 3, 4];
    let b = [10i8, 20, 30, 40];
    let mask = [-1i8, 0, -1, 0];
    let mut out = [0i8; 4];
    select_i8(&a, &b, &mask, &mut out);
    assert_eq!(out, [10, 2, 30, 4]);
}

#[test]
fn select_i16_picks_b_where_mask_set() {
    let a = [1i16, 2, 3, 4];
    let b = [10i16, 20, 30, 40];
    let mask = [-1i16, 0, -1, 0];
    let mut out = [0i16; 4];
    select_i16(&a, &b, &mask, &mut out);
    assert_eq!(out, [10, 2, 30, 4]);
}

#[test]
fn sllv_i32_shifts_by_the_count_vector() {
    let a = [1i32, 1, 1, 1];
    let count = [0i32, 1, 2, 32];
    let mut out = [0i32; 4];
    sllv_i32(&a, &count, &mut out);
    assert_eq!(out, [1, 2, 4, 0]);
}

#[test]
fn srav_i32_sign_fills_past_bit_width() {
    let a = [-8i32, -8, -8, -8];
    let count = [0i32, 1, 2, 32];
    let mut out = [0i32; 4];
    srav_i32(&a, &count, &mut out);
    assert_eq!(out, [-8, -4, -2, -1]);
}

matches_scalar_across_lengths_test!(
    cmpgt_i8_matches_scalar_across_lengths,
    cmpgt_i8,
    |x, y| if x > y { -1 } else { 0 },
    i8
);
matches_scalar_across_lengths_test!(
    cmple_u8_matches_scalar_across_lengths,
    cmple_u8,
    |x, y| if x <= y { !0 } else { 0 },
    u8
);
matches_scalar_across_lengths_test!(
    cmpgt_i16_matches_scalar_across_lengths,
    cmpgt_i16,
    |x, y| if x > y { -1 } else { 0 },
    i16
);
matches_scalar_across_lengths_test!(
    cmpge_u16_matches_scalar_across_lengths,
    cmpge_u16,
    |x, y| if x >= y { !0 } else { 0 },
    u16
);

// i8/u8/i16/u16 cascade: spot checks across the new macro variants
// (avx2_baseline_bottom, avx2_probed_bottom, shift_imm_avx2_baseline_bottom).
// The underlying ops are already exhaustively tested in `ops::sse::sse2`/
// `ops::avx::avx2`; this tier only needs to confirm dispatch wiring.
matches_scalar_across_lengths_test!(
    add_i8_matches_scalar_across_lengths,
    add_i8,
    |x: i8, y: i8| x.wrapping_add(y),
    i8
);
matches_scalar_across_lengths_test!(
    adds_i8_matches_scalar_across_lengths,
    adds_i8,
    |x: i8, y: i8| x.saturating_add(y),
    i8
);
matches_scalar_across_lengths_test!(
    cmpeq_i8_matches_scalar_across_lengths,
    cmpeq_i8,
    |x, y| if x == y { -1 } else { 0 },
    i8
);
matches_scalar_across_lengths_test!(
    min_i8_matches_scalar_across_lengths,
    min_i8,
    |x, y| x.min(y),
    i8
);
panics_on_length_mismatch_test!(add_i8_panics_on_length_mismatch, add_i8, i8);

matches_scalar_across_lengths_test!(
    add_u8_matches_scalar_across_lengths,
    add_u8,
    |x: u8, y: u8| x.wrapping_add(y),
    u8
);
matches_scalar_across_lengths_test!(
    min_u8_matches_scalar_across_lengths,
    min_u8,
    |x, y| x.min(y),
    u8
);
matches_scalar_across_lengths_test!(
    and_u8_matches_scalar_across_lengths,
    and_u8,
    |x, y| x & y,
    u8
);

matches_scalar_across_lengths_test!(
    add_i16_matches_scalar_across_lengths,
    add_i16,
    |x: i16, y: i16| x.wrapping_add(y),
    i16
);
matches_scalar_across_lengths_test!(
    mul_i16_matches_scalar_across_lengths,
    mul_i16,
    |x: i16, y: i16| x.wrapping_mul(y),
    i16
);
matches_scalar_across_lengths_test!(
    min_i16_matches_scalar_across_lengths,
    min_i16,
    |x, y| x.min(y),
    i16
);

matches_scalar_across_lengths_test!(
    add_u16_matches_scalar_across_lengths,
    add_u16,
    |x: u16, y: u16| x.wrapping_add(y),
    u16
);
matches_scalar_across_lengths_test!(
    mul_u16_matches_scalar_across_lengths,
    mul_u16,
    |x: u16, y: u16| x.wrapping_mul(y),
    u16
);
matches_scalar_across_lengths_test!(
    min_u16_matches_scalar_across_lengths,
    min_u16,
    |x, y| x.min(y),
    u16
);
panics_on_length_mismatch_test!(add_u16_panics_on_length_mismatch, add_u16, u16);

#[test]
fn shl_i16_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<i16> = (0..len)
            .map(|i| (i as i16).wrapping_mul(3).wrapping_add(1))
            .collect();
        let mut out = vec![0i16; len];
        shl_i16::<3>(&a, &mut out);
        let expect: Vec<i16> = a.iter().map(|&x| x.wrapping_shl(3)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn shr_u16_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(37)).collect();
        let mut out = vec![0u16; len];
        shr_u16::<2>(&a, &mut out);
        let expect: Vec<u16> = a.iter().map(|&x| x.wrapping_shr(2)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn sra_i16_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17] {
        let a: Vec<i16> = (0..len).map(|i| (i as i16) * 5 - 20).collect();
        let mut out = vec![0i16; len];
        sra_i16::<1>(&a, &mut out);
        let expect: Vec<i16> = a.iter().map(|&x| x.wrapping_shr(1)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn shl_i32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<i32> = (0..len).map(|i| (i as i32).wrapping_mul(3) + 1).collect();
        let mut out = vec![0i32; len];
        shl_i32::<3>(&a, &mut out);
        let expect: Vec<i32> = a.iter().map(|&x| x.wrapping_shl(3)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn sra_i32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 8, 16, 17] {
        let a: Vec<i32> = (0..len).map(|i| (i as i32) * 5 - 20).collect();
        let mut out = vec![0i32; len];
        sra_i32::<1>(&a, &mut out);
        let expect: Vec<i32> = a.iter().map(|&x| x.wrapping_shr(1)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn fmadd_f32_matches_mul_add_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 + 1.0).collect();
        let b: Vec<f32> = (0..len).map(|i| (len - i) as f32 + 1.0).collect();
        let c: Vec<f32> = (0..len).map(|i| i as f32 * 0.25).collect();
        let mut out = vec![0f32; len];
        fmadd_f32(&a, &b, &c, &mut out);
        let expect: Vec<f32> = a
            .iter()
            .zip(&b)
            .zip(&c)
            .map(|((&x, &y), &z)| x * y + z)
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn fmadd_f64_matches_mul_add_across_lengths() {
    for len in [0usize, 1, 2, 3, 4, 8, 9] {
        let a: Vec<f64> = (0..len).map(|i| i as f64 + 1.0).collect();
        let b: Vec<f64> = (0..len).map(|i| (len - i) as f64 + 1.0).collect();
        let c: Vec<f64> = vec![0.5; len];
        let mut out = vec![0f64; len];
        fmadd_f64(&a, &b, &c, &mut out);
        let expect: Vec<f64> = a
            .iter()
            .zip(&b)
            .zip(&c)
            .map(|((&x, &y), &z)| x * y + z)
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn fmadd_f32_panics_on_length_mismatch() {
    let a = [1.0f32, 2.0];
    let b = [1.0f32, 2.0, 3.0];
    let c = [1.0f32, 2.0];
    let mut out = [0f32; 2];
    fmadd_f32(&a, &b, &c, &mut out);
}

macro_rules! popcnt_matches_scalar_across_lengths_test {
    ($test_name:ident, $fn_name:ident, $Elem:ty) => {
        #[test]
        fn $test_name() {
            for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
                let a: Vec<$Elem> = (0..len)
                    .map(|i| (i as $Elem).wrapping_mul(0x9E37_79B9u32 as $Elem))
                    .collect();
                let mut out = vec![Default::default(); len];
                $fn_name(&a, &mut out);
                let expect: Vec<$Elem> = a.iter().map(|&x| x.count_ones() as $Elem).collect();
                assert_eq!(out, expect, "len={len}");
            }
        }
    };
}

macro_rules! popcnt_panics_on_length_mismatch_test {
    ($test_name:ident, $fn_name:ident, $Elem:ty) => {
        #[test]
        #[should_panic]
        fn $test_name() {
            let a: [$Elem; 2] = [1 as $Elem, 2 as $Elem];
            let mut out: [$Elem; 1] = [Default::default(); 1];
            $fn_name(&a, &mut out);
        }
    };
}

popcnt_matches_scalar_across_lengths_test!(popcnt_u8_matches_scalar_across_lengths, popcnt_u8, u8);
popcnt_matches_scalar_across_lengths_test!(
    popcnt_u16_matches_scalar_across_lengths,
    popcnt_u16,
    u16
);
popcnt_matches_scalar_across_lengths_test!(
    popcnt_u32_matches_scalar_across_lengths,
    popcnt_u32,
    u32
);
popcnt_matches_scalar_across_lengths_test!(
    popcnt_u64_matches_scalar_across_lengths,
    popcnt_u64,
    u64
);
popcnt_panics_on_length_mismatch_test!(popcnt_u8_panics_on_length_mismatch, popcnt_u8, u8);
popcnt_panics_on_length_mismatch_test!(popcnt_u16_panics_on_length_mismatch, popcnt_u16, u16);
popcnt_panics_on_length_mismatch_test!(popcnt_u32_panics_on_length_mismatch, popcnt_u32, u32);
popcnt_panics_on_length_mismatch_test!(popcnt_u64_panics_on_length_mismatch, popcnt_u64, u64);

// f16_to_f32/f32_to_f16/dpbf16_ps_f32/cvtneps_pbh_u16/cvtne2ps_pbh_u16 always
// bottom at a portable scalar reference, so these run unconditionally
// (no `detect() == None` skip needed): correct on every host either way.

#[test]
fn f16_to_f32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<u16> = (0..len).map(|i| 0x3c00 | (i as u16 & 0x3ff)).collect();
        let mut out = vec![0f32; len];
        f16_to_f32(&a, &mut out);
        let expect: Vec<f32> = a.iter().map(|&x| f16_to_f32_scalar(x)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn f16_to_f32_panics_on_length_mismatch() {
    let a = [0u16; 2];
    let mut out = [0f32; 1];
    f16_to_f32(&a, &mut out);
}

#[test]
fn f32_to_f16_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 - 50.0) * 12.375).collect();
        let mut out = vec![0u16; len];
        f32_to_f16(&a, &mut out);
        let expect: Vec<u16> = a.iter().map(|&x| f32_to_f16_scalar(x)).collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn f32_to_f16_panics_on_length_mismatch() {
    let a = [0f32; 2];
    let mut out = [0u16; 1];
    f32_to_f16(&a, &mut out);
}

#[test]
fn dpbf16_ps_f32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 15, 16, 17, 31, 32, 33, 100] {
        let src: Vec<f32> = (0..len).map(|i| i as f32 * 0.5).collect();
        let a: Vec<u16> = (0..2 * len)
            .map(|i| f32_to_bf16_scalar((i as f32 - 40.0) * 0.25))
            .collect();
        let b: Vec<u16> = (0..2 * len)
            .map(|i| f32_to_bf16_scalar((i as f32 % 5.0) - 2.0))
            .collect();
        let mut got = vec![0f32; len];
        dpbf16_ps_f32(&src, &a, &b, &mut got);

        let expect: Vec<f32> = (0..len)
            .map(|j| {
                let mut acc = src[j];
                acc += bf16_to_f32_scalar(a[2 * j + 1]) * bf16_to_f32_scalar(b[2 * j + 1]);
                acc += bf16_to_f32_scalar(a[2 * j]) * bf16_to_f32_scalar(b[2 * j]);
                acc
            })
            .collect();
        assert_eq!(got, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn dpbf16_ps_f32_panics_on_length_mismatch() {
    let src = [0f32; 1];
    let a = [0u16; 2];
    let b = [0u16; 3];
    let mut out = [0f32; 1];
    dpbf16_ps_f32(&src, &a, &b, &mut out);
}

#[test]
fn cvtneps_pbh_u16_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 15, 16, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 - 50.0) * 12.375).collect();
        let mut got = vec![0u16; len];
        cvtneps_pbh_u16(&a, &mut got);
        let expect: Vec<u16> = a.iter().map(|&x| f32_to_bf16_scalar(x)).collect();
        assert_eq!(got, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn cvtneps_pbh_u16_panics_on_length_mismatch() {
    let a = [0f32; 2];
    let mut out = [0u16; 1];
    cvtneps_pbh_u16(&a, &mut out);
}

#[test]
fn cvtne2ps_pbh_u16_matches_scalar_across_lengths_and_lane_order() {
    for len in [0usize, 1, 3, 15, 16, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 + 0.3).collect();
        let b: Vec<f32> = (0..len).map(|i| -(i as f32) - 0.7).collect();
        let mut got = vec![0u16; 2 * len];
        cvtne2ps_pbh_u16(&a, &b, &mut got);
        let expect: Vec<u16> = b
            .iter()
            .map(|&x| f32_to_bf16_scalar(x))
            .chain(a.iter().map(|&x| f32_to_bf16_scalar(x)))
            .collect();
        assert_eq!(got, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn cvtne2ps_pbh_u16_panics_on_length_mismatch() {
    let a = [0f32; 2];
    let b = [0f32; 3];
    let mut out = [0u16; 4];
    cvtne2ps_pbh_u16(&a, &b, &mut out);
}

// madd52lo_u64/madd52hi_u64/dpbusd_i32/dpbusds_i32/dpwssd_i32/dpwssds_i32
// also bottom at a portable scalar reference (Avx512Ifma/Avx512Vnni ->
// AvxIfma/AvxVnni -> scalar), so these run unconditionally too.

#[test]
fn madd52lo_u64_matches_scalar_across_lengths() {
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let src: Vec<u64> = (0..len).map(|i| i as u64 * 1000).collect();
        let a: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x1_0000_0007))
            .collect();
        let b: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x3_0000_0001) ^ 0xdead_beef)
            .collect();
        let mut out = vec![0u64; len];
        madd52lo_u64(&src, &a, &b, &mut out);
        let expect: Vec<u64> = (0..len)
            .map(|i| madd52lo_scalar(src[i], a[i], b[i]))
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn madd52lo_u64_panics_on_length_mismatch() {
    let src = [0u64; 2];
    let a = [0u64; 2];
    let b = [0u64; 1];
    let mut out = [0u64; 2];
    madd52lo_u64(&src, &a, &b, &mut out);
}

#[test]
fn madd52hi_u64_matches_scalar_across_lengths() {
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let src: Vec<u64> = (0..len).map(|i| i as u64).collect();
        let a: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x1_0000_0007))
            .collect();
        let b: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x3_0000_0001) ^ 0xdead_beef)
            .collect();
        let mut out = vec![0u64; len];
        madd52hi_u64(&src, &a, &b, &mut out);
        let expect: Vec<u64> = (0..len)
            .map(|i| madd52hi_scalar(src[i], a[i], b[i]))
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn madd52hi_u64_panics_on_length_mismatch() {
    let src = [0u64; 2];
    let a = [0u64; 2];
    let b = [0u64; 1];
    let mut out = [0u64; 2];
    madd52hi_u64(&src, &a, &b, &mut out);
}

#[test]
fn dpbusd_i32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 100] {
        let src: Vec<i32> = (0..len).map(|i| i as i32).collect();
        let a: Vec<u8> = (0..len * 4).map(|i| (i % 20) as u8 + 1).collect();
        let b: Vec<i8> = (0..len * 4).map(|i| ((i % 7) as i8) - 3).collect();
        let mut out = vec![0i32; len];
        dpbusd_i32(&src, &a, &b, &mut out);
        let expect: Vec<i32> = (0..len)
            .map(|j| {
                let sum: i64 = (0..4)
                    .map(|k| a[4 * j + k] as i64 * b[4 * j + k] as i64)
                    .sum();
                vnni_acc_wrapping(src[j], sum)
            })
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn dpbusd_i32_panics_on_length_mismatch() {
    let src = [0i32; 2];
    let a = [0u8; 8];
    let b = [0i8; 7];
    let mut out = [0i32; 2];
    dpbusd_i32(&src, &a, &b, &mut out);
}

#[test]
fn dpbusds_i32_saturates_at_i32_max() {
    let src = vec![i32::MAX; 5];
    let a = vec![u8::MAX; 20];
    let b = vec![i8::MAX; 20];
    let mut out = vec![0i32; 5];
    dpbusds_i32(&src, &a, &b, &mut out);
    assert!(out.iter().all(|&x| x == i32::MAX));
}

#[test]
fn dpwssd_i32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 100] {
        let src: Vec<i32> = (0..len).map(|i| i as i32).collect();
        let a: Vec<i16> = (0..len * 2).map(|i| (i as i16) - 50).collect();
        let b: Vec<i16> = (0..len * 2).map(|i| (i as i16) - 25).collect();
        let mut out = vec![0i32; len];
        dpwssd_i32(&src, &a, &b, &mut out);
        let expect: Vec<i32> = (0..len)
            .map(|j| {
                let sum: i64 = (0..2)
                    .map(|k| a[2 * j + k] as i64 * b[2 * j + k] as i64)
                    .sum();
                vnni_acc_wrapping(src[j], sum)
            })
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
#[should_panic]
fn dpwssd_i32_panics_on_length_mismatch() {
    let src = [0i32; 2];
    let a = [0i16; 4];
    let b = [0i16; 3];
    let mut out = [0i32; 2];
    dpwssd_i32(&src, &a, &b, &mut out);
}

#[test]
fn dpwssds_i32_saturates_at_i32_min() {
    let src = vec![i32::MIN; 4];
    let a = vec![i16::MIN; 8];
    let b = vec![i16::MAX; 8];
    let mut out = vec![0i32; 4];
    dpwssds_i32(&src, &a, &b, &mut out);
    assert!(out.iter().all(|&x| x == i32::MIN));
}

#[test]
fn p4fmadd_f32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 15, 16, 17, 33, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.5).collect();
        let b: [Vec<f32>; 4] = core::array::from_fn(|n| {
            (0..len)
                .map(|i| (n * len + i) as f32 * 0.25 - 10.0)
                .collect()
        });
        let c = [1.0f32, -2.0, 0.5, 4.0];
        let mut out = vec![0f32; len];
        p4fmadd_f32(&a, [&b[0], &b[1], &b[2], &b[3]], c, &mut out);
        let expect: Vec<f32> = (0..len)
            .map(|i| a[i] + b[0][i] * c[0] + b[1][i] * c[1] + b[2][i] * c[2] + b[3][i] * c[3])
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn p4fnmadd_f32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 15, 16, 17, 33, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.5).collect();
        let b: [Vec<f32>; 4] = core::array::from_fn(|n| {
            (0..len)
                .map(|i| (n * len + i) as f32 * 0.25 - 10.0)
                .collect()
        });
        let c = [1.0f32, -2.0, 0.5, 4.0];
        let mut out = vec![0f32; len];
        p4fnmadd_f32(&a, [&b[0], &b[1], &b[2], &b[3]], c, &mut out);
        let expect: Vec<f32> = (0..len)
            .map(|i| a[i] - b[0][i] * c[0] - b[1][i] * c[1] - b[2][i] * c[2] - b[3][i] * c[3])
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn p4fmadd_f32_panics_on_length_mismatch() {
    let a = [0f32; 4];
    let b0 = [0f32; 4];
    let b1 = [0f32; 3];
    let b2 = [0f32; 4];
    let b3 = [0f32; 4];
    let mut out = [0f32; 4];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        p4fmadd_f32(&a, [&b0, &b1, &b2, &b3], [0.0; 4], &mut out);
    }));
    assert!(result.is_err());
}

#[test]
fn p4dpwssd_i32_matches_scalar_across_lengths() {
    for len in [0usize, 1, 15, 16, 17, 33, 100] {
        let src: Vec<i32> = (0..len).map(|i| i as i32).collect();
        let a: [Vec<i16>; 4] = core::array::from_fn(|n| {
            (0..len * 2)
                .map(|i| ((n * len * 2 + i) as i16) - 50)
                .collect()
        });
        let b: [i16; 8] = [3, -2, 1, 0, -1, 5, 2, -4];
        let mut out = vec![0i32; len];
        p4dpwssd_i32(&src, [&a[0], &a[1], &a[2], &a[3]], b, &mut out);
        let expect: Vec<i32> = (0..len)
            .map(|j| {
                let mut acc: i64 = src[j] as i64;
                for n in 0..4 {
                    acc += a[n][2 * j] as i64 * b[2 * n] as i64
                        + a[n][2 * j + 1] as i64 * b[2 * n + 1] as i64;
                }
                acc as i32
            })
            .collect();
        assert_eq!(out, expect, "len={len}");
    }
}

#[test]
fn p4dpwssds_i32_saturates_at_i32_max() {
    let src = [i32::MAX; 4];
    let a = [[i16::MAX; 8]; 4];
    let b = [i16::MAX; 8];
    let mut out = [0i32; 4];
    p4dpwssds_i32(&src, [&a[0], &a[1], &a[2], &a[3]], b, &mut out);
    assert!(out.iter().all(|&x| x == i32::MAX));
}

#[test]
fn p4dpwssd_i32_panics_on_length_mismatch() {
    let src = [0i32; 4];
    let a0 = [0i16; 8];
    let a1 = [0i16; 7];
    let a2 = [0i16; 8];
    let a3 = [0i16; 8];
    let mut out = [0i32; 4];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        p4dpwssd_i32(&src, [&a0, &a1, &a2, &a3], [0i16; 8], &mut out);
    }));
    assert!(result.is_err());
}

type Ternary<T> = fn(crate::x86::FeatureSet, &[T], &[T], &[T], &mut [T]);
type TernaryKernel<T> = unsafe fn(&[T], &[T], &[T], &mut [T]) -> usize;
type Scalar3<T> = fn(T, T, T) -> T;
type P4 = fn(crate::x86::FeatureSet, &[f32], [&[f32]; 4], [f32; 4], &mut [f32]);
type P4Kernel = unsafe fn(&[f32], [&[f32]; 4], [f32; 4], &mut [f32]) -> usize;

/// The rungs below `Fma` (AVX, SSE) round the product first, as the scalar
/// fallback does, so they must equal it bit for bit, whichever one this CPU runs.
#[test]
fn the_multiply_add_family_below_fma_matches_scalar() {
    use crate::x86::auto_down;
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.3 - 2.0).collect();
        let b: Vec<f32> = (0..len).map(|i| 1.7 - i as f32 * 0.11).collect();
        let c: Vec<f32> = (0..len).map(|i| (i % 5) as f32 * 0.9 - 1.3).collect();
        let ops: [(Ternary<f32>, Scalar3<f32>); 4] = [
            (auto_down::fmadd_f32, |x, y, z| x * y + z),
            (auto_down::fmsub_f32, |x, y, z| x * y - z),
            (auto_down::fnmadd_f32, |x, y, z| -(x * y) + z),
            (auto_down::fnmsub_f32, |x, y, z| -(x * y) - z),
        ];
        let kernels: [[TernaryKernel<f32>; 2]; 4] = [
            [auto_down::fmadd_f32_sse, auto_down::fmadd_f32_avx],
            [auto_down::fmsub_f32_sse, auto_down::fmsub_f32_avx],
            [auto_down::fnmadd_f32_sse, auto_down::fnmadd_f32_avx],
            [auto_down::fnmsub_f32_sse, auto_down::fnmsub_f32_avx],
        ];
        for (n, ((down, scalar), kernels)) in ops.into_iter().zip(kernels).enumerate() {
            let mut out = vec![0.0; len];
            down(crate::x86::detect_features(), &a, &b, &c, &mut out);
            let want: Vec<f32> = (0..len).map(|i| scalar(a[i], b[i], c[i])).collect();
            assert_eq!(
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "f32 op {n} len={len}"
            );
            // Each rung by itself, where the CPU has it.
            let has = [cfg!(target_arch = "x86_64"), Avx::detect().is_some()];
            for (rung, kernel) in kernels.into_iter().enumerate().filter(|&(r, _)| has[r]) {
                let mut out = vec![0.0f32; len];
                // SAFETY: the rung's feature is present (checked above).
                let done = unsafe { kernel(&a, &b, &c, &mut out) };
                assert_eq!(done, len - len % [4, 8][rung]);
                assert!(
                    (0..done).all(|i| out[i].to_bits() == want[i].to_bits()),
                    "f32 op {n} rung {rung} len={len}"
                );
            }
        }
        let (a, b, c): (Vec<f64>, Vec<f64>, Vec<f64>) = (
            a.iter().map(|&x| x as f64 / 3.0).collect(),
            b.iter().map(|&x| x as f64).collect(),
            c.iter().map(|&x| x as f64).collect(),
        );
        let ops: [(Ternary<f64>, Scalar3<f64>); 4] = [
            (auto_down::fmadd_f64, |x, y, z| x * y + z),
            (auto_down::fmsub_f64, |x, y, z| x * y - z),
            (auto_down::fnmadd_f64, |x, y, z| -(x * y) + z),
            (auto_down::fnmsub_f64, |x, y, z| -(x * y) - z),
        ];
        let kernels: [[TernaryKernel<f64>; 2]; 4] = [
            [auto_down::fmadd_f64_sse, auto_down::fmadd_f64_avx],
            [auto_down::fmsub_f64_sse, auto_down::fmsub_f64_avx],
            [auto_down::fnmadd_f64_sse, auto_down::fnmadd_f64_avx],
            [auto_down::fnmsub_f64_sse, auto_down::fnmsub_f64_avx],
        ];
        for (n, ((down, scalar), kernels)) in ops.into_iter().zip(kernels).enumerate() {
            let has = [cfg!(target_arch = "x86_64"), Avx::detect().is_some()];
            let want: Vec<f64> = (0..len).map(|i| scalar(a[i], b[i], c[i])).collect();
            for (rung, kernel) in kernels.into_iter().enumerate().filter(|&(r, _)| has[r]) {
                let mut out = vec![0.0f64; len];
                // SAFETY: the rung's feature is present (checked above).
                let done = unsafe { kernel(&a, &b, &c, &mut out) };
                assert_eq!(done, len - len % [2, 4][rung]);
                assert!(
                    (0..done).all(|i| out[i].to_bits() == want[i].to_bits()),
                    "f64 op {n} rung {rung} len={len}"
                );
            }
            let mut out = vec![0.0; len];
            down(crate::x86::detect_features(), &a, &b, &c, &mut out);
            assert_eq!(
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "f64 op {n} len={len}"
            );
        }
    }
    // -(0 * 1) - 0 is -0, not +0.
    let mut out = [1.0f32; 9];
    auto_down::fnmsub_f32(
        crate::x86::detect_features(),
        &[0.0; 9],
        &[1.0; 9],
        &[0.0; 9],
        &mut out,
    );
    assert!(
        out.iter().all(|x| x.to_bits() == (-0.0f32).to_bits()),
        "{out:?}"
    );
}

#[test]
fn p4_multiply_add_below_avx512_matches_scalar() {
    use crate::x86::auto_down;
    for len in [0usize, 1, 3, 4, 7, 8, 9, 17, 100] {
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.3 - 2.0).collect();
        let bs: Vec<Vec<f32>> = (0..4)
            .map(|n| (0..len).map(|i| (i + n) as f32 * 0.17 - 1.0).collect())
            .collect();
        let b = [&bs[0][..], &bs[1][..], &bs[2][..], &bs[3][..]];
        let c = [0.5f32, -1.25, 3.0, 0.1];
        let rungs: [(f32, P4, [P4Kernel; 2]); 2] = [
            (
                1.0,
                auto_down::p4fmadd_f32,
                [auto_down::p4fmadd_f32_sse, auto_down::p4fmadd_f32_avx],
            ),
            (
                -1.0,
                auto_down::p4fnmadd_f32,
                [auto_down::p4fnmadd_f32_sse, auto_down::p4fnmadd_f32_avx],
            ),
        ];
        for (sign, down, kernels) in rungs {
            let has = [cfg!(target_arch = "x86_64"), Avx::detect().is_some()];
            let mut outs = vec![vec![0.0f32; len]];
            down(crate::x86::detect_features(), &a, b, c, &mut outs[0]);
            for (rung, kernel) in kernels.into_iter().enumerate().filter(|&(r, _)| has[r]) {
                let mut out = vec![0.0f32; len];
                // SAFETY: the rung's feature is present (checked above).
                let done = unsafe { kernel(&a, b, c, &mut out) };
                assert_eq!(done, len - len % [4, 8][rung]);
                out[done..].copy_from_slice(&outs[0][done..]);
                outs.push(out);
            }
            for out in outs {
                for i in 0..len {
                    let mut want = a[i];
                    for n in 0..4 {
                        if sign > 0.0 {
                            want += b[n][i] * c[n]
                        } else {
                            want -= b[n][i] * c[n]
                        }
                    }
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "sign {sign} len={len} i={i}"
                    );
                }
            }
        }
    }
}

/// Random values with the extremes and small numbers mixed in, so `lo > hi`,
/// `lo == hi`, equal lanes and the sign boundary all occur.
fn mixed_u64(n: usize, seed: u64) -> Vec<u64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let special = [0, 1, u64::MAX, 1 << 63, (1 << 63) - 1, 2, u64::MAX - 1];
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 4 {
                0 => special[(x % special.len() as u64) as usize],
                1 => x % 7,
                2 => (x % 7).wrapping_neg(),
                _ => x,
            }
        })
        .collect()
}

/// Every integer `clamp` kernel (AVX2, AVX-512 at 256 bit, `zmm`, and the
/// `auto_up` entry) against `x.max(lo).min(hi)`, at every length up to a
/// few vectors, with the neighbours of the output slice left untouched.
#[test]
fn clamp_ints_match_the_scalar_definition_on_every_tier() {
    macro_rules! check {
        ($T:ty, $conv:expr, $auto:ident, $slice:ident, $ymm:expr) => {{
            let conv: fn(u64) -> $T = $conv;
            let avx2 = super::Avx2::detect();
            let zmm = super::Avx512f::detect();
            for n in 0..=70usize {
                let a: Vec<$T> = mixed_u64(n, n as u64 + 1).into_iter().map(conv).collect();
                let lo: Vec<$T> = mixed_u64(n, n as u64 + 50).into_iter().map(conv).collect();
                let hi: Vec<$T> = mixed_u64(n, n as u64 + 99).into_iter().map(conv).collect();
                let want: Vec<$T> = (0..n).map(|i| a[i].max(lo[i]).min(hi[i])).collect();
                let (a, lo, hi) = (&a[..], &lo[..], &hi[..]);
                let mut runs: Vec<(&str, Box<dyn Fn(&mut [$T])>)> =
                    vec![("auto_up", Box::new(move |o: &mut [$T]| $auto(a, lo, hi, o)))];
                if let Some(t) = avx2 {
                    runs.push(("avx2", Box::new(move |o: &mut [$T]| t.$slice(a, lo, hi, o))));
                }
                if let Some(t) = zmm {
                    runs.push(("zmm", Box::new(move |o: &mut [$T]| t.$slice(a, lo, hi, o))));
                }
                let ymm: Option<fn(&[$T], &[$T], &[$T], &mut [$T])> = $ymm;
                if let Some(f) = ymm {
                    runs.push(("ymm", Box::new(move |o: &mut [$T]| f(a, lo, hi, o))));
                }
                for (name, run) in &runs {
                    let mut buf: Vec<$T> = vec![conv(0xAA); n + 8];
                    run(&mut buf[4..4 + n]);
                    assert_eq!(
                        &buf[4..4 + n],
                        &want[..],
                        "{} {name} n={n}",
                        stringify!($auto)
                    );
                    assert!(
                        buf[..4]
                            .iter()
                            .chain(&buf[4 + n..])
                            .all(|&v| v == conv(0xAA)),
                        "{} {name} n={n}: wrote outside out",
                        stringify!($auto)
                    );
                }
            }
        }};
    }
    type Clamp<T> = fn(&[T], &[T], &[T], &mut [T]);
    let vl = crate::x86::ops::avx512::avx512vl::Avx512FVl::detect();
    let ymm_i64: Option<Clamp<i64>> = vl.map(|_| {
        (|a: &[i64], l: &[i64], h: &[i64], o: &mut [i64]| {
            crate::x86::auto_ymm::clamp_i64(
                crate::x86::ops::avx512::avx512vl::Avx512FVl::detect().unwrap(),
                a,
                l,
                h,
                o,
            )
        }) as Clamp<i64>
    });
    let ymm_u64: Option<Clamp<u64>> = vl.map(|_| {
        (|a: &[u64], l: &[u64], h: &[u64], o: &mut [u64]| {
            crate::x86::auto_ymm::clamp_u64(
                crate::x86::ops::avx512::avx512vl::Avx512FVl::detect().unwrap(),
                a,
                l,
                h,
                o,
            )
        }) as Clamp<u64>
    });
    check!(
        i64,
        |v| v.cast_signed(),
        clamp_i64,
        clamp_i64_slice,
        ymm_i64
    );
    check!(u64, |v| v, clamp_u64, clamp_u64_slice, ymm_u64);
    check!(i32, |v| v as i32, clamp_i32, clamp_i32_slice, None);
    check!(u32, |v| v as u32, clamp_u32, clamp_u32_slice, None);
}

/// The narrow compares and selects on AVX2 and AVX-512BW (whole-slice
/// kernels: overlapping or masked tail) against the scalar definitions.
#[test]
fn narrow_compares_and_selects_match_the_scalar_definitions() {
    macro_rules! check {
        ($T:ty, $conv:expr, $tok:expr, $tier:literal; $($op:ident: |$x:ident, $y:ident| $def:expr),+) => {{
            let conv: fn(u64) -> $T = $conv;
            if let Some(t) = $tok {
                for n in 0..=150usize {
                    let a: Vec<$T> = mixed_u64(n, n as u64 + 3).into_iter().map(conv).collect();
                    let b: Vec<$T> = mixed_u64(n, n as u64 + 4).into_iter().map(conv).collect();
                    $(
                        let mut buf: Vec<$T> = vec![conv(0x55); n + 8];
                        t.$op(&a, &b, &mut buf[4..4 + n]);
                        for i in 0..n {
                            let ($x, $y) = (a[i], b[i]);
                            let want: $T = if $def { !0 } else { 0 };
                            assert_eq!(buf[4 + i], want, "{} {} n={n} i={i}", $tier, stringify!($op));
                        }
                        assert!(buf[..4].iter().chain(&buf[4 + n..]).all(|&v| v == conv(0x55)),
                            "{} {} n={n}: wrote outside out", $tier, stringify!($op));
                    )+
                }
            }
        }};
    }
    let avx2 = super::Avx2::detect();
    let bw = super::Avx512Bw::detect();
    check!(u8, |v| v as u8, avx2, "avx2"; cmpgt_u8_slice: |x, y| x > y, cmplt_u8_slice: |x, y| x < y,
        cmple_u8_slice: |x, y| x <= y, cmpge_u8_slice: |x, y| x >= y);
    check!(u16, |v| v as u16, avx2, "avx2"; cmpgt_u16_slice: |x, y| x > y, cmplt_u16_slice: |x, y| x < y,
        cmple_u16_slice: |x, y| x <= y, cmpge_u16_slice: |x, y| x >= y);
    check!(i8, |v| v as i8, avx2, "avx2"; cmple_i8_slice: |x, y| x <= y, cmpge_i8_slice: |x, y| x >= y);
    check!(i16, |v| v as i16, avx2, "avx2"; cmple_i16_slice: |x, y| x <= y, cmpge_i16_slice: |x, y| x >= y);
    check!(u8, |v| v as u8, bw, "avx512bw"; cmpeq_u8_slice: |x, y| x == y, cmpgt_u8_slice: |x, y| x > y,
        cmplt_u8_slice: |x, y| x < y, cmple_u8_slice: |x, y| x <= y, cmpge_u8_slice: |x, y| x >= y);
    check!(i8, |v| v as i8, bw, "avx512bw"; cmpeq_i8_slice: |x, y| x == y, cmpgt_i8_slice: |x, y| x > y,
        cmplt_i8_slice: |x, y| x < y, cmple_i8_slice: |x, y| x <= y, cmpge_i8_slice: |x, y| x >= y);
    check!(u16, |v| v as u16, bw, "avx512bw"; cmpeq_u16_slice: |x, y| x == y, cmpgt_u16_slice: |x, y| x > y,
        cmplt_u16_slice: |x, y| x < y, cmple_u16_slice: |x, y| x <= y, cmpge_u16_slice: |x, y| x >= y);
    check!(i16, |v| v as i16, bw, "avx512bw"; cmpeq_i16_slice: |x, y| x == y, cmpgt_i16_slice: |x, y| x > y,
        cmplt_i16_slice: |x, y| x < y, cmple_i16_slice: |x, y| x <= y, cmpge_i16_slice: |x, y| x >= y);
    macro_rules! select {
        ($T:ty, $conv:expr, $f:ident) => {
            let conv: fn(u64) -> $T = $conv;
            if let Some(t) = bw {
                for n in 0..=150usize {
                    let a: Vec<$T> = mixed_u64(n, n as u64 + 3).into_iter().map(conv).collect();
                    let b: Vec<$T> = mixed_u64(n, n as u64 + 4).into_iter().map(conv).collect();
                    let m: Vec<$T> = mixed_u64(n, n as u64 + 5).into_iter().map(conv).collect();
                    let mut buf: Vec<$T> = vec![conv(0x55); n + 8];
                    t.$f(&a, &b, &m, &mut buf[4..4 + n]);
                    for i in 0..n {
                        let want = if m[i] != 0 { b[i] } else { a[i] };
                        assert_eq!(buf[4 + i], want, "{} n={n} i={i}", stringify!($f));
                    }
                    assert!(
                        buf[..4]
                            .iter()
                            .chain(&buf[4 + n..])
                            .all(|&v| v == conv(0x55))
                    );
                }
            }
        };
    }
    select!(u8, |v| v as u8, select_u8_slice);
    select!(i8, |v| v as i8, select_i8_slice);
    select!(u16, |v| v as u16, select_u16_slice);
    select!(i16, |v| v as i16, select_i16_slice);
}

/// The AVX2 byte shifts (whole-slice kernel, overlapping tail) against the
/// scalar `wrapping_shl` / `wrapping_shr`, for counts past 7 too.
#[test]
fn byte_shifts_match_the_scalar_definitions() {
    macro_rules! imm {
        ($t:ident; $($k:literal)+) => {$(
            for n in 0..=150usize {
                let a: Vec<u8> = mixed_u64(n, n as u64 + 8).into_iter().map(|v| v as u8).collect();
                let ai: Vec<i8> = a.iter().map(|&v| v.cast_signed()).collect();
                let (mut o, mut oi) = (vec![0u8; n], vec![0i8; n]);
                $t.shl_u8_slice::<$k>(&a, &mut o);
                assert!((0..n).all(|i| o[i] == a[i].wrapping_shl($k)), "shl_u8 {} n={n}", $k);
                $t.shr_u8_slice::<$k>(&a, &mut o);
                assert!((0..n).all(|i| o[i] == a[i].wrapping_shr($k)), "shr_u8 {} n={n}", $k);
                $t.shl_i8_slice::<$k>(&ai, &mut oi);
                assert!((0..n).all(|i| oi[i] == ai[i].wrapping_shl($k)), "shl_i8 {} n={n}", $k);
                $t.shr_i8_slice::<$k>(&ai, &mut oi);
                assert!((0..n).all(|i| oi[i] == a[i].wrapping_shr($k).cast_signed()), "shr_i8 {} n={n}", $k);
                $t.sra_i8_slice::<$k>(&ai, &mut oi);
                assert!((0..n).all(|i| oi[i] == ai[i].wrapping_shr($k)), "sra_i8 {} n={n}", $k);
            }
        )+};
    }
    if let Some(t) = super::Avx2::detect() {
        imm!(t; 0 1 3 7 8 9);
    }
    if let Some(t) = super::Avx512Bw::detect() {
        imm!(t; 0 1 3 7 8 9);
    }
}

/// The AVX-512BW byte multiply (and the `auto_up` entry) against `wrapping_mul`.
#[test]
fn byte_multiplies_match_wrapping_mul() {
    let bw = super::Avx512Bw::detect();
    for n in 0..=150usize {
        let a: Vec<u8> = mixed_u64(n, n as u64 + 11)
            .into_iter()
            .map(|v| v as u8)
            .collect();
        let b: Vec<u8> = mixed_u64(n, n as u64 + 12)
            .into_iter()
            .map(|v| (v >> 3) as u8)
            .collect();
        let (ai, bi): (Vec<i8>, Vec<i8>) = (
            a.iter().map(|&v| v.cast_signed()).collect(),
            b.iter().map(|&v| v.cast_signed()).collect(),
        );
        let (mut o, mut oi) = (vec![0u8; n + 1], vec![0i8; n]);
        mul_u8(&a, &b, &mut o[..n]);
        mul_i8(&ai, &bi, &mut oi);
        assert!(
            (0..n).all(|i| o[i] == a[i].wrapping_mul(b[i])),
            "auto mul_u8 n={n}"
        );
        assert!(
            (0..n).all(|i| oi[i] == ai[i].wrapping_mul(bi[i])),
            "auto mul_i8 n={n}"
        );
        if let Some(t) = bw {
            o[n] = 0x5A;
            t.mul_u8_slice(&a, &b, &mut o[..n]);
            t.mul_i8_slice(&ai, &bi, &mut oi);
            assert!(
                (0..n).all(|i| o[i] == a[i].wrapping_mul(b[i])),
                "bw mul_u8 n={n}"
            );
            assert!(
                (0..n).all(|i| oi[i] == ai[i].wrapping_mul(bi[i])),
                "bw mul_i8 n={n}"
            );
            assert_eq!(o[n], 0x5A, "bw mul_u8 n={n}: wrote past out");
        }
    }
}

/// The AVX2 32/64-bit whole-slice kernels (`vpmaskmov` tail) against the
/// scalar definitions, with the extremes and the sign boundary mixed in.
#[test]
fn avx2_wide_kernels_match_the_scalar_definitions() {
    let Some(t) = super::Avx2::detect() else {
        return;
    };
    macro_rules! check {
        ($T:ty, $conv:expr; $($op:ident: |$x:ident, $y:ident| $def:expr),+) => {{
            let conv: fn(u64) -> $T = $conv;
            for n in 0..=40usize {
                let a: Vec<$T> = mixed_u64(n, n as u64 + 21).into_iter().map(conv).collect();
                let b: Vec<$T> = mixed_u64(n, n as u64 + 22).into_iter().map(conv).collect();
                $(
                    let mut buf: Vec<$T> = vec![conv(0x77); n + 8];
                    t.$op(&a, &b, &mut buf[4..4 + n]);
                    for i in 0..n {
                        let ($x, $y) = (a[i], b[i]);
                        let want: $T = $def;
                        assert_eq!(buf[4 + i], want, "{} n={n} i={i} a={} b={}", stringify!($op), a[i], b[i]);
                    }
                    assert!(buf[..4].iter().chain(&buf[4 + n..]).all(|&v| v == conv(0x77)),
                        "{} n={n}: wrote outside out", stringify!($op));
                )+
            }
        }};
    }
    let mask64 = |b: bool| if b { u64::MAX } else { 0 };
    let mask32 = |b: bool| if b { u32::MAX } else { 0 };
    check!(u64, |v| v;
        cmpgt_u64_slice: |x, y| mask64(x > y), cmplt_u64_slice: |x, y| mask64(x < y),
        cmple_u64_slice: |x, y| mask64(x <= y), cmpge_u64_slice: |x, y| mask64(x >= y),
        min_u64_slice: |x, y| x.min(y), max_u64_slice: |x, y| x.max(y),
        mullo_u64_slice: |x, y| x.wrapping_mul(y));
    check!(i64, |v| v.cast_signed();
        cmplt_i64_slice: |x, y| mask64(x < y).cast_signed(), cmple_i64_slice: |x, y| mask64(x <= y).cast_signed(),
        cmpge_i64_slice: |x, y| mask64(x >= y).cast_signed(),
        min_i64_slice: |x, y| x.min(y), max_i64_slice: |x, y| x.max(y),
        mullo_i64_slice: |x, y| x.wrapping_mul(y));
    check!(u32, |v| v as u32;
        cmpgt_u32_slice: |x, y| mask32(x > y), cmplt_u32_slice: |x, y| mask32(x < y),
        cmple_u32_slice: |x, y| mask32(x <= y), cmpge_u32_slice: |x, y| mask32(x >= y));
    check!(i32, |v| v as i32;
        cmplt_i32_slice: |x, y| mask32(x < y).cast_signed(), cmple_i32_slice: |x, y| mask32(x <= y).cast_signed(),
        cmpge_i32_slice: |x, y| mask32(x >= y).cast_signed());
    for n in 0..=40usize {
        let a: Vec<i64> = mixed_u64(n, n as u64 + 23)
            .into_iter()
            .map(|v| v.cast_signed())
            .collect();
        let mut buf = vec![0x77i64; n + 8];
        t.abs_i64_slice(&a, &mut buf[4..4 + n]);
        assert!(
            (0..n).all(|i| buf[4 + i] == a[i].wrapping_abs()),
            "abs_i64 n={n}"
        );
        assert!(
            buf[..4].iter().chain(&buf[4 + n..]).all(|&v| v == 0x77),
            "abs_i64 n={n}"
        );
    }
}

/// ns/element of the AVX2 and AVX-512BW slice methods behind `auto_up` (the
/// rungs a Zen 4/5 never reaches through `auto_up` itself): 1024 elements,
/// and ns per call at 7 and 45 elements. `cargo test --release --
/// --ignored --nocapture slice_method_throughput`.
#[test]
#[ignore = "timing, not a check"]
fn slice_method_throughput() {
    use std::hint::black_box;
    use std::time::Instant;
    fn time(n: usize, reps: usize, f: &mut dyn FnMut()) -> f64 {
        let mut best = f64::MAX;
        for _ in 0..7 {
            let t0 = Instant::now();
            for _ in 0..reps {
                f();
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (n * reps) as f64);
        }
        best
    }
    macro_rules! row {
        ($tier:literal, $t:expr, $T:ty, $conv:expr, $($op:ident)+) => {{
            let conv: fn(u64) -> $T = $conv;
            let a: Vec<$T> = mixed_u64(1024, 1).into_iter().map(conv).collect();
            let b: Vec<$T> = mixed_u64(1024, 2).into_iter().map(conv).collect();
            let mut o: Vec<$T> = vec![conv(0); 1024];
            $(
                let long = time(1024, 20000, &mut || $t.$op(black_box(&a), &b, &mut o));
                let s7 = time(1, 2_000_000, &mut || $t.$op(black_box(&a[..7]), &b[..7], &mut o[..7]));
                let s45 = time(1, 2_000_000, &mut || $t.$op(black_box(&a[..45]), &b[..45], &mut o[..45]));
                eprintln!("| {} {} | {long:.4} | {s7:.1} | {s45:.1} |", $tier, stringify!($op));
            )+
        }};
    }
    eprintln!("| op | ns/elem (1024) | ns/call len 7 | ns/call len 45 |\n|---|---|---|---|");
    if let Some(t) = super::Avx2::detect() {
        row!("avx2", t, u64, |v| v, cmpgt_u64_slice cmple_u64_slice min_u64_slice max_u64_slice mullo_u64_slice);
        row!("avx2", t, i64, |v| v.cast_signed(), cmple_i64_slice min_i64_slice mullo_i64_slice);
        row!("avx2", t, u32, |v| v as u32, cmpgt_u32_slice cmple_u32_slice cmpge_u32_slice);
        row!("avx2", t, i32, |v| v as i32, cmple_i32_slice add_i32_slice);
        row!("avx2", t, u8, |v| v as u8, add_u8_slice min_u8_slice cmpgt_u8_slice);
        row!("avx2", t, u16, |v| v as u16, add_u16_slice cmpgt_u16_slice);
        let a: Vec<i64> = mixed_u64(1024, 3)
            .into_iter()
            .map(|v| v.cast_signed())
            .collect();
        let mut o = vec![0i64; 1024];
        let long = time(1024, 20000, &mut || t.abs_i64_slice(black_box(&a), &mut o));
        eprintln!("| avx2 abs_i64_slice | {long:.4} | | |");
        row!("avx2", t, u8, |v| v as u8, mul_u8_slice);
        let a: Vec<u8> = mixed_u64(1024, 4).into_iter().map(|v| v as u8).collect();
        let ai: Vec<i8> = a.iter().map(|&v| v.cast_signed()).collect();
        let (mut o, mut oi) = (vec![0u8; 1024], vec![0i8; 1024]);
        let shl = time(1024, 20000, &mut || {
            t.shl_u8_slice::<3>(black_box(&a), &mut o)
        });
        let sra = time(1024, 20000, &mut || {
            t.sra_i8_slice::<3>(black_box(&ai), &mut oi)
        });
        eprintln!("| avx2 shl_u8_slice::<3> | {shl:.4} | | |");
        eprintln!("| avx2 sra_i8_slice::<3> | {sra:.4} | | |");
    }
    if let Some(t) = super::Avx512Bw::detect() {
        row!("bw", t, u8, |v| v as u8, add_u8_slice mul_u8_slice cmpgt_u8_slice);
        let a: Vec<u8> = mixed_u64(1024, 4).into_iter().map(|v| v as u8).collect();
        let mut o = vec![0u8; 1024];
        let shl = time(1024, 20000, &mut || {
            t.shl_u8_slice::<3>(black_box(&a), &mut o)
        });
        let ai: Vec<i8> = a.iter().map(|&v| v.cast_signed()).collect();
        let mut oi = vec![0i8; 1024];
        let sra = time(1024, 20000, &mut || {
            t.sra_i8_slice::<3>(black_box(&ai), &mut oi)
        });
        eprintln!(
            "| bw shl_u8_slice::<3> | {shl:.4} | | |\n| bw sra_i8_slice::<3> | {sra:.4} | | |"
        );
    }
}

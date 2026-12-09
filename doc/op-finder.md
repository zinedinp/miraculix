# Op finder: intrinsic name to miraculix name

miraculix names ops `<op>_<type>x<lanes>` (`movemask_i8x16`,
`select_i8x64`), not after the Intel / Arm intrinsics. Grepping for
`_mm512_test_epi8_mask` finds nothing, or only a private helper. Use these
tables, or search the rustdoc (`cargo doc --open`) for the operation.

## x86

| You want | miraculix | File |
|---|---|---|
| `vpmovb2m` (byte sign bits to `u64`) | `Avx512Bw::movepi8_mask`, also `movepi16/32/64_mask`; `Vl` tokens for 128/256 | `x86/ops/avx512/kmask/bridge.rs` |
| `vpmovm2b` (mask to vector) | `Avx512Bw::movm_epi8` and siblings | `kmask/bridge.rs` |
| `kand`, `kshift`, `ktest` | `kmask/logic.rs`, `shift.rs`, `ktest.rs` | `x86/ops/avx512/kmask/` |
| 64-lane blend | `Avx512Bw::select_i8x64(a, b, mask)` (vector mask), `mask_blend_u8x64(k, a, b)` (`u64` mask) | `avx512bw.rs` |
| Byte bit test to `u64` | `Avx512Bw::test_u8x64_mask(a, b)` | `avx512bw.rs` |
| `pmovmskb` | `Sse2::movemask_i8x16`, `Avx2::movemask_i8x32` | `sse2.rs`, `avx2.rs` |
| `pshufb` | `Ssse3::shuffle_i8x16`, `Avx2::shuffle_i8x32`, `Avx512Bw::shuffle_i8x64` | |
| `vpermb` / `vpermi2b` | `Avx512Vbmi::permutexvar_u8x64` / `permutex2var_u8x64` | `avx512vbmi.rs` |
| `cvtps2pd` / `cvtpd2ps` | `Sse2::cvt_f32x4_to_f64x2`, `Avx::cvt_f32x4_to_f64x4`, `Avx512f::cvt_f32x8_to_f64x8` (+ reverse) | |
| `punpckl*` / `punpckh*` | `unpack{lo,hi}_u8x16` (Sse2), `_u8x32/_i16x16/_i32x8/_i64x4` (Avx2), `_u8x64/_i16x32` (Avx512Bw), `_i32x16/_i64x8` (Avx512f) | |
| `pmovzxbw` | `Sse41::cvtepu8_u16x8`, `Avx2::cvtepu8_u16x16`, `Avx512Bw::cvtepu8_u16x32` | |
| `psllw` / `psrlw` (runtime count) | `sll_u16x8` / `srl_u16x8` (Sse2), `x16` (Avx2), `x32` (Avx512Bw) | |
| `pslld` / `psrld` / `psrad` (runtime count in `xmm`, one for all lanes) | `sll_i32x4` / `sll_u32x4`, `srl_u32x4` / `srl_i32x4` (logical), `sra_count_i32x4` (Sse2); `x8` (Avx2), `x16` (Avx512f). `count >= 32`: 0, or the sign for `sra_count`. `sra_*::<IMM>` is the immediate form, `srav_*` the per-lane one | `extra.rs` |
| Horizontal `u16` max (`phminposuw` of the complement) | `Sse41::reduce_max_u16x8`, `Avx2::reduce_max_u16x16`, `Avx512Bw::reduce_max_u16x32`; Neon `reduce_max_u16x8` (= `maxv_u16x8`, `umaxv`) | `extra.rs` |
| `movq`, `movd` loads | `Sse2::loadl_u8x8`, `cvtsi32_u32x4`, `cvtsi64_u64x2` | |
| `vperm2i128`, `vbroadcasti128`, `vpermt2q` | `Avx2::permute2x128_i64x4`, `Avx2::broadcast_u8x16_to_x32`, `Avx512f::broadcast_u8x16_to_x64`, `Avx512f::permutex2var_u64x8` | |
| `vpermt2d` / `vpermi2d` (two-source dword permute) | `Avx512f::permutex2var_i32x16` / `_u32x16`, `Avx512FVl::permutex2var_i32x8` / `_u32x8` (`idx` as `u32`; bit 4 / bit 3 picks `b`) | `extra.rs` |
| `pmovzxwd` (`u16` to `i32`) | `Sse41::cvtepu16_i32x4`, `Avx2::cvtepu16_i32x8`, `Avx512f::cvtepu16_i32x16` | `extra.rs` |
| `vpmovdw` (truncating `i32` to `u16`) | `Avx512f::cvtepi32_u16x16`, `Avx512FVl::cvtepi32_u16x8` | `extra.rs` |
| `vpmovusdw` (`u32` to `u16`, unsigned saturation) | `Avx512f::cvtusepi32_u16x16`, `Avx512FVl::cvtusepi32_u16x8` (input `u32`: a negative `i32` saturates to 65535) | `extra.rs` |
| `packusdw` (`i32` to `u16`, `clamp(x, 0, 65535)`) | `Sse41::packus_i32x4`; `Avx2::packus_i32x8` (per 128-bit lane), in order `Avx2::packus_i32x8_to_u16x8` / `packus_i32x16_to_u16x16` / `packus_i32x8x2_to_u16x16` (two halves) (+ `vpermq`) | `extra.rs` |
| `maskz_loadu` / `mask_storeu` tails | `partial_load_*` / `partial_store_*`: `Avx512f` (`f32/i32/u32x16`, `f64/i64/u64x8`), `Avx512Bw` (`i16/u16x32`), `Avx512BwVl` (`i16/u16x16`), `Avx512FVl` (`i32/u32x8`), `Avx2` (`vpmaskmov`, `i32/u32x8`, `i64/u64x4`); the first `min(len, lanes)` elements of any slice. Every `k`-masked form builds its mask with one formula, so a load and a store of the same length share one `k` register | `avx512f.rs`, `avx2.rs`, `extra.rs` |
| `Avx512BwVl` from a `V4` bundle | `V4::avx512bw_vl()` | `bundles.rs` |
| Uncached CPUID probe | `x86::detect_features_fresh()` + `Token::from_features` | `x86/mod.rs` |

## Neon (AArch64)

The `Neon` token's extras (`aarch64/ops/neon/extra.rs`) use the x86 names
where the operation is the same, so a byte kernel can be written once:

| Need | Name |
|---|---|
| f32 / f64 converts | `cvt_f32x4_to_f64x2`, `cvt_f64x2_to_f32x4`, `cvt_f32x4_to_f64x4`, `cvt_f64x4_to_f32x4`, `cvt_f32x2_to_f64x2`, `cvt_high_f32x4_to_f64x2`, `cvt_f64x2_to_f32x2` |
| `u16` to `i32`, `i32` to `u16` (saturating) | `cvtepu16_i32x4` (`ushll`), `cvtepu16_high_i32x4` (`ushll2`, the high 4 lanes), `packus_i32x4` (`sqxtun` + `sqxtun2`); also on wasm `Simd128` (`extend_low/high_i16x8_u`, `narrow_i32x4_u`) |
| Horizontal `u16` max | `reduce_max_u16x8` (x86 name for `maxv_u16x8`, `umaxv`) |
| Byte `movemask` | `movemask_i8x16` (sign-bit semantics, like `Sse2`) |
| Byte interleave | `zip1_u8x16` / `zip2_u8x16` (also `unpacklo_u8x16` / `unpackhi_u8x16`), `zip1_u8x8` / `zip2_u8x8` |
| Bit test per byte (`vtstq_u8`) | `test_u8x16` |
| Table lookup (`vqtbl*`) | `tbl_u8x16`, `tbx_u8x16`, `tbl4_u8x64`, `tbx4_u8x64`, `lookup_u8x256`. Out of range gives 0 / keeps the fallback; not `pshufb` semantics |
| Horizontal add | `vaddvq_u8` and friends (128-bit forms) |
| 8-byte ops | `srli_u8x8::<N>`, `sum_u8x8` |

## RISC-V (`Rvv`)

Slice kernels, not fixed-width ops (any VLEN):

| You want | miraculix |
|---|---|
| `out = w0 a + w1 b` / `+ w2 c` (`vmul.vx` + `vmacc.vx`, wrapping `i32`) | `Rvv::weighted_sum2_i32`, `Rvv::weighted_sum3_i32` |
| One row of a 3x3 fixed-point matrix with offsets, shift and clamp | `Rvv::split_affine3_i32` with a `SplitAffineRow` (scalar reference `SplitAffineRow::eval`) |

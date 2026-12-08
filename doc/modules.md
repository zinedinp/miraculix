# Architecture-independent modules

These exist on every target and need no token. `circle` and `calculus` are
the portable (scalar) halves of slice functions whose SIMD versions live in
`x86::reduce` and `aarch64::reduce`; both halves give the same bits.

## `cache`

Cache sizes per core class, detected once and cached like the SIMD features:
`cache::detect()` (process-wide, one atomic load after the first call),
`cache::detect_fresh()`, `cache::warm_up()`.

The result is a `CacheMatrix`: one row (`CoreClass`) per distinct cache
configuration, one column per `Level` (`L1d`, `L1i`, `L2`, `L3`). Each cell
is a `Cache` with `size`, `line`, `ways` and `shared_by` (logical CPUs
sharing the instance). Identical rows merge, so a symmetric CPU has one row.
Asymmetric CPUs get several: Intel P/E cores, Arm big.LITTLE, Apple P/E
clusters, AMD X3D with one stacked CCD.

```rust
use miraculix::cache::{self, Level};

let m = cache::detect();
// Fits on every core class, even with SMT siblings busy.
let l1d = m.min_per_thread(Level::L1d).unwrap_or(32 * 1024);
// Huffman decode table: 4-byte entries in half of L1d.
let bits = cache::table_bits(l1d / 2, 4).clamp(9, 13);
println!("{m}"); // prints the matrix as a table
```

| Target | Source | Rows |
|---|---|---|
| Linux / Android (any arch) | sysfs `cpuN/cache/indexM/` | every online CPU |
| Windows | `GetLogicalProcessorInformationEx(RelationCache)` | every CPU |
| macOS / iOS | `sysctlbyname("hw.perflevelN.*")` | one per performance level |
| x86 fallback, no OS | `CPUID` leaf 4 / `0x8000_001D` / AMD `0x8000_0005..6` | calling core only |
| PowerPC Linux without sysfs | auxv `AT_L1I/L1D/L2/L3_CACHE*` | one |
| wasm, other bare metal | - | none (`CacheMatrix::EMPTY`; fill one with `CacheMatrix::push`) |

Things to know:

- `CPUID` describes only the core it runs on. On a hybrid Intel CPU without
  an OS source the matrix has one row and `is_complete()` is `false`. Its
  `shared_by` is the maximum the core *could* share with (it counts SMT
  threads even with SMT off).
- Row order is detection order and does not say which class is faster.
- `min_size`, `max_size`, `min_per_thread` and `line_size` cover every CPU,
  even past `MAX_CLASSES` (8) rows.
- Apple reports no associativity (`ways == 0`) and no SLC; Arm device trees
  sometimes report levels without sizes. Unknown fields are `0`.

## `prefetch`

`miraculix::prefetch::{read, write, instruction}` with a `Locality` (`L1`,
`L2`, `L3`, `Streaming`).

```rust
use miraculix::prefetch::{read, Locality};
read(data.as_ptr().wrapping_add(256), Locality::L1);
```

Safe: a prefetch is a hint and never faults, even on a bad address.

| Target | Instructions |
|---|---|
| x86 | `prefetcht0/t1/t2/nta`, `prefetchw` (detected, PRFCHW) |
| AArch64 | `prfm` |
| ARM | `pld` / `pli` (with `nightly-arm-neon`) |
| RISC-V | Zicbop hints (no detection needed: they are `ori x0` encodings) |
| LoongArch64 | `preld` |
| PowerPC | `dcbt` / `dcbtst` |
| elsewhere | no-op |

## `formats`

Number formats used by matrix engines and quantised models, converted on the
CPU:

| Format | Where |
|---|---|
| FP8 (E4M3, E5M2), FP6, FP4, FP16, BF16 | `MiniFloat` |
| OCP MX, NVFP4 | `mx` (block size via the `*_block` functions) |
| Packed INT1 / INT2 / INT4 | `int` |
| TF32 | `tf32` |
| Tenstorrent `BFP_B` (`Bfp8_b`, `Bfp4_b`, `Bfp2_b`) | `bfp`, with AVX-512 and RVV fast paths; checked bit for bit against tt-metal via `scripts/tt-oracle` |
| GGUF `Q8_0`, `Q6_K` decode | `gguf`, checked against ggml via `scripts/gguf-oracle` |

## `cast`

Scalar casts that name what happens to a value that doesn't fit, for code
that lints `as` (Clippy's `cast_*` lints). `use miraculix::cast::Cast;` adds
them as methods to every primitive number; lossless conversions stay `From`.

| Method | From → to | A value that doesn't fit |
|---|---|---|
| `nearest_as::<T>()` | int → float, `f64` → `f32` | rounds to nearest, ties to even (as `as`) |
| `saturating_as::<T>()` | float → int | fraction dropped, clamped, NaN → 0 (as `as`) |
| `saturating_as::<T>()` | int → int | clamped to `T::MIN`/`T::MAX` |
| `wrapping_as::<T>()` | int → int | keeps the low bits (as `as`) |
| `checked_as::<T>()` | int → int, float → int | `None` |

## `mmio`

`miraculix::mmio::{copy_to_wc, copy_from_wc}` copy into and out of
write-combining memory (PCIe BARs of accelerator cards).

| Tier | Store / load body | Needs |
|---|---|---|
| `WcTier::Avx512` | 64-byte `vmovntdq` / `vmovntdqa` | AVX-512 |
| `WcTier::Avx2` | 32-byte non-temporal | AVX2 |
| `WcTier::Sse` | 16-byte non-temporal | SSE4.1 |
| `WcTier::Volatile` | volatile `u32` | any arch |

Every copy ends with one store fence after **all** its stores (`sfence` on
x86, `dmb oshst` on AArch64, `fence ow,ow` on RISC-V), so a doorbell write
you issue afterwards cannot overtake the data. `wc_tier()` tells you which
tier runs; `copy_*_with(tier, ..)` panics if the CPU lacks `tier`. These functions are
`unsafe`: you vouch that the device range is mapped and valid. They are for
memory behind the mapping (L1, GDDR); device registers need your own
dword-exact accesses.

## `circle`

Circle functions: angle units, π constants, `sin` / `cos` / `sin_cos` and
`wrap` on slices. A module directory, one file per concern (the crate keeps
arch-independent math at the top level, like `formats/`; the SIMD kernels
stay in `x86/circle.rs` and `aarch64/circle.rs` and import from here):

```
src/circle.rs          module root, portable slice functions, docs
src/circle/consts.rs   π fractions and unit factors, f32 + f64, correctly rounded
src/circle/units.rs    Angle, convert_f64/f32, exact reduction in a unit (unit_rem!, exact_rem)
src/circle/wrap.rs     wrap into [-T/2, T/2)
src/circle/reduce.rs   reduction by π/2: Cody-Waite (sincos_reduce!), Payne-Hanek + 2/π table
src/circle/kernel.rs   fdlibm sin/cos kernels, quadrant and zero rules (trig_eval!)
src/circle/scalar.rs   scalar paths, slow cases (huge, inf, NaN), lane-op contract
src/circle/slices.rs   slice loops and the API generator shared by the SIMD modules
src/circle/test/       units.rs (constants vs big-integer π), trig.rs, wrap.rs, arch.rs
```

### API

Every function takes an [`Angle`] unit instead of having one function per
unit:

| Unit | Turn | Quarter turn | Matches |
|---|---|---|---|
| `Radians` | 2π | π/2 | `f64::sin` |
| `Degrees` | 360 | 90 | |
| `Turns` | 1 | 0.25 | `sin(2πx)` |
| `HalfTurns` | 2 | 0.5 | IEEE 754-2019 `sinPi` / `cosPi` |
| `Gon` | 400 | 100 | |

| Functions (`x86::reduce`, `aarch64::reduce`, `wasm::reduce`, each also `_with(tier, ..)`; portable ones in `circle`) | |
|---|---|
| `sin_f64`, `cos_f64`, `sin_cos_f64`, `sin_f32`, `cos_f32`, `sin_cos_f32` | unfused family |
| `sin_f64_fma`, ..., `sin_cos_f32_fma` | fused family |
| `wrap_f64`, `wrap_f32` | into `[-T/2, T/2)` |
| `circle::convert_f64`, `circle::convert_f32` | between units |

One enum instead of 5 × 12 functions keeps the surface to what differs in
type or result bits (type, family); the unit is data, and a kernel picks its
reduction once per call, not per element.

### Two families

- **Unfused** (`sin_f64`, ...): no FMA anywhere; every tier (AVX-512F, AVX2,
  SSE2, Neon, wasm simd128, scalar) runs the same IEEE operations in the same order, so the
  results are **bit-identical on every CPU**.
- **Fused** (`sin_f64_fma`, ...): the two kernel polynomials use FMA.
  AVX-512F, AVX2+FMA and Neon use the hardware; every other tier uses a
  correctly rounded software `fma`, so the fused family is bit-identical
  everywhere too. In SIMD lanes (SSE2, AVX2 without FMA, wasm simd128;
  `src/poly/softfma.rs`) it is Boldo-Melquiond's emulation: exact product
  (Veltkamp split), two-sum with the addend, the low parts added with
  round-to-odd, one final rounding; a vector with a lane outside
  `2^-450 <= |a|, |b| <= 2^450`, `c = 0` or `2^-900 <= |c| <= 2^900` (or
  inf / NaN) goes lane by lane through the scalar `fma` (`src/poly/fma.rs`:
  the same float algorithm in that range, a 128-bit integer product outside
  it). `f32` goes through an exact `f64` product and round-to-odd. About
  15x the unfused cost on SSE2 and 7x on AVX2 (was ~30-150x). The tests
  prove the identity by comparing every tier with the scalar software path
  bit for bit, and every software `fma` (scalar and each SIMD binding)
  against `mul_add` on 2M + 4M edge cases plus 1M in-range and 1M random
  cases. The fdlibm kernel adds the
  polynomial as a small correction, so fusing rarely changes the result
  (about 6 in 100 000 on `[-π/4, π/4]`) and does not change the error bound.

### Accuracy

`f64`: error < 1 ulp for every unit and magnitude, both families. Measured
maximum against an independent double-double reference (`fmod` reduction in
the unit, Taylor kernel):

| Unit | Unfused | Fused |
|---|---|---|
| Radians | 0.79 | 0.79 |
| Degrees | 0.76 | 0.76 |
| Turns | 0.76 | 0.76 |
| Half turns | 0.76 | 0.76 |
| Gon | 0.76 | 0.76 |

(1M inputs per unit: small, medium, next to quarter turns, tiny, huge up to
`2^1020`; radians also 1M per range below 2^21 and the Payne-Hanek range
against `std`.)

`f32`: computed in `f64` lanes with a path sized for `f32` arguments
(`trig_eval_f32!`): a Cody-Waite reduction with π/2 in 24-bit parts
(`PIO2_SPLIT24`; the first two subtractions exact, no double-double tail),
for the other units the exact remainder times the unit factor (`r * c_hi +
r * c_lo`), and the fdlibm polynomials without the tail term; then one
rounding to `f32`. A few `f64` ulps before that rounding. **Correctly
rounded**: exhaustive check over all 2^32 inputs, every unit, both families
(`cargo test --release -- --ignored f32_exhaustive`, 43 billion cases, 5
minutes on 16 threads): maximum 0.5 ulp, and every result equals the
reference (`std` for radians, an exact-reduction reference for the other
units) rounded to `f32`. About 10-25% faster than the `f64` functions.

Non-radian units reduce **exactly** in their own unit (`r = x - n * quarter`,
proof in `circle/units.rs`), then convert the small `r` to radians with a
double-double factor; huge arguments take `x mod turn` with integers first.
So quarter turns are exact (`sin(90°) = 1`, `cos(90°) = 0`), and zeros follow
IEEE 754-2019 §9.2.1: `sinPi(+n) = +0`, `sinPi(-n) = -0`, `cosPi(n + ½) = +0`
(same rule in every unit). `sin(30°)`, `cos(60°)`, `sin(1/12 turn)`,
`sinPi(1/6)` and `sin(100/3 gon)` all come out exactly `0.5` in both
families. NaN and ±inf give NaN.

### Wrap

`wrap_f64(a, unit, out)`: `fmod` by the turn, then one ±turn correction, into
`[-T/2, T/2)`: `180° → -180°`, `-180°` stays, `-0` stays `-0`, NaN and ±inf
give NaN.

- **Degrees, turns, half turns, gon: exact**, bit for bit `x - k*T`. The
  vector path is `unit_rem!` with step `T` (the same macro sin/cos use with
  `T/4`): `n = rint(x/T)` (possibly one off), `n*T` exact (few significant
  bits, below the limit), `x - n*T` exact (both are multiples of
  `min(ulp(x), 1/4)` and the difference stays below the binade top of `x`),
  then one correction, exact by Sterbenz. Above the vector limit (2^52 for
  degrees/gon, 2^49 / 2^50 for turns / half turns) `exact_rem` takes `x mod T`
  with integers. Tested bit for bit against `fmod` (`%`) for 200 000 inputs
  per unit plus every boundary, in `f64` and `f32`.
- **Radians: one rounding.** 2π is not a double, so the result is `x` minus
  the nearest multiple of 2π, built from the sin/cos reduction
  (`x = nπ/2 + y`, then `kπ/2 + y` with `k = n mod 4` in `[-2, 1]` as a
  double-double, rounded once). Bound: `0.5 + 2^-20` ulp of the exact
  `x - 2πm`; measured: correctly rounded on 20 000 inputs checked with big
  integers (max 0.5 ulp). The result lies in `[-PI, PI]` as doubles
  (`PI < π`).

### Constants (`circle::consts::{f32, f64}`)

Names follow `core::f64::consts`; each `X` is the exact value rounded to
nearest, `X_LO` the rounded remainder (`X + X_LO` good to `2^-107.9` (f64) /
`2^-49.4` (f32) at worst). A test recomputes π with Machin's formula in big
integers and checks every one.

| Name | `f64` | `f64` `_LO` | `f32` | `f32` `_LO` |
|---|---|---|---|---|
| `PI` | `0x400921FB54442D18` | `0x3CA1A62633145C07` | `0x40490FDB` | `0xB3BBBD2E` |
| `TAU` | `0x401921FB54442D18` | `0x3CB1A62633145C07` | `0x40C90FDB` | `0xB43BBD2E` |
| `FRAC_PI_2` | `0x3FF921FB54442D18` | `0x3C91A62633145C07` | `0x3FC90FDB` | `0xB33BBD2E` |
| `FRAC_PI_3` | `0x3FF0C152382D7366` | `0xBC9EE6913347C2A6` | `0x3F860A92` | `0xB2FA5193` |
| `FRAC_PI_4` | `0x3FE921FB54442D18` | `0x3C81A62633145C07` | `0x3F490FDB` | `0xB2BBBD2E` |
| `FRAC_PI_6` | `0x3FE0C152382D7366` | `0xBC8EE6913347C2A6` | `0x3F060A92` | `0xB27A5193` |
| `FRAC_PI_8` | `0x3FD921FB54442D18` | `0x3C71A62633145C07` | `0x3EC90FDB` | `0xB23BBD2E` |
| `FRAC_1_PI` | `0x3FD45F306DC9C883` | `0xBC76B01EC5417056` | `0x3EA2F983` | `0x325C9C88` |
| `FRAC_2_PI` | `0x3FE45F306DC9C883` | `0xBC86B01EC5417056` | `0x3F22F983` | `0x32DC9C88` |
| `DEG_TO_RAD` | `0x3F91DF46A2529D39` | `0x3C15C1D8BECDD291` | `0x3C8EFA35` | `0x2F14A74E` |
| `RAD_TO_DEG` | `0x404CA5DC1A63C1F8` | `0xBCE1E7AB456405F9` | `0x42652EE1` | `0xB53387C1` |
| `TURN_TO_RAD` (= `TAU`) | | | | |
| `RAD_TO_TURN` | `0x3FC45F306DC9C883` | `0xBC66B01EC5417056` | `0x3E22F983` | `0x31DC9C88` |
| `HALF_TURN_TO_RAD` (= `PI`), `RAD_TO_HALF_TURN` (= `FRAC_1_PI`) | | | | |
| `GON_TO_RAD` | `0x3F9015BF9217271A` | `0xBC2C9BF81089C7A5` | `0x3C80ADFD` | `0xB05E8D8E` |
| `RAD_TO_GON` | `0x404FD4BBAB8B494C` | `0x3CD1199FD79380F2` | `0x427EA5DD` | `0x35B8B495` |
| `PIO2_HI`, `PIO2_LO` (fdlibm) | `0x3FF921FB54400000` | `0x3DD0B4611A626331` | | |
| `PIO2_SPLIT` | 4 parts, ≤ 32 bits each, sum within 7.4e-49 | | 4 parts, ≤ 12 bits, within 2.1e-21 | |
| `PIO2_SPLIT24` (`f64`, for `f32` arguments) | 3 parts ≤ 24 bits + 1, sum within 5.3e-40 | | | |

Computing a factor in the narrow type is not always the rounded value:
`180.0 / core::f32::consts::PI` is `0x42652EE0`, one ulp below `RAD_TO_DEG`.

`convert_f64` / `convert_f32` multiply by the unit ratio as a double-double
with an exact (Dekker) product: correctly rounded (≤ 0.5 ulp, ties only for
exact ratios) on every sampled input, all 20 unit pairs, both types.

## `calculus`

Calculus kernels on slices, SIMD-shaped only (no symbolic math, adaptive
quadrature, root finding or ODEs):

```
src/calculus.rs              module root, Summation, portable functions
src/calculus/polynomial.rs   coefficient derivative / antiderivative, scalar polynomial kernels
src/calculus/integrate.rs    16-lane sums, trapezoid, Simpson, cumulative trapezoid
src/calculus/slices.rs       slice loop and API generator shared by the SIMD modules
```

| Function | Where | |
|---|---|---|
| `poly_eval_f64/f32(c, x, out)`, `_fma` | `calculus`; `x86::reduce`, `aarch64::reduce`, `wasm::reduce`, `aarch32::calculus`, `powerpc::calculus` (+ `_with`) | `p(x[i])`, Horner, coefficients lowest degree first |
| `poly_eval_deriv_f64/f32(c, x, p, d)`, `_fma` | same | `p(x[i])` and `p'(x[i])` in one pass |
| `poly_derivative_f64/f32(c, out)` | `calculus` | `out[k] = (k+1) c[k+1]`, one rounding each |
| `poly_integral_f64/f32(c, constant, out)` | `calculus` | `out[k+1] = c[k] / (k+1)` (a division, one rounding; no reciprocal table) |
| `trapezoid_f64/f32(y, h, sum)`, `simpson_f64/f32(y, h, sum)` | same | integrals of samples |
| `cumulative_trapezoid_f64/f32(y, h, sum, out)` | same | running integral, `out[0] = 0` |

- **Polynomials** use `poly!`'s run-time forms `horner_dyn` / `horner_dyn_d`
  on the same bindings as the math kernels: unfused bit-identical everywhere,
  fused bit-identical everywhere (hardware or software `fma`). Error within
  `2n u Σ|c_k||x|^k` (measured at most 6.8 u·Σ unfused, 3.6 fused at degree
  ≤ 31). `f32` computes in `f32` lanes. The slice loop runs several
  independent vectors per step (12 for 128-bit vectors and scalar, 8 for
  256-bit, 4 for 512-bit), so Horner's latency no longer limits it. Coefficient differentiation and
  integration are plain loops: short arrays, nothing to win.
- **Summation order** is the same on every tier: 16 lanes, element `j` of each
  16-block in lane `j` (AVX-512: 2 vectors of `f64`; AVX: 4; SSE2/Neon: 8;
  scalar: 16 variables), lanes combined in a fixed tree, the tail added in
  order. So `trapezoid_*` and `simpson_*` are **bit-identical on every tier**,
  unlike `reduce_sum_f32`. `f32` samples are summed in `f64`.
- **`Summation::Compensated`** uses Knuth's two-sum in every lane (errors in
  a second set of lanes): about twice the working precision for a few more
  adds; plain is within `(n/16 + 16) u Σ|y|`.
- **Simpson** with an odd number of intervals (even sample count) uses
  Simpson's 3/8 rule on the last three intervals (still exact for cubics,
  fourth order); one interval is a trapezoid; fewer than two samples give 0.
- **Cumulative trapezoid** runs one fixed order on every tier
  (`cumulative_scan!`): increments `d[i] = (h/2)(y[i-1] + y[i])` in blocks of
  16; inside a block an inclusive prefix by the Hillis-Steele tree (for
  `s` = 1, 2, 4, 8: `v[j] += v[j-s]` for `j >= s`, all at once); then
  `out = carry + v[j]`, the carry being the block's last output; the last
  block zero-padded. Bit-identical on every tier, vectorized (lane shifts:
  `shufpd`, `vperm2f128`, `valignq`, `ext`, `i64x2.shuffle`). Error of
  `out[i]` at most `(i/16 + 5) u Σ_{k≤i}|d_k|` plain (the old sequential
  loop: `i u Σ|d|`); `Compensated` makes every addition a two-sum and
  carries the errors (within `2u |out[i]|` in the tests).
- **ARMv7 Neon and AltiVec** (`aarch32::calculus`, `powerpc::calculus`) run
  the `f32` polynomials in `f32x4`; their units flush subnormals, so a vector
  that meets a value below `f32::MIN_POSITIVE` (zero included) is redone in
  scalar and a subnormal coefficient makes the call scalar: the same bits as
  everywhere else. They have no `f64` vectors, so `f64` polynomials, the
  sums, the cumulative trapezoid and all of `circle` (which computes in
  `f64` lanes, `f32` included) stay scalar there. RISC-V and LoongArch run
  the portable path (`TODO(rvv)`, `TODO(lsx)` in their `poly.rs`).

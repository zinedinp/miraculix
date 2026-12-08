//! How wide the automatic dispatchers may go: [`VectorWidth`].
//!
//! On some CPUs 512-bit work lowers the core clock, and the lower clock
//! then also slows the scalar code around it for up to a millisecond after
//! the last 512-bit instruction. Short bursts of SIMD between ordinary
//! code (a game's frame) are the worst case there: the burst saves less
//! than the slower clock costs. [`VectorWidth::Auto`] keeps the automatic
//! dispatchers at 256 bit on exactly those CPUs:
//!
//! | CPU (`CPUID` family 6) | Model | 512-bit clock | `Auto` |
//! |---|---|---|---|
//! | Skylake-SP/X, Cascade Lake, Cooper Lake | `0x55` | own license level; up to ~900 MHz lower | 256 |
//! | Knights Landing / Mill (Xeon Phi) | `0x57`, `0x85` | ~200 MHz lower, but built for 512-bit work | 512 |
//! | Cannon Lake | `0x66` | not measured; a single mobile part | 512 |
//! | Ice Lake client / server, Tiger Lake, Rocket Lake | `0x7D`, `0x7E`, `0x6A`, `0x6C`, `0x8C`, `0x8D`, `0xA7` | heavy 512-bit at the old 256-bit level; ~100 MHz | 512 |
//! | Sapphire / Emerald / Granite Rapids and later | `0x8F`, `0xCF`, `0xAD`, … | no fixed 512-bit offset | 512 |
//! | AMD Zen 4, Zen 5 | – | no license levels; at most a gradual, power-bound drop | 512 |
//!
//! Where 512-bit registers are not allowed, AVX-512 instructions still run
//! at 256 bit: [`avx512_at_256`] says when, and the automatic dispatchers
//! then pick their AVX-512VL (`ymm`) paths, which keep the 256-bit clock
//! (the license level follows the register width, not the instruction set).
//!
//! Explicit choices are not touched: a token such as `Avx512f::detect()`,
//! the `_with(tier, ..)` forms and [`detect_features`](super::detect_features)
//! still see every feature. Only what picks a tier by itself reads
//! [`dispatch_features`].
//!
//! `no_std`: no environment variable is read here. An application that
//! wants one (`MYAPP_SIMD=256`) maps it to [`set_vector_width`] at start.

use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::FeatureSet;
use crate::level_cache::CachedU8;

/// The widest vectors the automatic dispatchers pick (see the
/// [module docs](self) for which CPUs `Auto` keeps at 256 bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum VectorWidth {
    /// 512 bit, except on CPUs whose clock drops for it.
    #[default]
    Auto,
    /// No 512-bit (`zmm`) registers. AVX-512 instructions still run at
    /// 256 bit where the CPU has AVX-512VL (see [`avx512_at_256`]); the top
    /// automatic tier is then `reduce`'s AVX-512VL-at-256-bit tier, else
    /// AVX2 + FMA.
    Max256,
    /// 512 bit wherever AVX-512 is there, whatever it does to the clock.
    Max512,
}

impl VectorWidth {
    const fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Max256 => 1,
            Self::Max512 => 2,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Max256,
            2 => Self::Max512,
            _ => Self::Auto,
        }
    }
}

static WIDTH: AtomicU8 = AtomicU8::new(VectorWidth::Auto.to_u8());
/// Whether this CPU is one `Auto` keeps at 256 bit: 1 yes, 0 no.
static DOWNCLOCKS: CachedU8 = CachedU8::new();

/// Sets the widest vectors the automatic dispatchers pick from now on, for
/// the whole process. Takes effect at their next call; any thread, any time.
pub fn set_vector_width(width: VectorWidth) {
    WIDTH.store(width.to_u8(), Relaxed);
}

/// The width last set with [`set_vector_width`] ([`VectorWidth::Auto`]
/// before any).
pub fn vector_width() -> VectorWidth {
    VectorWidth::from_u8(WIDTH.load(Relaxed))
}

/// Whether the automatic dispatchers pick 512-bit code now: the CPU has
/// AVX-512 and [`vector_width`] allows it here.
pub fn allows_512() -> bool {
    allows_512_for(vector_width(), super::detect_features(), downclocks_here)
}

/// The features the automatic dispatchers choose from:
/// [`detect_features`](super::detect_features) without the 512-bit ones
/// (every `Avx512*` and `Avx10`) when [`allows_512`] says no. For a caller's
/// own dispatch that should follow the same rule.
pub fn dispatch_features() -> FeatureSet {
    let f = super::detect_features();
    if allows_512_for(vector_width(), f, downclocks_here) {
        f
    } else {
        f.without_512()
    }
}

/// The AVX-512-at-256-bit permission: `Some` with the full
/// [`detect_features`](super::detect_features) set (every AVX-512 extension
/// it has) when [`allows_512`] says no but the CPU has AVX-512F and
/// AVX-512VL, so the AVX-512 instructions may run on `ymm` registers
/// (their VL forms, masks in `k` registers) without the 512-bit clock.
/// `None` where 512 bit is allowed (the dispatchers take the `zmm` paths
/// then) or the CPU has no AVX-512VL.
///
/// [`VectorWidth::Max256`] gives `Some` on every AVX-512VL CPU; `Auto`
/// on the CPUs it keeps at 256 bit. Only VL (128/256-bit) forms may be
/// used with this set; [`dispatch_features`] stays the set without any
/// AVX-512, for code that does not tell the widths apart.
///
/// The extensions miraculix's own `ymm` paths use: F + VL always, DQ
/// (`vreducepd`, 64-bit integer converts and multiplies), BW (byte and
/// word ops), VPOPCNTDQ (popcount).
pub fn avx512_at_256() -> Option<FeatureSet> {
    let f = super::detect_features();
    avx512_at_256_for(vector_width(), f, downclocks_here).then_some(f)
}

/// [`avx512_at_256`] for a given width and feature set.
fn avx512_at_256_for(width: VectorWidth, f: FeatureSet, downclocks: impl FnOnce() -> bool) -> bool {
    f.contains(super::Feature::Avx512f)
        && f.contains(super::Feature::Avx512vl)
        && !allows_512_for(width, f, downclocks)
}

/// [`allows_512`] for a given width and feature set; `downclocks` is only
/// asked under `Auto` on a CPU with AVX-512.
fn allows_512_for(width: VectorWidth, f: FeatureSet, downclocks: impl FnOnce() -> bool) -> bool {
    f.contains(super::Feature::Avx512f)
        && match width {
            VectorWidth::Max256 => false,
            VectorWidth::Max512 => true,
            VectorWidth::Auto => !downclocks(),
        }
}

/// Whether this CPU is one of the table's 256-bit rows, read once. Only
/// called on a CPU with AVX-512, which has `CPUID`.
fn downclocks_here() -> bool {
    DOWNCLOCKS.get_or_init(|| {
        let (intel, family, model) = identify();
        u8::from(downclocks_at_512(intel, family, model))
    }) == 1
}

/// `(GenuineIntel, display family, display model)` from leaves 0 and 1.
fn identify() -> (bool, u32, u32) {
    use super::arch::__cpuid;

    let id = __cpuid(0);
    // "Genu" "ineI" "ntel" in EBX, EDX, ECX.
    let intel = (id.ebx, id.edx, id.ecx) == (0x756E_6547, 0x4965_6E69, 0x6C65_746E);
    let eax = __cpuid(1).eax;
    let base_family = (eax >> 8) & 0xF;
    let base_model = (eax >> 4) & 0xF;
    let family = if base_family == 0xF {
        base_family + ((eax >> 20) & 0xFF)
    } else {
        base_family
    };
    let model = if base_family == 0x6 || base_family == 0xF {
        (((eax >> 16) & 0xF) << 4) | base_model
    } else {
        base_model
    };
    (intel, family, model)
}

/// The table's 256-bit rows: Intel family 6 model `0x55` (Skylake-SP/X,
/// Cascade Lake and Cooper Lake share it, told apart only by stepping).
const fn downclocks_at_512(intel: bool, family: u32, model: u32) -> bool {
    intel && family == 6 && model == 0x55
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::Feature;

    #[test]
    fn only_skylake_server_cores_downclock() {
        assert!(
            downclocks_at_512(true, 6, 0x55),
            "Skylake-SP / Cascade Lake"
        );
        for model in [
            0x57, 0x85, 0x66, 0x7D, 0x7E, 0x6A, 0x6C, 0x8C, 0x8D, 0xA7, 0x8F, 0xCF, 0xAD,
        ] {
            assert!(!downclocks_at_512(true, 6, model), "model {model:#x}");
        }
        assert!(
            !downclocks_at_512(false, 6, 0x55),
            "another vendor's model number"
        );
        assert!(!downclocks_at_512(false, 0x1A, 0x44), "Zen 5");
    }

    #[test]
    fn width_decides_only_where_avx512_is() {
        let none = FeatureSet::default();
        let wide = none.with(Feature::Avx2).with(Feature::Avx512f);
        let yes = || true;
        let no = || false;
        assert!(!allows_512_for(VectorWidth::Max512, none, no), "no AVX-512");
        assert!(allows_512_for(VectorWidth::Max512, wide, yes));
        assert!(!allows_512_for(VectorWidth::Max256, wide, no));
        assert!(allows_512_for(VectorWidth::Auto, wide, no));
        assert!(!allows_512_for(VectorWidth::Auto, wide, yes));
        assert!(
            !allows_512_for(VectorWidth::Auto, none, || panic!("asked without AVX-512")),
            "CPUID is only read on a CPU with AVX-512"
        );
    }

    #[test]
    fn avx512_at_256_exactly_where_512_is_capped() {
        let avx2 = FeatureSet::default().with(Feature::Avx2).with(Feature::Fma);
        let f_only = avx2.with(Feature::Avx512f);
        let vl = f_only.with(Feature::Avx512vl).with(Feature::Avx512dq);
        let yes = || true;
        let no = || false;
        // Capped: Max256 anywhere, Auto on the downclocking CPUs.
        assert!(avx512_at_256_for(VectorWidth::Max256, vl, no));
        assert!(avx512_at_256_for(VectorWidth::Auto, vl, yes));
        // 512 bit allowed: the zmm paths run instead.
        assert!(!avx512_at_256_for(VectorWidth::Auto, vl, no));
        assert!(!avx512_at_256_for(VectorWidth::Max512, vl, yes));
        // Without VL there are no 256-bit forms (Xeon Phi), nor without AVX-512.
        assert!(!avx512_at_256_for(VectorWidth::Max256, f_only, no));
        assert!(!avx512_at_256_for(VectorWidth::Auto, f_only, yes));
        assert!(!avx512_at_256_for(VectorWidth::Max256, avx2, no));
        assert!(
            !avx512_at_256_for(VectorWidth::Auto, avx2, || panic!("asked without AVX-512")),
            "CPUID is only read on a CPU with AVX-512"
        );
        // Never together with the 512-bit permission.
        for w in [VectorWidth::Auto, VectorWidth::Max256, VectorWidth::Max512] {
            for d in [true, false] {
                assert!(!(avx512_at_256_for(w, vl, || d) && allows_512_for(w, vl, || d)));
            }
        }
    }

    #[test]
    fn without_512_keeps_the_rest() {
        let f = FeatureSet::default()
            .with(Feature::Avx2)
            .with(Feature::Fma)
            .with(Feature::AvxVnni)
            .with(Feature::Avx512f)
            .with(Feature::Avx512vl)
            .with(Feature::Avx512bw)
            .with(Feature::Avx10);
        let n = f.without_512();
        assert!(n.contains_all(&[Feature::Avx2, Feature::Fma, Feature::AvxVnni]));
        for gone in [
            Feature::Avx512f,
            Feature::Avx512vl,
            Feature::Avx512bw,
            Feature::Avx10,
        ] {
            assert!(!n.contains(gone), "{gone:?}");
        }
    }

    #[test]
    fn widths_round_trip() {
        for w in [VectorWidth::Auto, VectorWidth::Max256, VectorWidth::Max512] {
            assert_eq!(VectorWidth::from_u8(w.to_u8()), w);
        }
    }

    /// Under an emulator that sets the CPU model, e.g.
    /// `MIRACULIX_EXPECT_CPU=intel,6,0x55` with the runner
    /// `qemu-x86_64-static -cpu Cascadelake-Server`: the identification
    /// `Auto` keys on.
    #[test]
    #[ignore = "needs MIRACULIX_EXPECT_CPU and a matching CPU or emulator"]
    fn identify_matches_the_expected_cpu() {
        let want = std::env::var("MIRACULIX_EXPECT_CPU").expect("MIRACULIX_EXPECT_CPU");
        let mut parts = want.split(',');
        let intel = parts.next() == Some("intel");
        let num = |s: Option<&str>| {
            let s = s.expect("vendor,family,model").trim();
            s.strip_prefix("0x")
                .map_or_else(|| s.parse(), |h| u32::from_str_radix(h, 16))
                .expect("a number")
        };
        let (family, model) = (num(parts.next()), num(parts.next()));
        assert_eq!(identify(), (intel, family, model));
        eprintln!(
            "{want}: downclocks at 512 bit: {}",
            downclocks_at_512(intel, family, model)
        );
    }

    #[test]
    fn identify_reads_this_cpu() {
        // Whatever it is, the fields come out in range.
        let (_, family, model) = identify();
        assert!(family >= 4 && model <= 0xFF);
    }
}

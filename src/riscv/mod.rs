//! RISC-V RV32/RV64: [`features`] (M/A/F/D/C/V), [`tiers`] [`RiscvLevel`],
//! [`shortpath`]. Auxv on Linux/Android/FreeBSD; compile-time elsewhere. One
//! module both widths. `riscv_hwprobe(2)` (Linux, Android) adds the `Zv*` bits.

use crate::level_cache::CachedU8;

pub mod auto;
pub mod class;
pub mod features;
pub mod ops;
/// Bindings of the crate-internal polynomial macro (`crate::poly`).
pub(crate) mod poly;
pub mod shortpath;
pub mod tiers;

pub use features::{Feature, FeatureSet};
pub use tiers::RiscvLevel;

static CACHED_LEVEL: CachedU8 = CachedU8::new();

static CACHED_FEATURES: features::CachedFeatureSet = features::CachedFeatureSet::new();

/// Every detected feature bit for this process, cached after the first call.
///
/// The runtime probe is unioned with the compile-time features, so anything
/// the binary was built to assume counts even where the OS probe cannot see
/// it. Prefer this over [`FeatureSet::detect`], which probes every time.
#[inline]
pub fn detect_features() -> FeatureSet {
    FeatureSet::compile_time().union(CACHED_FEATURES.get_or_init(FeatureSet::detect))
}

/// Same answer as [`detect_features`], but always probes again (no cache).
/// Tests and diagnostics only.
pub fn detect_features_fresh() -> FeatureSet {
    FeatureSet::compile_time().union(FeatureSet::detect())
}

fn level_from_u8(v: u8) -> Option<RiscvLevel> {
    match v {
        1 => Some(RiscvLevel::Gc),
        2 => Some(RiscvLevel::Vector),
        _ => None,
    }
}

/// Best capability tier for this process (cached after first call).
///
/// No app `init` required. Prefer over [`detect_level_fresh`] in normal code.
#[inline]
pub fn detect_level() -> RiscvLevel {
    let v = CACHED_LEVEL.get_or_init(|| detect_level_fresh() as u8);
    level_from_u8(v).expect("cached RiscvLevel discriminant")
}

/// Same as [`detect_level`] but always re-probes (no cache). Tests / re-audit only.
pub fn detect_level_fresh() -> RiscvLevel {
    match shortpath::resolve() {
        shortpath::ResolvedPath::Assumed(level) => {
            // Compile flags are a floor, not a ceiling: the host may run higher.
            let host = RiscvLevel::detect(FeatureSet::detect());
            if host > level { host } else { level }
        }
        shortpath::ResolvedPath::Baseline => RiscvLevel::detect(FeatureSet::detect()),
    }
}

/// Optional: fill the detect cache at startup. Not required.
pub fn warm_up() {
    let _ = detect_level();
    let _ = detect_features();
}

#[cfg(test)]
#[path = "test/rvv.rs"]
mod rvv_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Gc floor: M/A/F/D/C on `riscv{32,64}gc-*-linux-*`.
    #[test]
    fn gc_is_always_available() {
        assert!(FeatureSet::detect().contains_all(RiscvLevel::Gc.required_features()));
    }

    /// Distinct bit indices for the Feature bitset.
    #[test]
    fn every_feature_has_a_unique_bit() {
        let mut seen = std::collections::HashSet::new();
        for &feature in Feature::ALL {
            assert!(seen.insert(feature.bit()), "duplicate bit for {feature:?}");
        }
    }

    /// `detect` matches manual required-features on the same set.
    #[test]
    fn riscv_level_matches_manual_check() {
        let set = FeatureSet::detect();
        let detected = RiscvLevel::detect(set);

        for &level in RiscvLevel::ALL {
            let should_hold = set.contains_all(level.required_features());
            assert_eq!(
                level <= detected,
                should_hold || level == RiscvLevel::Gc,
                "level {level:?} required-features check disagrees with detect() result"
            );
        }
    }

    /// Discriminant 0 stays free for a level below Gc; the cache knows every level.
    #[test]
    fn level_discriminants_keep_zero_free_and_round_trip() {
        for &level in RiscvLevel::ALL {
            assert_ne!(level as u8, 0, "{level:?} uses the reserved discriminant");
            assert_eq!(level_from_u8(level as u8), Some(level));
        }
    }

    /// Higher tiers supersets of lower (copy-paste guard).
    #[test]
    fn riscv_levels_are_cumulative() {
        for pair in RiscvLevel::ALL.windows(2) {
            let (lower, higher) = (pair[0].required_features(), pair[1].required_features());
            assert!(
                lower.iter().all(|f| higher.contains(f)),
                "{:?} must be a superset of {:?}",
                pair[1],
                pair[0]
            );
        }
    }

    /// No `+v` in plain `cargo test`: shortpath baseline, verify no-op.
    #[test]
    fn verify_or_panic_is_a_no_op_without_a_compile_time_riscv_level() {
        shortpath::verify_or_panic();
    }

    #[test]
    fn detect_level_matches_fresh() {
        assert_eq!(detect_level(), detect_level_fresh());
    }

    #[test]
    fn detect_level_is_stable_across_calls() {
        let a = detect_level();
        let b = detect_level();
        let c = detect_level();
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn warm_up_then_detect_agrees_with_fresh() {
        warm_up();
        assert_eq!(detect_level(), detect_level_fresh());
    }
}

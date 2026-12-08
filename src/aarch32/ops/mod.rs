//! # Token-gated SIMD ops (AArch32)
//!
//! Same shape as `crate::x86::ops`: each extension is a zero-sized
//! **token** (e.g. `Dsp`, `Neon`). You only get one after a real capability
//! check. Call methods on the token; they are safe because the token proves
//! the feature is live.
//!
//! ```
//! # #[cfg(all(target_arch = "arm", feature = "nightly-arm-neon"))] {
//! use miraculix::aarch32::ops::dsp::Dsp;
//! if let Some(t) = Dsp::detect() {
//!     let _ = t.qadd(i32::MAX, 1);
//! }
//! # }
//! ```
//!
//! ## How to get a token
//!
//! | Call | When |
//! |---|---|
//! | `Token::detect()` | One-off probe |
//! | `Token::from_features(set)` | You already have [`super::FeatureSet::detect`] |
//!
//! Detect on demand, not cached, not auto-dispatched (same policy as
//! `crate::x86::ops`). Two distinct base ISAs: [`dsp`] (ARMv6 DSP/SIMD32
//! in a plain GPR, [`super::Feature::Edsp`]) and [`neon`] (ARMv7-A vector
//! regs, [`super::Feature::Neon`]). Further modules add optional layers on
//! Neon (`vfpv4neon`, `crc32`, `crypto`, `fp16`, `dotprod`, `i8mm`) or
//! baseline ARMv6 free functions ([`sat`]).

#[cfg(any(target_feature = "v7", doc))]
pub mod crc32;
#[cfg(any(target_feature = "v7", doc))]
pub mod crypto;
#[cfg(any(target_feature = "v7", doc))]
pub mod dotprod;
pub mod dsp;
#[cfg(any(target_feature = "v7", doc))]
pub mod fp16;
#[cfg(any(target_feature = "v7", doc))]
pub mod i8mm;
mod macros;
#[cfg(any(target_feature = "v7", doc))]
pub mod neon;
#[cfg(any(target_feature = "v6", doc))]
pub mod sat;
#[cfg(any(target_feature = "v7", doc))]
pub mod vfpv4neon;

// Not wrapped (stdarch / HWCAP gaps; see notes/miraculix/TODO.md B4):
// - RDM (Armv8.1): no arm stdarch path, no 32-bit Linux HWCAP bit.
// - Complex (Armv8.3 VCMLA/VCADD): no stdarch on any arch.
// - Feature::Fhm (vfmlal/vfmlsl): aarch64-only stdarch; detect-only like Pmull.
// - Feature::AsimdBf16: no stdarch on any arch; detect-only.
// - Feature::Pmull: no arm `vmull_p64` in stdarch; detect-only.

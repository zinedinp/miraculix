//! # CPU features you can query
//!
//! [`Feature`] is one ISA flag (e.g. AVX2). [`FeatureSet`] is the bitset of
//! everything this host (or probe) has.
//!
//! End users normally call [`crate::x86::detect_features`] (cached) rather
//! than [`FeatureSet::detect`] directly. Use the set to gate tokens:
//! `Avx2::from_features(set)`.

use raw_cpuid::{CpuId, ExtendedFeatures, ExtendedProcessorFeatureIdentifiers, FeatureInfo};

/// One x86 / x86_64 ISA extension flag.
///
/// Use with [`FeatureSet::contains`]. Dates in variant docs are history only;
/// detection always reads `CPUID` (or compile-time shortpath bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[rustfmt::skip]
pub enum Feature {
	/// Pentium MMX, 1997.
	Mmx,
	/// AMD K6-2, 1998. AMD-only; hardware support dropped since Bulldozer (2011).
	ThreeDNow,
	/// Pentium III, 1999.
	Sse,
	/// Pentium 4, 2001.
	Sse2,
	/// Prescott, 2004.
	Sse3,
	/// AMD K8 rev E ("Venice"), 2005. AMD-only.
	Sse4a,
	/// Core 2 ("Merom"), 2006.
	Ssse3,
	/// Penryn, 2007.
	Sse41,
	/// Nehalem, 2008.
	Sse42,
	/// Nehalem, 2008.
	Popcnt,
	/// Westmere, 2010.
	Aes,
	/// Westmere, 2010.
	Pclmulqdq,
	/// Sandy Bridge, 2011.
	Avx,
	/// Sandy Bridge, 2011.
	Xsave,
	/// AMD Bulldozer, 2011. AMD-only; dropped after Excavator (~2015, pre-Zen).
	Fma4,
	/// AMD Bulldozer, 2011. AMD-only; dropped after Excavator (~2015, pre-Zen).
	Xop,
	/// Ivy Bridge, 2012.
	Rdrand,
	/// Ivy Bridge, 2012.
	F16c,
	/// Ivy Bridge, 2012.
	Fsgsbase,
	/// Haswell, 2013.
	Bmi1,
	/// Haswell, 2013.
	Bmi2,
	/// Haswell, 2013 (also AMD Piledriver "ABM", 2012).
	Lzcnt,
	/// Haswell, 2013.
	Fma,
	/// Haswell, 2013.
	Movbe,
	/// Haswell, 2013. TSX; mostly fused-off since 2021 erratum.
	Hle,
	/// Haswell, 2013. TSX; same as [`Feature::Hle`].
	Rtm,
	/// Haswell, 2013.
	Avx2,
	/// Broadwell, 2014.
	Adx,
	/// Broadwell, 2014.
	Rdseed,
	/// Goldmont, 2016 (big-core: Ice Lake, 2019).
	Sha,
	/// Knights Landing, 2016 (mainstream: Skylake-X, 2017).
	Avx512f,
	/// Knights Landing, 2016 (mainstream: Skylake-X, 2017).
	Avx512cd,
	/// Skylake-X, 2017.
	Avx512dq,
	/// Skylake-X, 2017.
	Avx512bw,
	/// Skylake-X, 2017.
	Avx512vl,
	/// Knights Landing, 2016. Xeon Phi only.
	Avx512er,
	/// Knights Landing, 2016. Xeon Phi only.
	Avx512pf,
	/// Cannon Lake, 2018.
	Avx512ifma,
	/// Cannon Lake, 2018 (wide: Ice Lake, 2019).
	Avx512vbmi,
	/// Knights Mill, 2018. Xeon Phi only.
	Avx5124vnniw,
	/// Knights Mill, 2018. Xeon Phi only.
	Avx5124fmaps,
	/// Ice Lake, 2019.
	Avx512vbmi2,
	/// Ice Lake, 2019.
	Gfni,
	/// Ice Lake, 2019.
	Vaes,
	/// Ice Lake, 2019.
	Vpclmulqdq,
	/// Ice Lake / Cascade Lake, 2019.
	Avx512vnni,
	/// Ice Lake, 2019.
	Avx512bitalg,
	/// Ice Lake, 2019.
	Avx512vpopcntdq,
	/// Cooper Lake, 2020.
	Avx512bf16,
	/// Tiger Lake, 2021.
	Avx512vp2intersect,
	/// Alder Lake, 2021. AVX2-width VNNI (no AVX-512 needed).
	AvxVnni,
	/// Sapphire Rapids, 2023.
	Avx512fp16,
	/// Sapphire Rapids, 2023.
	AmxTile,
	/// Sapphire Rapids, 2023.
	AmxInt8,
	/// Sapphire Rapids, 2023.
	AmxBf16,
	/// Sierra Forest, 2024.
	AvxIfma,
	/// Sierra Forest, 2024.
	AvxNeConvert,
	/// Sierra Forest, 2024.
	AvxVnniInt8,
	/// Granite Rapids / Arrow Lake, 2024.
	AvxVnniInt16,
	/// Spec 2023; silicon (Diamond Rapids) 2025+. Presence only; version/width
	/// via [`crate::x86::tiers::Avx10`] (leaf `0x24`; `raw-cpuid` doesn't parse yet).
	Avx10,
	/// ~2024, Sierra Forest/Granite Rapids era. Leaf `7` subleaf `1` `EAX`
	/// bit 0; `raw-cpuid` doesn't parse it, read directly (see `supports`).
	Sha512,
	/// ~2024, Sierra Forest/Granite Rapids era. Leaf `7` subleaf `1` `EAX`
	/// bit 1; `raw-cpuid` doesn't parse it, read directly (see `supports`).
	Sm3,
	/// ~2024, Sierra Forest/Granite Rapids era. Leaf `7` subleaf `1` `EAX`
	/// bit 2; `raw-cpuid` doesn't parse it, read directly (see `supports`).
	Sm4,
	/// `prefetchw`: AMD K6-2 (3DNow!), 1998; Intel Broadwell, 2014. Leaf
	/// `0x80000001` `ECX` bit 8. Last in [`Feature::ALL`], so older bits keep their place.
	Prfchw,
}

impl Feature {
    /// All features, oldest-first. Index = bit in [`super::FeatureSet`].
	#[rustfmt::skip]
    pub const ALL: &'static [Feature] = &[
		Feature::Mmx, Feature::ThreeDNow, Feature::Sse, Feature::Sse2, Feature::Sse3, Feature::Sse4a,
		Feature::Ssse3, Feature::Sse41, Feature::Sse42, Feature::Popcnt,
		Feature::Aes, Feature::Pclmulqdq, Feature::Avx, Feature::Xsave,
		Feature::Fma4, Feature::Xop,
		Feature::Rdrand, Feature::F16c, Feature::Fsgsbase, Feature::Bmi1,
		Feature::Bmi2, Feature::Lzcnt, Feature::Fma, Feature::Movbe,
		Feature::Hle, Feature::Rtm, Feature::Avx2, Feature::Adx, Feature::Rdseed,
		Feature::Sha, Feature::Avx512f, Feature::Avx512cd, Feature::Avx512dq,
		Feature::Avx512bw, Feature::Avx512vl, Feature::Avx512er, Feature::Avx512pf,
		Feature::Avx512ifma, Feature::Avx512vbmi, Feature::Avx5124vnniw,
		Feature::Avx5124fmaps, Feature::Avx512vbmi2, Feature::Gfni, Feature::Vaes,
		Feature::Vpclmulqdq, Feature::Avx512vnni, Feature::Avx512bitalg,
		Feature::Avx512vpopcntdq, Feature::Avx512bf16, Feature::Avx512vp2intersect,
		Feature::AvxVnni, Feature::Avx512fp16, Feature::AmxTile, Feature::AmxInt8,
		Feature::AmxBf16, Feature::AvxIfma, Feature::AvxNeConvert,
		Feature::AvxVnniInt8, Feature::AvxVnniInt16, Feature::Avx10,
		Feature::Sha512, Feature::Sm3, Feature::Sm4, Feature::Prfchw,
	];

    /// Bit index inside a [`super::FeatureSet`].
    pub const fn bit(self) -> u32 {
        // The enum has no explicit discriminants and `ALL` lists the
        // variants in declaration order, so the discriminant *is* the index
        // in `ALL` (checked by `bit_is_the_index_in_all`). O(1), no search.
        self as u32
    }
}

/// Cached CPUID leaves this crate reads.
struct CpuidLeaves {
    feature_info: Option<FeatureInfo>,
    extended_features: Option<ExtendedFeatures>,
    extended_processor: Option<ExtendedProcessorFeatureIdentifiers>,
    /// Leaf 7 subleaf 1 EAX: SHA512/SM3/SM4 bits. `raw-cpuid` does not fold
    /// these into `ExtendedFeatures`, so we read this subleaf directly (see
    /// `super::tiers::Avx10::version` for precedent). `0` unless leaf 7 and
    /// its subleaf 1 both exist (see [`Self::read_leaf7_sub1`]).
    sha_sm_leaf_eax: u32,
    /// `true` if leaf 7 reports at least one extra subleaf (leaf 7.0 `EAX >= 1`).
    /// Gates every bit `raw-cpuid` reads from leaf 7.1 (AVX-VNNI, AVX512-BF16,
    /// AVX-IFMA, AVX-NE-CONVERT, AVX-VNNI-INT8/16, AVX10).
    leaf7_sub1: bool,
    /// Register state the **OS** saves and restores (`XCR0`), read with
    /// `XGETBV`; `0` when `CPUID.1:ECX.OSXSAVE` is clear. A CPUID bit only
    /// says the silicon has an instruction; without the matching XCR0 bits
    /// the OS has not enabled that state and the instruction raises `#UD`.
    xcr0: u64,
    /// The OS saves and restores AVX-512 state (opmask, ZMM). From `XCR0`
    /// everywhere except Apple, see [`os_avx512`].
    os_avx512: bool,
}

/// `XCR0` bits 1 (SSE/XMM) and 2 (AVX/YMM upper halves).
const XCR0_AVX: u64 = 0b110;
/// `XCR0` bits 5 (opmask `k0..k7`), 6 (ZMM0-15 upper halves), 7 (ZMM16-31),
/// on top of [`XCR0_AVX`].
// Apple asks the kernel instead (see `os_avx512`), so only tests use it there.
#[cfg_attr(all(target_vendor = "apple", not(test)), allow(dead_code))]
const XCR0_AVX512: u64 = XCR0_AVX | 0b1110_0000;
/// `XCR0` bits 17 (`XTILECFG`) and 18 (`XTILEDATA`).
const XCR0_AMX: u64 = (1 << 17) | (1 << 18);

/// `XGETBV` with `ECX = 0`: the whole of `XCR0`.
///
/// # Safety
/// `CPUID.1:ECX.OSXSAVE` is set (otherwise `XGETBV` raises `#UD`).
unsafe fn xgetbv0() -> u64 {
    let (lo, hi): (u32, u32);
    // SAFETY: the caller's contract. Reads a control register, no memory.
    unsafe {
        core::arch::asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    (u64::from(hi) << 32) | u64::from(lo)
}

/// Does the OS save and restore AVX-512 state?
///
/// Everywhere but Apple: `XCR0` bits 5-7 (opmask, ZMM0-15 upper, ZMM16-31),
/// on top of AVX state. Same rule as `std::is_x86_feature_detected!`.
#[cfg(not(target_vendor = "apple"))]
fn os_avx512(xcr0: u64) -> bool {
    xcr0 & XCR0_AVX512 == XCR0_AVX512
}

/// Apple (Intel Macs): the kernel enables AVX-512 state **lazily**, so
/// `XCR0` lacks bits 5-7 until a thread's first AVX-512 instruction traps
/// and the kernel promotes it. `XCR0` would say "no" on every AVX-512 Mac.
/// Instead, ask the kernels:
///
/// - AVX state must be on (`XCR0` bits 1-2),
/// - `hw.optional.avx512f` = 1 (the kernel supports AVX-512 for user code;
///   macOS before 10.13 does not, and Rosetta 2 reports 0), and
/// - kernel >= 21.3.0 (macOS 12.2): Darwin 19.6.0 to 21.2.0 can corrupt the
///   opmask registers `k0..k7` on signal return.
#[cfg(target_vendor = "apple")]
fn os_avx512(xcr0: u64) -> bool {
    xcr0 & XCR0_AVX == XCR0_AVX
        && darwin::sysctl_bool(c"hw.optional.avx512f")
        && darwin::kernel_at_least(21, 3, 0)
}

#[cfg(target_vendor = "apple")]
mod darwin {
    use core::ffi::{CStr, c_char, c_int, c_void};

    // libSystem is linked into every Apple binary.
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    /// Integer sysctl; a missing name or 0 reads as `false` (fail closed).
    pub(super) fn sysctl_bool(name: &CStr) -> bool {
        let mut value: c_int = 0;
        let mut len = core::mem::size_of::<c_int>();
        // SAFETY: NUL-terminated name; `value`/`len` describe a `c_int` buffer.
        let ret = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        ret == 0 && value != 0
    }

    /// `kern.osrelease` ("21.3.0") is at least `major.minor.patch`. Any
    /// error or unexpected format reads as `false` (fail closed).
    pub(super) fn kernel_at_least(major: u32, minor: u32, patch: u32) -> bool {
        let mut buf = [0u8; 64];
        let mut len = buf.len();
        // SAFETY: NUL-terminated name; `buf`/`len` describe a writable buffer.
        let ret = unsafe {
            sysctlbyname(
                c"kern.osrelease".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        if ret != 0 {
            return false;
        }
        parse_release(&buf[..len.min(buf.len())]).is_some_and(|v| v >= (major, minor, patch))
    }

    /// `"21.3.0\0"` -> `(21, 3, 0)`. Exactly three numeric parts.
    pub(super) fn parse_release(bytes: &[u8]) -> Option<(u32, u32, u32)> {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        let s = core::str::from_utf8(&bytes[..end]).ok()?;
        let mut parts = s.split('.').map(|p| p.parse::<u32>().ok());
        let v = (parts.next()??, parts.next()??, parts.next()??);
        parts.next().is_none().then_some(v)
    }
}

impl CpuidLeaves {
    fn read() -> Self {
        // Our own reader instead of `CpuId::new()`: raw-cpuid only provides
        // `new()` on 32-bit x86 when SSE is enabled, which left i586 builds
        // without a probe. The caller checked that `CPUID` exists.
        fn reader(leaf: u32, sub: u32) -> raw_cpuid::CpuIdResult {
            let r = crate::x86::arch::__cpuid_count(leaf, sub);
            raw_cpuid::CpuIdResult {
                eax: r.eax,
                ebx: r.ebx,
                ecx: r.ecx,
                edx: r.edx,
            }
        }
        let cpuid = CpuId::with_cpuid_reader(reader as fn(u32, u32) -> raw_cpuid::CpuIdResult);
        let feature_info = cpuid.get_feature_info();
        let (leaf7_sub1, sha_sm_leaf_eax) = Self::read_leaf7_sub1();
        let os_xsave = feature_info.as_ref().is_some_and(FeatureInfo::has_oxsave);
        // SAFETY: OSXSAVE set means the OS enabled XGETBV (CR4.OSXSAVE).
        let xcr0 = if os_xsave { unsafe { xgetbv0() } } else { 0 };
        Self {
            feature_info,
            extended_features: cpuid.get_extended_feature_info(),
            extended_processor: cpuid.get_extended_processor_and_feature_identifiers(),
            sha_sm_leaf_eax,
            leaf7_sub1,
            xcr0,
            os_avx512: os_avx512(xcr0),
        }
    }

    /// `(subleaf 1 exists, leaf 7.1 EAX)`. Intel answers a leaf above the
    /// maximum with the **highest basic leaf's** data, so on a CPU without
    /// leaf 7 a blind `cpuid(7, 1)` returns unrelated bits (on a Core 2,
    /// leaf 0xA's perfmon version, which would read as SM3).
    fn read_leaf7_sub1() -> (bool, u32) {
        use crate::x86::arch::{__cpuid, __cpuid_count};

        if __cpuid(0).eax < 7 || __cpuid_count(7, 0).eax < 1 {
            return (false, 0);
        }
        (true, __cpuid_count(7, 1).eax)
    }

    /// The silicon has `feature` **and** the OS has enabled the register
    /// state it needs (same rule as `std::is_x86_feature_detected!`).
    fn supports(&self, feature: Feature) -> bool {
        self.cpu_has(feature) && self.os_enables(feature)
    }

    /// XCR0 gate per feature. VEX-encoded (YMM) extensions need AVX state,
    /// EVEX ones need AVX-512 state, AMX needs tile state. Legacy-SSE-encoded
    /// extensions (SSE*, AES, PCLMULQDQ, SHA, GFNI's 128-bit forms) need none.
    fn os_enables(&self, feature: Feature) -> bool {
        let need = match feature {
            Feature::Avx
            | Feature::Avx2
            | Feature::Fma
            | Feature::F16c
            | Feature::Fma4
            | Feature::Xop
            | Feature::Vaes
            | Feature::Vpclmulqdq
            | Feature::AvxVnni
            | Feature::AvxIfma
            | Feature::AvxNeConvert
            | Feature::AvxVnniInt8
            | Feature::AvxVnniInt16
            | Feature::Sha512
            | Feature::Sm3
            | Feature::Sm4 => XCR0_AVX,
            Feature::Avx512f
            | Feature::Avx512cd
            | Feature::Avx512dq
            | Feature::Avx512bw
            | Feature::Avx512vl
            | Feature::Avx512er
            | Feature::Avx512pf
            | Feature::Avx512ifma
            | Feature::Avx512vbmi
            | Feature::Avx5124vnniw
            | Feature::Avx5124fmaps
            | Feature::Avx512vbmi2
            | Feature::Avx512vnni
            | Feature::Avx512bitalg
            | Feature::Avx512vpopcntdq
            | Feature::Avx512bf16
            | Feature::Avx512vp2intersect
            | Feature::Avx512fp16
            | Feature::Avx10 => return self.os_avx512,
            // Linux also requires `arch_prctl(ARCH_REQ_XCOMP_PERM)` before
            // the first tile instruction; this crate has no AMX ops yet.
            Feature::AmxTile | Feature::AmxInt8 | Feature::AmxBf16 => XCR0_AMX,
            _ => 0,
        };
        self.xcr0 & need == need
    }

    /// Per-feature leaf check. `match` (not if-chain) so missing arms fail compile.
    fn cpu_has(&self, feature: Feature) -> bool {
        // Bits `raw-cpuid` reads from leaf 7 subleaf 1, which it queries
        // without checking leaf 7.0 EAX.
        if matches!(
            feature,
            Feature::AvxVnni
                | Feature::Avx512bf16
                | Feature::AvxIfma
                | Feature::AvxNeConvert
                | Feature::AvxVnniInt8
                | Feature::AvxVnniInt16
                | Feature::Avx10
        ) && !self.leaf7_sub1
        {
            return false;
        }
        match feature {
            Feature::Mmx => self.feature_info.as_ref().is_some_and(FeatureInfo::has_mmx),
            Feature::ThreeDNow => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_3dnow),
            Feature::Sse => self.feature_info.as_ref().is_some_and(FeatureInfo::has_sse),
            Feature::Sse2 => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_sse2),
            Feature::Sse3 => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_sse3),
            Feature::Sse4a => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_sse4a),
            Feature::Ssse3 => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_ssse3),
            Feature::Sse41 => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_sse41),
            Feature::Sse42 => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_sse42),
            Feature::Popcnt => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_popcnt),
            Feature::Aes => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_aesni),
            Feature::Pclmulqdq => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_pclmulqdq),
            Feature::Avx => self.feature_info.as_ref().is_some_and(FeatureInfo::has_avx),
            Feature::Xsave => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_xsave),
            Feature::Fma4 => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_fma4),
            Feature::Xop => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_xop),
            Feature::Rdrand => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_rdrand),
            Feature::F16c => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_f16c),
            Feature::Fsgsbase => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_fsgsbase),
            Feature::Bmi1 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_bmi1),
            Feature::Bmi2 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_bmi2),
            Feature::Lzcnt => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_lzcnt),
            Feature::Fma => self.feature_info.as_ref().is_some_and(FeatureInfo::has_fma),
            Feature::Movbe => self
                .feature_info
                .as_ref()
                .is_some_and(FeatureInfo::has_movbe),
            Feature::Hle => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_hle),
            Feature::Rtm => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_rtm),
            Feature::Avx2 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx2),
            Feature::Adx => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_adx),
            Feature::Rdseed => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_rdseed),
            Feature::Sha => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_sha),
            Feature::Avx512f => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512f),
            Feature::Avx512cd => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512cd),
            Feature::Avx512dq => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512dq),
            Feature::Avx512bw => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512bw),
            Feature::Avx512vl => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512vl),
            Feature::Avx512er => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512er),
            Feature::Avx512pf => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512pf),
            Feature::Avx512ifma => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_ifma),
            Feature::Avx512vbmi => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512vbmi),
            Feature::Avx5124vnniw => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_4vnniw),
            Feature::Avx5124fmaps => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_4fmaps),
            Feature::Avx512vbmi2 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512vbmi2),
            Feature::Gfni => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_gfni),
            Feature::Vaes => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_vaes),
            Feature::Vpclmulqdq => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_vpclmulqdq),
            Feature::Avx512vnni => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512vnni),
            Feature::Avx512bitalg => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512bitalg),
            Feature::Avx512vpopcntdq => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512vpopcntdq),
            Feature::Avx512bf16 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_bf16),
            Feature::Avx512vp2intersect => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_vp2intersect),
            Feature::AvxVnni => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx_vnni),
            Feature::Avx512fp16 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx512_fp16),
            Feature::AmxTile => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_amx_tile),
            Feature::AmxInt8 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_amx_int8),
            Feature::AmxBf16 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_amx_bf16),
            Feature::AvxIfma => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx_ifma),
            Feature::AvxNeConvert => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx_ne_convert),
            Feature::AvxVnniInt8 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx_vnni_int8),
            Feature::AvxVnniInt16 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx_vnni_int16),
            Feature::Avx10 => self
                .extended_features
                .as_ref()
                .is_some_and(ExtendedFeatures::has_avx10),
            Feature::Sha512 => self.sha_sm_leaf_eax & (1 << 0) != 0,
            Feature::Sm3 => self.sha_sm_leaf_eax & (1 << 1) != 0,
            Feature::Sm4 => self.sha_sm_leaf_eax & (1 << 2) != 0,
            Feature::Prfchw => self
                .extended_processor
                .as_ref()
                .is_some_and(ExtendedProcessorFeatureIdentifiers::has_prefetchw),
        }
    }
}

/// Bitset of which [`Feature`]s are present (one bit per [`Feature::ALL`] entry).
///
/// Prefer [`crate::x86::detect_features`] in application code: it is cached
/// and unions compile-time lower bounds. Call [`FeatureSet::detect`] only when
/// you need a one-off raw probe.
///
/// # Example
///
/// ```
/// # #[cfg(any(target_arch = "x86", target_arch = "x86_64"))] {
/// use miraculix::x86::{detect_features, Feature};
/// let set = detect_features();
/// if set.contains(Feature::Avx2) && set.contains_all(&[Feature::Fma, Feature::F16c]) {
///     // Ready for a V3-style float kernel.
/// }
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FeatureSet(u128);

impl FeatureSet {
    /// Probe the host once via `CPUID` (no process cache).
    ///
    /// Prefer [`crate::x86::detect_features`] for normal code.
    pub fn detect() -> Self {
        // 486-class CPUs (and some 32-bit emulators) have no CPUID at all.
        #[cfg(target_arch = "x86")]
        if !has_cpuid() {
            return Self(0);
        }
        let leaves = CpuidLeaves::read();
        let mut set = 0u128;
        for &feature in Feature::ALL {
            if leaves.supports(feature) {
                set |= 1 << feature.bit();
            }
        }
        Self(set)
    }

    /// `true` if this single extension is present.
    pub fn contains(self, feature: Feature) -> bool {
        self.0 & (1 << feature.bit()) != 0
    }

    /// `true` if every feature in `required` is present.
    pub fn contains_all(self, required: &[Feature]) -> bool {
        required.iter().all(|&f| self.contains(f))
    }

    /// Features present in **either** set (bitwise OR).
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) fn with(self, feature: Feature) -> Self {
        Self(self.0 | (1 << feature.bit()))
    }

    /// Without the 512-bit features: every `Avx512*` and `Avx10` (whose
    /// first version is 512 bit on every part that has it).
    pub(crate) fn without_512(self) -> Self {
        const WIDE: [Feature; 19] = [
            Feature::Avx512f,
            Feature::Avx512cd,
            Feature::Avx512dq,
            Feature::Avx512bw,
            Feature::Avx512vl,
            Feature::Avx512er,
            Feature::Avx512pf,
            Feature::Avx512ifma,
            Feature::Avx512vbmi,
            Feature::Avx5124vnniw,
            Feature::Avx5124fmaps,
            Feature::Avx512vbmi2,
            Feature::Avx512vnni,
            Feature::Avx512bitalg,
            Feature::Avx512vpopcntdq,
            Feature::Avx512bf16,
            Feature::Avx512vp2intersect,
            Feature::Avx512fp16,
            Feature::Avx10,
        ];
        let mut bits = self.0;
        for f in WIDE {
            bits &= !(1 << f.bit());
        }
        Self(bits)
    }
}

/// Process-wide cache for one full [`FeatureSet`] probe. Thin wrapper over
/// [`crate::level_cache::CachedU128`], shared by every arch that keeps a
/// 128-bit feature set.
pub(crate) struct CachedFeatureSet(crate::level_cache::CachedU128);

impl CachedFeatureSet {
    pub(crate) const fn new() -> Self {
        Self(crate::level_cache::CachedU128::new())
    }

    /// Cached value, or run `init` once (races may double-init; same CPU => same set).
    #[inline]
    pub(crate) fn get_or_init(&self, init: impl FnOnce() -> FeatureSet) -> FeatureSet {
        FeatureSet(self.0.get_or_init(|| init().0))
    }
}

#[cfg(test)]
mod os_state_tests {
    use super::*;

    fn leaves(xcr0: u64) -> CpuidLeaves {
        CpuidLeaves {
            feature_info: None,
            extended_features: None,
            extended_processor: None,
            sha_sm_leaf_eax: 0,
            leaf7_sub1: false,
            xcr0,
            os_avx512: os_avx512(xcr0),
        }
    }

    /// No XCR0 state (OSXSAVE clear, or the OS left AVX off): no VEX/EVEX
    /// feature passes, legacy-encoded ones do.
    #[test]
    fn without_os_state_only_legacy_encodings_pass() {
        let l = leaves(0);
        assert!(l.os_enables(Feature::Sse42));
        assert!(l.os_enables(Feature::Aes));
        assert!(l.os_enables(Feature::Gfni));
        for f in [
            Feature::Avx,
            Feature::Avx2,
            Feature::Fma,
            Feature::F16c,
            Feature::Sm3,
        ] {
            assert!(!l.os_enables(f), "{f:?}");
        }
        assert!(!l.os_enables(Feature::Avx512f));
        assert!(!l.os_enables(Feature::AmxTile));
    }

    /// AVX state on, AVX-512 state off (`noxsave`-style kernels, some VMs).
    #[test]
    fn avx_state_alone_does_not_enable_avx512() {
        let l = leaves(XCR0_AVX);
        assert!(l.os_enables(Feature::Avx2));
        assert!(l.os_enables(Feature::Vaes));
        if !cfg!(target_vendor = "apple") {
            // Apple asks the kernel instead of XCR0 (see `os_avx512`).
            assert!(!l.os_enables(Feature::Avx512f));
            assert!(leaves(XCR0_AVX512).os_enables(Feature::Avx512bw));
        }
        assert!(!leaves(XCR0_AVX512).os_enables(Feature::AmxInt8));
        assert!(leaves(XCR0_AVX512 | XCR0_AMX).os_enables(Feature::AmxInt8));
    }

    /// Leaf 7.1 bits only count when leaf 7 reports that subleaf.
    #[test]
    fn leaf7_sub1_bits_need_the_subleaf() {
        let mut l = leaves(XCR0_AVX512);
        l.sha_sm_leaf_eax = 0b111;
        // `sha_sm_leaf_eax` is only filled when the subleaf exists; with it
        // filled, the bits read through.
        assert!(l.cpu_has(Feature::Sm3));
        l.leaf7_sub1 = false;
        assert!(!l.cpu_has(Feature::AvxVnni));
        assert!(!l.cpu_has(Feature::Avx10));
    }
}

/// `true` if the `CPUID` instruction exists: the `EFLAGS.ID` bit (21) can be
/// toggled. Always true on SSE-era CPUs; only 486-class parts lack it.
/// (`core::arch::x86::has_cpuid` is still unstable.)
#[cfg(target_arch = "x86")]
pub(crate) fn has_cpuid() -> bool {
    if cfg!(target_feature = "sse") {
        return true;
    }
    let (before, after): (u32, u32);
    // SAFETY: only pushes and pops EFLAGS and restores the original value.
    unsafe {
        core::arch::asm!(
            "pushfd",
            "pop {0}",
            "mov {1}, {0}",
            "xor {1}, 0x200000",
            "push {1}",
            "popfd",
            "pushfd",
            "pop {1}",
            "push {0}",
            "popfd",
            out(reg) before,
            out(reg) after,
        );
    }
    (before ^ after) & 0x0020_0000 != 0
}

#[cfg(all(test, target_vendor = "apple"))]
mod darwin_tests {
    use super::darwin::parse_release;

    #[test]
    fn parses_kernel_release_strings() {
        assert_eq!(parse_release(b"21.3.0\0"), Some((21, 3, 0)));
        assert_eq!(parse_release(b"24.1.0"), Some((24, 1, 0)));
        assert_eq!(parse_release(b"21.3"), None);
        assert_eq!(parse_release(b"21.3.0.1"), None);
        assert_eq!(parse_release(b"x.3.0"), None);
        assert!((21, 2, 9) < (21, 3, 0) && (22, 0, 0) > (21, 3, 0));
    }
}

#[cfg(test)]
mod bit_index_tests {
    use super::Feature;

    /// `Feature::bit` relies on declaration order matching `Feature::ALL`;
    /// reordering one without the other fails here, not silently at runtime.
    #[test]
    fn bit_is_the_index_in_all() {
        for (i, &f) in Feature::ALL.iter().enumerate() {
            assert_eq!(f.bit() as usize, i, "{f:?}");
        }
        assert!(Feature::ALL.len() <= 128, "FeatureSet is a u128");
    }
}

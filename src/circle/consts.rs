//! π fractions, angle-unit factors and reduction splits, correctly rounded.
//!
//! Names follow `core::f64::consts` (`PI`, `TAU`, `FRAC_PI_2`, ..., where the
//! values coincide with `core`'s). Every `X` is the exact value rounded to
//! nearest even; `X_LO` is the rounded remainder, so `X + X_LO` carries about
//! twice the precision (used for exact unit conversion and range reduction).
//! The values come from π computed to 1600 bits with integer arithmetic; the
//! tests in `circle/test/consts.rs` recompute π and check each one.

/// `f64` constants. `X` is correctly rounded; `X + X_LO` is a
/// double-double good to about 106 bits.
pub mod f64 {
    /// π = 3.141592653589793 (`0x4009_21FB_5444_2D18`).
    pub const PI: f64 = f64::from_bits(0x4009_21FB_5444_2D18);
    /// `PI + PI_LO` = π to 107 bits.
    pub const PI_LO: f64 = f64::from_bits(0x3CA1_A626_3314_5C07);
    /// 2π.
    pub const TAU: f64 = f64::from_bits(0x4019_21FB_5444_2D18);
    pub const TAU_LO: f64 = f64::from_bits(0x3CB1_A626_3314_5C07);
    /// π/2.
    pub const FRAC_PI_2: f64 = f64::from_bits(0x3FF9_21FB_5444_2D18);
    pub const FRAC_PI_2_LO: f64 = f64::from_bits(0x3C91_A626_3314_5C07);
    /// π/3.
    pub const FRAC_PI_3: f64 = f64::from_bits(0x3FF0_C152_382D_7366);
    pub const FRAC_PI_3_LO: f64 = f64::from_bits(0xBC9E_E691_3347_C2A6);
    /// π/4.
    pub const FRAC_PI_4: f64 = f64::from_bits(0x3FE9_21FB_5444_2D18);
    pub const FRAC_PI_4_LO: f64 = f64::from_bits(0x3C81_A626_3314_5C07);
    /// π/6.
    pub const FRAC_PI_6: f64 = f64::from_bits(0x3FE0_C152_382D_7366);
    pub const FRAC_PI_6_LO: f64 = f64::from_bits(0xBC8E_E691_3347_C2A6);
    /// π/8.
    pub const FRAC_PI_8: f64 = f64::from_bits(0x3FD9_21FB_5444_2D18);
    pub const FRAC_PI_8_LO: f64 = f64::from_bits(0x3C71_A626_3314_5C07);
    /// 1/π.
    pub const FRAC_1_PI: f64 = f64::from_bits(0x3FD4_5F30_6DC9_C883);
    pub const FRAC_1_PI_LO: f64 = f64::from_bits(0xBC76_B01E_C541_7056);
    /// 2/π: quarter turns per radian.
    pub const FRAC_2_PI: f64 = f64::from_bits(0x3FE4_5F30_6DC9_C883);
    pub const FRAC_2_PI_LO: f64 = f64::from_bits(0xBC86_B01E_C541_7056);

    /// π/180 = 0.017453292519943295.
    pub const DEG_TO_RAD: f64 = f64::from_bits(0x3F91_DF46_A252_9D39);
    pub const DEG_TO_RAD_LO: f64 = f64::from_bits(0x3C15_C1D8_BECD_D291);
    /// 180/π = 57.29577951308232.
    pub const RAD_TO_DEG: f64 = f64::from_bits(0x404C_A5DC_1A63_C1F8);
    pub const RAD_TO_DEG_LO: f64 = f64::from_bits(0xBCE1_E7AB_4564_05F9);
    /// 2π (radians per turn).
    pub const TURN_TO_RAD: f64 = TAU;
    pub const TURN_TO_RAD_LO: f64 = TAU_LO;
    /// 1/(2π).
    pub const RAD_TO_TURN: f64 = f64::from_bits(0x3FC4_5F30_6DC9_C883);
    pub const RAD_TO_TURN_LO: f64 = f64::from_bits(0xBC66_B01E_C541_7056);
    /// π (radians per half turn).
    pub const HALF_TURN_TO_RAD: f64 = PI;
    pub const HALF_TURN_TO_RAD_LO: f64 = PI_LO;
    /// 1/π.
    pub const RAD_TO_HALF_TURN: f64 = FRAC_1_PI;
    pub const RAD_TO_HALF_TURN_LO: f64 = FRAC_1_PI_LO;
    /// π/200 = 0.015707963267948967.
    pub const GON_TO_RAD: f64 = f64::from_bits(0x3F90_15BF_9217_271A);
    pub const GON_TO_RAD_LO: f64 = f64::from_bits(0xBC2C_9BF8_1089_C7A5);
    /// 200/π = 63.66197723675813.
    pub const RAD_TO_GON: f64 = f64::from_bits(0x404F_D4BB_AB8B_494C);
    pub const RAD_TO_GON_LO: f64 = f64::from_bits(0x3CD1_199F_D793_80F2);

    /// fdlibm's `pio2_1`: π/2 cut to 33 bits, so `n * PIO2_HI` is exact for
    /// `|n| < 2^20`. Not the rounded π/2 (that is [`FRAC_PI_2`]).
    pub const PIO2_HI: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
    /// fdlibm's `pio2_1t`: `PIO2_HI + PIO2_LO` = π/2 to 86 bits.
    pub const PIO2_LO: f64 = f64::from_bits(0x3DD0_B461_1A62_6331);
    /// π/2 in four parts for Cody-Waite reduction (fdlibm's `pio2_1`,
    /// `pio2_2`, `pio2_3`, `pio2_3t`). The first three have at most 32
    /// significant bits (`n * part` exact for `|n| < 2^21`); the sum is π/2
    /// to within `7.4e-49`.
    pub const PIO2_SPLIT: [f64; 4] = [
        PIO2_HI,
        f64::from_bits(0x3DD0_B461_1A60_0000),
        f64::from_bits(0x3BA3_198A_2E00_0000),
        f64::from_bits(0x397B_839A_2520_49C1),
    ];
    /// π/2 in four parts for the Cody-Waite reduction of `f32` arguments
    /// (computed in `f64`): the first three have at most 24 significant bits,
    /// so for `|n| < 2^29` every `n * part` is exact and, for an `f32` `x`,
    /// so are the first two subtractions; the last part carries 53 bits. The
    /// sum is π/2 to within `5.3e-40`.
    pub const PIO2_SPLIT24: [f64; 4] = [
        f64::from_bits(0x3FF9_21FB_6000_0000),
        f64::from_bits(0xBE67_77A5_C000_0000),
        f64::from_bits(0xBCDE_E59D_A000_0000),
        f64::from_bits(0x3B29_8A2E_0370_7345),
    ];
}

/// `f32` constants. `X` is correctly rounded; `X + X_LO` is a
/// double-`f32` good to about 48 bits.
pub mod f32 {
    /// π (`0x4049_0FDB`).
    pub const PI: f32 = f32::from_bits(0x4049_0FDB);
    pub const PI_LO: f32 = f32::from_bits(0xB3BB_BD2E);
    /// 2π.
    pub const TAU: f32 = f32::from_bits(0x40C9_0FDB);
    pub const TAU_LO: f32 = f32::from_bits(0xB43B_BD2E);
    /// π/2.
    pub const FRAC_PI_2: f32 = f32::from_bits(0x3FC9_0FDB);
    pub const FRAC_PI_2_LO: f32 = f32::from_bits(0xB33B_BD2E);
    /// π/3.
    pub const FRAC_PI_3: f32 = f32::from_bits(0x3F86_0A92);
    pub const FRAC_PI_3_LO: f32 = f32::from_bits(0xB2FA_5193);
    /// π/4.
    pub const FRAC_PI_4: f32 = f32::from_bits(0x3F49_0FDB);
    pub const FRAC_PI_4_LO: f32 = f32::from_bits(0xB2BB_BD2E);
    /// π/6.
    pub const FRAC_PI_6: f32 = f32::from_bits(0x3F06_0A92);
    pub const FRAC_PI_6_LO: f32 = f32::from_bits(0xB27A_5193);
    /// π/8.
    pub const FRAC_PI_8: f32 = f32::from_bits(0x3EC9_0FDB);
    pub const FRAC_PI_8_LO: f32 = f32::from_bits(0xB23B_BD2E);
    /// 1/π.
    pub const FRAC_1_PI: f32 = f32::from_bits(0x3EA2_F983);
    pub const FRAC_1_PI_LO: f32 = f32::from_bits(0x325C_9C88);
    /// 2/π.
    pub const FRAC_2_PI: f32 = f32::from_bits(0x3F22_F983);
    pub const FRAC_2_PI_LO: f32 = f32::from_bits(0x32DC_9C88);

    /// π/180 (`0x3C8E_FA35`; `PI / 180.0` in `f32` gives the same).
    pub const DEG_TO_RAD: f32 = f32::from_bits(0x3C8E_FA35);
    pub const DEG_TO_RAD_LO: f32 = f32::from_bits(0x2F14_A74E);
    /// 180/π (`0x4265_2EE1`; `180.0 / PI` in `f32` gives `0x4265_2EE0`).
    pub const RAD_TO_DEG: f32 = f32::from_bits(0x4265_2EE1);
    pub const RAD_TO_DEG_LO: f32 = f32::from_bits(0xB533_87C1);
    /// 2π.
    pub const TURN_TO_RAD: f32 = TAU;
    pub const TURN_TO_RAD_LO: f32 = TAU_LO;
    /// 1/(2π).
    pub const RAD_TO_TURN: f32 = f32::from_bits(0x3E22_F983);
    pub const RAD_TO_TURN_LO: f32 = f32::from_bits(0x31DC_9C88);
    /// π.
    pub const HALF_TURN_TO_RAD: f32 = PI;
    pub const HALF_TURN_TO_RAD_LO: f32 = PI_LO;
    /// 1/π.
    pub const RAD_TO_HALF_TURN: f32 = FRAC_1_PI;
    pub const RAD_TO_HALF_TURN_LO: f32 = FRAC_1_PI_LO;
    /// π/200.
    pub const GON_TO_RAD: f32 = f32::from_bits(0x3C80_ADFD);
    pub const GON_TO_RAD_LO: f32 = f32::from_bits(0xB05E_8D8E);
    /// 200/π.
    pub const RAD_TO_GON: f32 = f32::from_bits(0x427E_A5DD);
    pub const RAD_TO_GON_LO: f32 = f32::from_bits(0x35B8_B495);

    /// π/2 in four parts for the `f32` Cody-Waite reduction: the first three
    /// have at most 12 significant bits (`n * part` exact for `|n| < 2^12`),
    /// the sum is π/2 to within `2.1e-21`.
    pub const PIO2_SPLIT: [f32; 4] = [
        f32::from_bits(0x3FC9_1000),
        f32::from_bits(0xB695_7000),
        f32::from_bits(0xB06F_5000),
        f32::from_bits(0x298C_234C),
    ];
}

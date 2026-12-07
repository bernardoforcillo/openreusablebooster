//! Structure-of-arrays layout constants shared by the host and the WGSL kernels.
//!
//! Every constant is declared once in the `consts!` list below, which also
//! generates `CONSTS` and the WGSL prelude, so the two sides cannot drift.

macro_rules! consts {
    ($($name:ident = $val:expr;)*) => {
        $(pub const $name: u32 = $val;)*
        /// Every constant above, by name.
        pub const CONSTS: &[(&str, u32)] = &[$((stringify!($name), $name)),*];
    };
}

consts! {
    // Workgroup and limits.
    WORKGROUP_SIZE = 64;
    MAX_SUBSTEPS_PER_DISPATCH = 50;
    MAX_ENVS = 65535 * 64;
    // State f32, field-major.
    SF_POS = 0;
    SF_VEL = 3;
    SF_Q = 6;
    SF_OMEGA = 10;
    SF_PROP = 13;
    SF_THR_LEVEL = 14;
    SF_GIMBAL = 15;
    SF_GEAR_POS = 17;
    SF_CMD_THROTTLE = 18;
    SF_CMD_GIMBAL = 19;
    SF_PREV_THROTTLE = 21;
    SF_PREV_GIMBAL = 22;
    SF_SPEC_FORCE = 24;
    SF_LEG_LOAD = 27;
    SF_POS_LO = 31;
    SF_VEL_LO = 34;
    SF_PROP_LO = 37;
    // Compensation residual of SF_THR_LEVEL (the level is hi + lo).
    SF_THR_LEVEL_LO = 38;
    // Touchdown snapshot (6 consecutive floats) and the last tick mass flow.
    SF_TD = 39;
    SF_MDOT_LAST = 45;
    SF_COUNT = 46;
    // State u32.
    SU_TICK = 0;
    SU_EPISODE = 1;
    SU_ON_TICKS = 2;
    SU_LIT = 3;
    SU_FLAGS = 4;
    SU_CONTACT_COUNT = 5;
    SU_INVALID = 6;
    SU_KEY0 = 7;
    SU_KEY1 = 8;
    SU_CMD_BITS = 9;
    SU_PREV_CMD_BITS = 10;
    SU_SINCE_ACTION = 11;
    SU_IGN_TICKS = 12;
    SU_DELAY_TICKS = 13;
    SU_PROBE_SINCE = 14;
    SU_LOSS_ONSET_TICK = 15;
    SU_FIRST_CONTACT = 16;
    SU_STILL_SINCE = 17;
    SU_END_REASON = 18;
    SU_END_TICK = 19;
    SU_GEAR_LOCK_FAILS = 20;
    SU_COUNT = 21;
    CMD_BIT_ENGINE = 1;
    CMD_BIT_GEAR = 2;
    PROBE_NONE = 0xFFFF_FFFF;
    // Params f32.
    PF_DRY_MASS = 0;
    PF_DRY_CG_X = 1;
    PF_INERTIA_SCALE = 2;
    PF_THRUST_VAC = 3;
    PF_ISP_VAC = 4;
    PF_CA_SCALE = 5;
    PF_CN_SCALE = 6;
    PF_WIND = 7;
    PF_THROTTLE_TAU = 10;
    PF_GIMBAL_TAU = 11;
    PF_LOSS_FACTOR = 12;
    // Kept for readers of the params; the engine uses SU_LOSS_ONSET_TICK.
    PF_LOSS_ONSET = 13;
    PF_SIGMA_POS = 14;
    PF_SIGMA_VEL = 15;
    PF_SIGMA_ATT = 16;
    PF_SIGMA_GYRO = 17;
    PF_SIGMA_ACCEL = 18;
    PF_SIGMA_ALT = 19;
    PF_COUNT = 20;
    // Actions, row-major [N][ACT_DIM].
    ACT_ENGINE_ON = 0;
    ACT_THROTTLE = 1;
    ACT_GIMBAL_PITCH = 2;
    ACT_GIMBAL_YAW = 3;
    ACT_GEAR = 4;
    ACT_DIM = 5;
    // Obs, row-major [N][OBS_DIM].
    OBS_POS = 0;
    OBS_VEL = 3;
    OBS_Q = 6;
    OBS_OMEGA = 10;
    OBS_SPEC_FORCE = 13;
    OBS_PROP = 16;
    OBS_THROTTLE = 17;
    OBS_GIMBAL = 18;
    OBS_GEAR_POS = 20;
    OBS_FOOT_ALT = 21;
    OBS_ALT = 22;
    OBS_TILT = 23;
    OBS_LEG_LOAD = 24;
    OBS_CONTACT_COUNT = 28;
    OBS_FLAGS = 29;
    OBS_T = 30;
    OBS_INVALID = 31;
    OBS_DIM = 32;
    // Signals, row-major [N][SIG_DIM], noise-free, written after the obs row.
    SIG_POS = 0;
    SIG_VEL = 3;
    SIG_TILT = 6;
    SIG_RATE = 7;
    SIG_RATE_T = 8;
    SIG_ALT = 9;
    SIG_FOOT_ALT = 10;
    SIG_FOOT_OFFSET = 11;
    SIG_PROP = 12;
    SIG_MDOT = 13;
    SIG_END_REASON = 14;
    SIG_END_T = 15;
    SIG_FIRST_CONTACT_T = 16;
    SIG_TD_VZ = 17;
    SIG_TD_VH = 18;
    SIG_TD_TILT = 19;
    SIG_TD_RATE_T = 20;
    SIG_TD_OFFSET = 21;
    SIG_TD_PROP = 22;
    SIG_T = 23;
    SIG_DIM = 24;
    OUT_DIM = 56;
    TICK_NONE = 0xFFFF_FFFF;
    // Flags.
    FLAG_CONTACT = 1;
    FLAG_STRUCTURAL = 2;
    FLAG_UNLOCKED_TOUCH = 4;
    FLAG_PROP_EXHAUSTED = 8;
    FLAG_NONFINITE = 16;
    FLAG_GROUND = 32;
    FLAG_LEG_FAILED_0 = 256;
    FLAG_ANY_LEG_FAILED = 0xF00;
    // Reset input u32, field-major: `rin_u[F·N + e]`, or `rin_u[F·n_rows + r]`
    // for the compact rows of an indexed reset.
    RIN_MASK = 0;
    RIN_KEY0 = 1;
    RIN_KEY1 = 2;
    RIN_IGN_TICKS = 3;
    RIN_DELAY_TICKS = 4;
    RIN_GEAR_DEPLOY = 5;
    RIN_LOSS_ONSET_TICK = 6;
    RIN_GEAR_LOCK_FAILS = 7;
    // The env id of a compact row of an indexed reset.
    RIN_ENV_ID = 8;
    RIN_U_COUNT = 9;
    // Reset input f32, field-major, laid out as the u32 inputs.
    RIN_POS = 0;
    RIN_VEL = 3;
    RIN_Q = 6;
    RIN_OMEGA = 10;
    RIN_PROP = 13;
    RIN_GEAR_POS = 14;
    RIN_PARAMS = 15;
    RIN_F_COUNT = 35;
    PURPOSE_RESET = 1;
    PURPOSE_OBS = 2;
    PURPOSE_EVENT = 3;
    PURPOSE_FAULT = 4;
    PURPOSE_POLICY = 5;
}

/// WGSL declarations of every constant: one `const NAME: u32 = Vu;` per entry.
pub fn wgsl_prelude() -> String {
    let mut s = String::new();
    for (name, v) in CONSTS {
        s.push_str(&format!("const {name}: u32 = {v}u;\n"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that the (start, len) spans tile `0..count` exactly once.
    fn tiles(what: &str, spans: &[(u32, u32)], count: u32) {
        let mut seen = vec![0u32; count as usize];
        for &(start, len) in spans {
            for i in start..start + len {
                assert!(i < count, "{what}: index {i} out of range");
                seen[i as usize] += 1;
            }
        }
        for (i, c) in seen.iter().enumerate() {
            assert_eq!(*c, 1, "{what}: index {i} covered {c} times");
        }
    }

    #[test]
    fn state_fields_are_dense() {
        tiles(
            "SF",
            &[
                (SF_POS, 3),
                (SF_VEL, 3),
                (SF_Q, 4),
                (SF_OMEGA, 3),
                (SF_PROP, 1),
                (SF_THR_LEVEL, 1),
                (SF_GIMBAL, 2),
                (SF_GEAR_POS, 1),
                (SF_CMD_THROTTLE, 1),
                (SF_CMD_GIMBAL, 2),
                (SF_PREV_THROTTLE, 1),
                (SF_PREV_GIMBAL, 2),
                (SF_SPEC_FORCE, 3),
                (SF_LEG_LOAD, 4),
                (SF_POS_LO, 3),
                (SF_VEL_LO, 3),
                (SF_PROP_LO, 1),
                (SF_THR_LEVEL_LO, 1),
                (SF_TD, 6),
                (SF_MDOT_LAST, 1),
            ],
            SF_COUNT,
        );
        let su = [
            SU_TICK,
            SU_EPISODE,
            SU_ON_TICKS,
            SU_LIT,
            SU_FLAGS,
            SU_CONTACT_COUNT,
            SU_INVALID,
            SU_KEY0,
            SU_KEY1,
            SU_CMD_BITS,
            SU_PREV_CMD_BITS,
            SU_SINCE_ACTION,
            SU_IGN_TICKS,
            SU_DELAY_TICKS,
            SU_PROBE_SINCE,
            SU_LOSS_ONSET_TICK,
            SU_FIRST_CONTACT,
            SU_STILL_SINCE,
            SU_END_REASON,
            SU_END_TICK,
            SU_GEAR_LOCK_FAILS,
        ];
        tiles(
            "SU",
            &su.iter().map(|&i| (i, 1)).collect::<Vec<_>>(),
            SU_COUNT,
        );
        tiles(
            "PF",
            &[
                (PF_DRY_MASS, 1),
                (PF_DRY_CG_X, 1),
                (PF_INERTIA_SCALE, 1),
                (PF_THRUST_VAC, 1),
                (PF_ISP_VAC, 1),
                (PF_CA_SCALE, 1),
                (PF_CN_SCALE, 1),
                (PF_WIND, 3),
                (PF_THROTTLE_TAU, 1),
                (PF_GIMBAL_TAU, 1),
                (PF_LOSS_FACTOR, 1),
                (PF_LOSS_ONSET, 1),
                (PF_SIGMA_POS, 1),
                (PF_SIGMA_VEL, 1),
                (PF_SIGMA_ATT, 1),
                (PF_SIGMA_GYRO, 1),
                (PF_SIGMA_ACCEL, 1),
                (PF_SIGMA_ALT, 1),
            ],
            PF_COUNT,
        );
        tiles(
            "OBS",
            &[
                (OBS_POS, 3),
                (OBS_VEL, 3),
                (OBS_Q, 4),
                (OBS_OMEGA, 3),
                (OBS_SPEC_FORCE, 3),
                (OBS_PROP, 1),
                (OBS_THROTTLE, 1),
                (OBS_GIMBAL, 2),
                (OBS_GEAR_POS, 1),
                (OBS_FOOT_ALT, 1),
                (OBS_ALT, 1),
                (OBS_TILT, 1),
                (OBS_LEG_LOAD, 4),
                (OBS_CONTACT_COUNT, 1),
                (OBS_FLAGS, 1),
                (OBS_T, 1),
                (OBS_INVALID, 1),
            ],
            OBS_DIM,
        );
        let rin_u = [
            RIN_MASK,
            RIN_KEY0,
            RIN_KEY1,
            RIN_IGN_TICKS,
            RIN_DELAY_TICKS,
            RIN_GEAR_DEPLOY,
            RIN_LOSS_ONSET_TICK,
            RIN_GEAR_LOCK_FAILS,
            RIN_ENV_ID,
        ];
        tiles(
            "RIN_U",
            &rin_u.iter().map(|&i| (i, 1)).collect::<Vec<_>>(),
            RIN_U_COUNT,
        );
        tiles(
            "RIN_F",
            &[
                (RIN_POS, 3),
                (RIN_VEL, 3),
                (RIN_Q, 4),
                (RIN_OMEGA, 3),
                (RIN_PROP, 1),
                (RIN_GEAR_POS, 1),
                (RIN_PARAMS, PF_COUNT),
            ],
            RIN_F_COUNT,
        );
    }

    #[test]
    fn signal_columns_tile_the_row() {
        tiles(
            "SIG",
            &[
                (SIG_POS, 3),
                (SIG_VEL, 3),
                (SIG_TILT, 1),
                (SIG_RATE, 1),
                (SIG_RATE_T, 1),
                (SIG_ALT, 1),
                (SIG_FOOT_ALT, 1),
                (SIG_FOOT_OFFSET, 1),
                (SIG_PROP, 1),
                (SIG_MDOT, 1),
                (SIG_END_REASON, 1),
                (SIG_END_T, 1),
                (SIG_FIRST_CONTACT_T, 1),
                (SIG_TD_VZ, 1),
                (SIG_TD_VH, 1),
                (SIG_TD_TILT, 1),
                (SIG_TD_RATE_T, 1),
                (SIG_TD_OFFSET, 1),
                (SIG_TD_PROP, 1),
                (SIG_T, 1),
            ],
            SIG_DIM,
        );
        assert_eq!(OUT_DIM, OBS_DIM + SIG_DIM);
        let p = [
            PURPOSE_EVENT,
            PURPOSE_FAULT,
            PURPOSE_POLICY,
            PURPOSE_RESET,
            PURPOSE_OBS,
        ];
        for (i, a) in p.iter().enumerate() {
            assert!(*a < 256);
            for b in &p[i + 1..] {
                assert_ne!(a, b);
            }
        }
        let s = wgsl_prelude();
        assert!(s.contains("const SIG_DIM: u32 = 24u;"));
        assert!(s.contains("const TICK_NONE: u32 = 4294967295u;"));
    }

    #[test]
    fn wgsl_prelude_declares_every_constant() {
        let p = wgsl_prelude();
        assert!(p.contains("const SF_COUNT: u32 = 46u;"));
        assert!(p.contains("const SU_COUNT: u32 = 21u;"));
        assert!(p.contains("const OBS_DIM: u32 = 32u;"));
        assert_eq!(p.lines().count(), CONSTS.len());
        for (name, v) in CONSTS {
            assert!(p.contains(&format!("const {name}: u32 = {v}u;")), "{name}");
        }
    }
}

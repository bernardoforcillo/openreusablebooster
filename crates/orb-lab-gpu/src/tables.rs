//! Table-buffer packing: one read-only f32 buffer shared by every env, with a
//! fixed header of vehicle, gear and Earth constants, the US76 layer bases,
//! the aerodynamic tables and the structural probe list.

use crate::config::BatchConfig;
use crate::cpu::contact::{ContactModel, foot_lever_max_m};
use crate::error::BatchError;
use sim_core::contact::{CONTACT_SUBSTEP_GATE_M, contact_substeps, friction_roll_lambda_max};
use sim_models::env::earth::OMEGA_EARTH;
use sim_models::env::{Atmosphere, UsStd1976};
use sim_models::vehicle::{LEGS, LandingGear, structural_probes};

macro_rules! tab_consts {
    ($($name:ident = $val:expr;)*) => {
        $(pub const $name: usize = $val;)*
        /// Every header index above, by name.
        pub const TAB_CONSTS: &[(&str, usize)] = &[$((stringify!($name), $name)),*];
    };
}

tab_consts! {
    // Earth and pad.
    TAB_OMEGA_ENU = 0;
    TAB_SPIN_AXIS_ENU = 3;
    TAB_ATMO_ON = 6;
    // Geometry and mass.
    TAB_REF_AREA = 7;
    TAB_LENGTH = 8;
    TAB_DIAMETER = 9;
    TAB_TANK_RADIUS = 10;
    TAB_TANK_BOTTOM_X = 11;
    TAB_PROP_DENSITY = 12;
    TAB_DRY_INERTIA = 13;
    // Engine and gimbal.
    TAB_EXIT_AREA = 16;
    TAB_MIN_THROTTLE = 17;
    TAB_MAX_THROTTLE = 18;
    TAB_GIMBAL_MAX_ANGLE = 19;
    TAB_GIMBAL_MAX_RATE = 20;
    // Gear geometry (Decision 7).
    TAB_GEAR_HINGE_X = 21;
    TAB_GEAR_HINGE_R = 22;
    TAB_GEAR_LEG_LEN = 23;
    TAB_GEAR_THETA_D = 24;
    TAB_GEAR_FOOT_X = 25;
    TAB_GEAR_FOOT_R = 26;
    TAB_GEAR_AZ_COS = 27;
    TAB_GEAR_AZ_SIN = 31;
    // Gear dynamics.
    TAB_GEAR_K = 35;
    TAB_GEAR_C = 36;
    TAB_GEAR_MU = 37;
    TAB_GEAR_V_EPS = 38;
    TAB_GEAR_LEG_MAX = 39;
    TAB_GEAR_DEPLOY_S = 40;
    TAB_GEAR_STOW_S = 41;
    TAB_GEAR_IMPACT_SPEED = 42;
    TAB_GEAR_CONTACT_MAX_TICKS = 43;
    TAB_GEAR_AERO_AREA = 44;
    TAB_GEAR_AERO_XCP_SHIFT = 45;
    // Contact sub-stepping (Decision 17).
    TAB_CONTACT_NSUB = 46;
    TAB_CONTACT_GATE_M = 47;
    // Stage contact gate (Piano 5b-perf Decision 5): 1.0 on, 0.0 off, and
    // the foot lever bound of `foot_lever_max_m`, m.
    TAB_STAGE_GATE = 48;
    TAB_FOOT_LEVER_M = 49;
    // Always +0.0: the optimization barrier of `opaque()` in common.wgsl.
    TAB_OPAQUE_ZERO = 63;
    // Layout.
    TAB_HEADER_LEN = 64;
    TAB_ATMO = 64;
    TAB_AERO = 92;
}

/// US76 layers: (base geopotential altitude [m], lapse rate [K/m]).
const ATMO_LAYERS: [(f64, f64); 7] = [
    (0.0, -0.0065),
    (11000.0, 0.0),
    (20000.0, 0.001),
    (32000.0, 0.0028),
    (47000.0, 0.0),
    (51000.0, -0.0028),
    (71000.0, -0.002),
];

/// Values per atmosphere layer: `[h_base_geopot, T_base, lapse, p_base]`.
const ATMO_STRIDE: usize = 4;

/// Offsets of the variable-length parts of the table buffer (in f32 units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableLayout {
    pub n_mach: u32,
    pub n_aoa: u32,
    pub mach_off: u32,
    pub aoa_off: u32,
    pub ca_off: u32,
    pub cn_off: u32,
    pub xcp_off: u32,
    pub probe_off: u32,
    pub n_probes: u32,
    pub len: u32,
}

impl TableLayout {
    /// WGSL `const` declarations of every header index and of this layout.
    pub fn wgsl_consts(&self) -> String {
        let mut s = String::new();
        for (name, v) in TAB_CONSTS {
            s.push_str(&format!("const {name}: u32 = {v}u;\n"));
        }
        for (name, v) in [
            ("AERO_N_MACH", self.n_mach),
            ("AERO_N_AOA", self.n_aoa),
            ("AERO_MACH_OFF", self.mach_off),
            ("AERO_AOA_OFF", self.aoa_off),
            ("AERO_CA_OFF", self.ca_off),
            ("AERO_CN_OFF", self.cn_off),
            ("AERO_XCP_OFF", self.xcp_off),
            ("PROBE_OFF", self.probe_off),
            ("N_PROBES", self.n_probes),
            ("TAB_LEN", self.len),
        ] {
            s.push_str(&format!("const {name}: u32 = {v}u;\n"));
        }
        s
    }
}

fn shape_err(what: &str) -> BatchError {
    BatchError::InvalidConfig(format!("vehicle aero: {what}"))
}

/// Packs the shared table buffer of `cfg`.
pub fn pack_tables(cfg: &BatchConfig) -> Result<(Vec<f32>, TableLayout), BatchError> {
    cfg.validate()?;
    let v = &cfg.vehicle;
    let a = &v.aero;
    let (n_mach, n_aoa) = (a.mach.len(), a.aoa_deg.len());
    if n_mach == 0 || n_aoa == 0 {
        return Err(shape_err("mach and aoa_deg must not be empty"));
    }
    for (name, t) in [("ca", &a.ca), ("cn", &a.cn), ("xcp", &a.xcp)] {
        if t.len() != n_mach || t.iter().any(|row| row.len() != n_aoa) {
            return Err(shape_err(&format!("{name} must be {n_mach} x {n_aoa}")));
        }
    }

    let g = &v.landing_gear;
    let gear = LandingGear::new(g.clone());
    let probes = structural_probes(&v.geometry, g.probe_spacing_m);

    let mach_off = TAB_AERO;
    let aoa_off = mach_off + n_mach;
    let ca_off = aoa_off + n_aoa;
    let cn_off = ca_off + n_mach * n_aoa;
    let xcp_off = cn_off + n_mach * n_aoa;
    let probe_off = xcp_off + n_mach * n_aoa;
    let len = probe_off + 3 * probes.len();
    let mut t = vec![0.0f32; len];

    let mut put = |i: usize, x: f64| t[i] = x as f32;

    // Earth and pad.
    let lat = cfg.pad_lat_deg.to_radians();
    let axis = [0.0, lat.cos(), lat.sin()];
    for (k, ax) in axis.iter().enumerate() {
        put(TAB_OMEGA_ENU + k, OMEGA_EARTH * ax);
        put(TAB_SPIN_AXIS_ENU + k, *ax);
    }
    put(TAB_ATMO_ON, if cfg.atmosphere { 1.0 } else { 0.0 });

    // Geometry and mass.
    put(TAB_REF_AREA, v.geometry.ref_area);
    put(TAB_LENGTH, v.geometry.length);
    put(TAB_DIAMETER, v.geometry.diameter);
    put(TAB_TANK_RADIUS, v.mass.tank_radius);
    put(TAB_TANK_BOTTOM_X, v.mass.tank_bottom_x);
    put(TAB_PROP_DENSITY, v.mass.prop_density);
    for (k, i) in v.mass.dry_inertia.iter().enumerate() {
        put(TAB_DRY_INERTIA + k, *i);
    }

    // Engine and gimbal.
    put(TAB_EXIT_AREA, v.engine.exit_area);
    put(TAB_MIN_THROTTLE, v.engine.min_throttle);
    put(TAB_MAX_THROTTLE, v.engine.max_throttle);
    put(TAB_GIMBAL_MAX_ANGLE, v.gimbal.max_angle_deg.to_radians());
    put(TAB_GIMBAL_MAX_RATE, v.gimbal.max_rate_deg_s.to_radians());

    // Gear geometry.
    put(TAB_GEAR_HINGE_X, g.hinge_x_m);
    put(TAB_GEAR_HINGE_R, g.hinge_radius_m);
    put(TAB_GEAR_LEG_LEN, gear.leg_length_m());
    put(TAB_GEAR_THETA_D, gear.deployed_angle_rad());
    put(TAB_GEAR_FOOT_X, -g.foot_below_nozzle_m);
    put(TAB_GEAR_FOOT_R, g.foot_radius_m);
    for (k, az) in g.azimuths_deg.iter().enumerate().take(LEGS) {
        let az = az.to_radians();
        put(TAB_GEAR_AZ_COS + k, az.cos());
        put(TAB_GEAR_AZ_SIN + k, az.sin());
    }

    // Gear dynamics.
    let hz = f64::from(cfg.physics_hz);
    put(TAB_GEAR_K, g.stiffness_n_per_m);
    put(TAB_GEAR_C, g.damping_n_s_per_m);
    put(TAB_GEAR_MU, g.friction_mu);
    put(TAB_GEAR_V_EPS, g.friction_v_eps_mps);
    put(TAB_GEAR_LEG_MAX, g.leg_max_load_n);
    put(TAB_GEAR_DEPLOY_S, g.deploy_s);
    put(TAB_GEAR_STOW_S, g.stow_s);
    put(TAB_GEAR_IMPACT_SPEED, g.structural_impact_speed_mps);
    put(
        TAB_GEAR_CONTACT_MAX_TICKS,
        (g.structural_contact_max_s * hz).round(),
    );
    put(TAB_GEAR_AERO_AREA, g.aero_drag_area_m2);
    put(TAB_GEAR_AERO_XCP_SHIFT, g.aero_xcp_shift_m);

    // Contact sub-stepping.
    let n_sub = contact_substeps(cfg.dt(), friction_roll_lambda_max(g, v.mass.dry_inertia[0]));
    put(TAB_CONTACT_NSUB, f64::from(n_sub));
    put(TAB_CONTACT_GATE_M, CONTACT_SUBSTEP_GATE_M);
    put(
        TAB_STAGE_GATE,
        if cfg.kernel.stage_contact_gate {
            1.0
        } else {
            0.0
        },
    );
    put(TAB_FOOT_LEVER_M, foot_lever_max_m(&ContactModel::new(cfg)));
    put(TAB_OPAQUE_ZERO, 0.0);

    // US76 layer bases, computed in f64.
    for (i, &(hb, lapse)) in ATMO_LAYERS.iter().enumerate() {
        let s = UsStd1976.sample(hb);
        let o = TAB_ATMO + ATMO_STRIDE * i;
        put(o, hb);
        put(o + 1, s.temperature);
        put(o + 2, lapse);
        put(o + 3, s.pressure);
    }

    // Aero tables, aoa in radians, `[i_mach * n_aoa + j_aoa]`.
    for (i, &m) in a.mach.iter().enumerate() {
        put(mach_off + i, m);
    }
    for (j, &d) in a.aoa_deg.iter().enumerate() {
        put(aoa_off + j, d.to_radians());
    }
    for i in 0..n_mach {
        for j in 0..n_aoa {
            let k = i * n_aoa + j;
            put(ca_off + k, a.ca[i][j]);
            put(cn_off + k, a.cn[i][j]);
            put(xcp_off + k, a.xcp[i][j]);
        }
    }

    // Structural probes, body axes.
    for (i, p) in probes.iter().enumerate() {
        for k in 0..3 {
            put(probe_off + 3 * i + k, p[k]);
        }
    }

    let u = |x: usize| {
        u32::try_from(x).map_err(|_| BatchError::InvalidConfig("table too large".into()))
    };
    let layout = TableLayout {
        n_mach: u(n_mach)?,
        n_aoa: u(n_aoa)?,
        mach_off: u(mach_off)?,
        aoa_off: u(aoa_off)?,
        ca_off: u(ca_off)?,
        cn_off: u(cn_off)?,
        xcp_off: u(xcp_off)?,
        probe_off: u(probe_off)?,
        n_probes: u(probes.len())?,
        len: u(len)?,
    };
    Ok((t, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_indices_fit_and_do_not_overlap() {
        // (start, len) of every header field.
        let spans = [
            (TAB_OMEGA_ENU, 3),
            (TAB_SPIN_AXIS_ENU, 3),
            (TAB_ATMO_ON, 1),
            (TAB_REF_AREA, 1),
            (TAB_LENGTH, 1),
            (TAB_DIAMETER, 1),
            (TAB_TANK_RADIUS, 1),
            (TAB_TANK_BOTTOM_X, 1),
            (TAB_PROP_DENSITY, 1),
            (TAB_DRY_INERTIA, 3),
            (TAB_EXIT_AREA, 1),
            (TAB_MIN_THROTTLE, 1),
            (TAB_MAX_THROTTLE, 1),
            (TAB_GIMBAL_MAX_ANGLE, 1),
            (TAB_GIMBAL_MAX_RATE, 1),
            (TAB_GEAR_HINGE_X, 1),
            (TAB_GEAR_HINGE_R, 1),
            (TAB_GEAR_LEG_LEN, 1),
            (TAB_GEAR_THETA_D, 1),
            (TAB_GEAR_FOOT_X, 1),
            (TAB_GEAR_FOOT_R, 1),
            (TAB_GEAR_AZ_COS, LEGS),
            (TAB_GEAR_AZ_SIN, LEGS),
            (TAB_GEAR_K, 1),
            (TAB_GEAR_C, 1),
            (TAB_GEAR_MU, 1),
            (TAB_GEAR_V_EPS, 1),
            (TAB_GEAR_LEG_MAX, 1),
            (TAB_GEAR_DEPLOY_S, 1),
            (TAB_GEAR_STOW_S, 1),
            (TAB_GEAR_IMPACT_SPEED, 1),
            (TAB_GEAR_CONTACT_MAX_TICKS, 1),
            (TAB_GEAR_AERO_AREA, 1),
            (TAB_GEAR_AERO_XCP_SHIFT, 1),
            (TAB_CONTACT_NSUB, 1),
            (TAB_CONTACT_GATE_M, 1),
            (TAB_STAGE_GATE, 1),
            (TAB_FOOT_LEVER_M, 1),
            (TAB_OPAQUE_ZERO, 1),
        ];
        let mut used = [false; TAB_HEADER_LEN];
        for (s, n) in spans {
            assert!(s + n <= TAB_HEADER_LEN);
            for (i, u) in used.iter_mut().enumerate().skip(s).take(n) {
                assert!(!*u, "header slot {i} used twice");
                *u = true;
            }
        }
        assert_eq!(TAB_ATMO + ATMO_STRIDE * ATMO_LAYERS.len(), TAB_AERO);
    }
}

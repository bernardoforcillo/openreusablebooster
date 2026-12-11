//! Composition root: builds the FSW boot configuration from the vehicle and the
//! scenario, and generates the navigation handover state.

use fsw::config::{
    ClusterParams, FinParams, FswConfig, LateralLaw, MAX_AERO_POINTS, MAX_ENGINES,
    MAX_FIN_EFF_POINTS, MissionConfig, RcsParams, RcsThrusterParams, VehicleParams,
};
use fsw::math::{Quat, Vec3};
use msgs::{MAX_RCS_THRUSTERS, MissionProfile, NavInit, TimeNs};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use sim_core::scenario::{MissionProfileCfg, Scenario};
use sim_core::sim::Simulation;
use sim_models::env::earth::OMEGA_EARTH;
use sim_models::vehicle::{Aero, VehicleConfig};
use std::f64::consts::PI;

/// Seed ID of the navigation handover error.
pub const HANDOVER_SEED_ID: u64 = 0x4841_4E44_0000_0005;

/// Position error sigma per axis, m (Decision 3).
const SIGMA_POS_M: f64 = 3.0;
/// Velocity error sigma per axis, m/s.
const SIGMA_VEL_MPS: f64 = 0.3;
/// Attitude error sigma per axis, degrees.
const SIGMA_ATT_DEG: f64 = 0.5;
/// Fraction of the initial propellant used as its sigma.
const SIGMA_PROP_FRAC: f64 = 0.01;
/// Minimum propellant error sigma, kg.
const SIGMA_PROP_MIN_KG: f64 = 50.0;

/// Vehicle data known on board, taken from the simulator configuration.
///
/// `ca0[i]` is `|ca(mach_i, aoa = 180 deg)|` from the aero table (engine-first
/// descent). `cn_slope_180 = cn(M = 0, 165 deg) / (15 deg in rad)` and
/// `xcp_180_m = xcp(M = 0, 180 deg)`. The cluster mounts, the RCS thrusters
/// and the grid fins are mirrored with angles in radians. Fails if the Mach
/// grid has more than `MAX_AERO_POINTS` nodes, the aero table is invalid, the
/// cluster or the RCS exceed the FSW arrays or the fin effectiveness table
/// has more than `MAX_FIN_EFF_POINTS` nodes.
pub fn vehicle_params(v: &VehicleConfig) -> Result<VehicleParams, String> {
    let mach = &v.aero.mach;
    if mach.len() > MAX_AERO_POINTS {
        return Err(format!(
            "the aero mach grid has {} points, the FSW supports at most {MAX_AERO_POINTS}",
            mach.len()
        ));
    }
    let table = v.aero().map_err(|e| format!("invalid aero table: {e}"))?;
    let mut ca0_mach = [0.0; MAX_AERO_POINTS];
    let mut ca0 = [0.0; MAX_AERO_POINTS];
    for (i, m) in mach.iter().enumerate() {
        ca0_mach[i] = *m;
        ca0[i] = table.coeffs(*m, PI).ca.abs();
    }
    let slope_aoa = CN_SLOPE_AOA_DEG.to_radians();
    let cn_slope_180 = table.coeffs(0.0, slope_aoa).cn / (180.0 - CN_SLOPE_AOA_DEG).to_radians();
    let xcp_180_m = table.coeffs(0.0, PI).xcp;
    Ok(VehicleParams {
        dry_mass: v.mass.dry_mass,
        dry_cg_x: v.mass.dry_cg_x,
        dry_inertia_t: v.mass.dry_inertia[1],
        tank_radius: v.mass.tank_radius,
        tank_bottom_x: v.mass.tank_bottom_x,
        prop_density: v.mass.prop_density,
        thrust_vac: v.engine.thrust_vac,
        isp_vac: v.engine.isp_vac,
        exit_area: v.engine.exit_area,
        min_throttle: v.engine.min_throttle,
        max_throttle: v.engine.max_throttle,
        ignition_delay_s: v.engine.ignition_delay,
        throttle_tau_s: v.engine.throttle_tau,
        gimbal_max_rad: v.gimbal.max_angle_deg.to_radians(),
        gimbal_rate_rad_s: v.gimbal.max_rate_deg_s.to_radians(),
        ref_area: v.geometry.ref_area,
        ca0_mach,
        ca0,
        ca0_len: mach.len(),
        foot_offset_m: v.landing_gear.foot_below_nozzle_m,
        gear_drag_area_m2: v.landing_gear.aero_drag_area_m2,
        cluster: cluster_params(v)?,
        rcs: rcs_params(v)?,
        fins: fin_params(v)?,
        cn_slope_180,
        xcp_180_m,
    })
}

/// Angle of attack of the `cn` sample of `cn_slope_180`, deg (the last
/// table node before 180 deg).
const CN_SLOPE_AOA_DEG: f64 = 165.0;

/// Engine mounts of the simulator (`VehicleConfig::engine_mounts`): engine 0
/// on the axis, then the outer ring.
fn cluster_params(v: &VehicleConfig) -> Result<ClusterParams, String> {
    let mounts = v.engine_mounts();
    if mounts.len() > MAX_ENGINES {
        return Err(format!(
            "the cluster has {} engines, the FSW supports at most {MAX_ENGINES}",
            mounts.len()
        ));
    }
    let mut mount_yz = [[0.0; 2]; MAX_ENGINES];
    for (yz, m) in mount_yz.iter_mut().zip(&mounts) {
        *yz = [m.pos_b.y, m.pos_b.z];
    }
    Ok(ClusterParams {
        count: mounts.len(),
        mount_yz,
    })
}

fn rcs_params(v: &VehicleConfig) -> Result<Option<RcsParams>, String> {
    let Some(r) = &v.rcs else {
        return Ok(None);
    };
    if r.thrusters.len() > MAX_RCS_THRUSTERS {
        return Err(format!(
            "the RCS has {} thrusters, the FSW supports at most {MAX_RCS_THRUSTERS}",
            r.thrusters.len()
        ));
    }
    let mut thrusters = [RcsThrusterParams::NONE; MAX_RCS_THRUSTERS];
    for (p, t) in thrusters.iter_mut().zip(&r.thrusters) {
        *p = RcsThrusterParams {
            pos_b: t.pos_m,
            dir_b: t.dir,
            thrust_n: t.thrust_n,
        };
    }
    Ok(Some(RcsParams {
        thrusters,
        count: r.thrusters.len(),
        isp_s: r.isp_s,
        gas_kg: r.gas_mass_kg,
    }))
}

fn fin_params(v: &VehicleConfig) -> Result<Option<FinParams>, String> {
    let Some(g) = &v.grid_fins else {
        return Ok(None);
    };
    let n = g.eff_mach.len();
    if n > MAX_FIN_EFF_POINTS || g.eff.len() != n {
        return Err(format!(
            "the grid-fin effectiveness table has {n} points (eff {}), the FSW supports at most {MAX_FIN_EFF_POINTS}",
            g.eff.len()
        ));
    }
    let mut eff_mach = [0.0; MAX_FIN_EFF_POINTS];
    let mut eff = [0.0; MAX_FIN_EFF_POINTS];
    eff_mach[..n].copy_from_slice(&g.eff_mach);
    eff[..n].copy_from_slice(&g.eff);
    Ok(Some(FinParams {
        hinge_x_m: g.hinge_x_m,
        span_radius_m: g.span_radius_m,
        area_m2: g.area_m2,
        cn_delta_per_rad: g.cn_delta_per_rad,
        max_rad: g.max_deflection_deg.to_radians(),
        rate_rad_s: g.max_rate_deg_s.to_radians(),
        tau_s: g.tau_s,
        deploy_s: g.deploy_s,
        drag_area_m2: g.drag_area_m2,
        eff_mach,
        eff,
        eff_len: n,
    }))
}

/// Mission of the FSW from the scenario `[mission]`.
pub fn mission_config(s: &Scenario) -> MissionConfig {
    let m = &s.mission;
    MissionConfig {
        profile: match m.profile {
            MissionProfileCfg::Landing => MissionProfile::Landing,
            MissionProfileCfg::Rtls => MissionProfile::Rtls,
        },
        target_sea_en_m: m.target_sea_en_m,
        commit_alt_m: m.commit_alt_m,
    }
}

/// Navigation handover state: the true initial state (at t = 0 ECI = ECEF)
/// plus the Decision 3 errors, drawn from
/// `ChaCha8Rng::seed_from_u64(scenario.seed ^ HANDOVER_SEED_ID)` in a fixed
/// order: position (3), velocity (3), attitude rotation vector (3, applied as
/// `q_err * q`), propellant (1).
pub fn nav_init(sim: &Simulation) -> NavInit {
    let truth = sim.initial_state();
    let sc = sim.scenario();
    let omega = Vec3::new(0.0, 0.0, OMEGA_EARTH);
    let pos = Vec3::new(truth.pos_i.x, truth.pos_i.y, truth.pos_i.z);
    let vel_i = Vec3::new(truth.vel_i.x, truth.vel_i.y, truth.vel_i.z);
    let vel = vel_i - omega.cross(pos);
    let q = truth.att_ib;
    let q_true = Quat::from_array([q.w, q.i, q.j, q.k]);

    let sigma_prop = (SIGMA_PROP_FRAC * truth.prop_mass).max(SIGMA_PROP_MIN_KG);
    let sigma_att = SIGMA_ATT_DEG.to_radians();

    let mut rng = ChaCha8Rng::seed_from_u64(sc.seed ^ HANDOVER_SEED_ID);
    let mut draw = |sigma: f64| -> f64 {
        // Every sigma is finite and > 0 (the propellant one is at least 50 kg
        // and the scenario mass is validated), so `Normal::new` cannot fail;
        // the zero fallback only avoids a panic path.
        Normal::new(0.0, sigma)
            .map(|n| n.sample(&mut rng))
            .unwrap_or(0.0)
    };
    let dp = Vec3::new(draw(SIGMA_POS_M), draw(SIGMA_POS_M), draw(SIGMA_POS_M));
    let dv = Vec3::new(
        draw(SIGMA_VEL_MPS),
        draw(SIGMA_VEL_MPS),
        draw(SIGMA_VEL_MPS),
    );
    let da = Vec3::new(draw(sigma_att), draw(sigma_att), draw(sigma_att));
    let dm = draw(sigma_prop);

    let q_est = Quat::from_rotvec(da).mul(&q_true).normalized();
    NavInit {
        t: TimeNs(0),
        pos_ecef: (pos + dp).to_array(),
        vel_ecef: (vel + dv).to_array(),
        q_ecef_b: q_est.to_array(),
        prop_mass_kg: truth.prop_mass + dm,
        sigma_pos_m: SIGMA_POS_M,
        sigma_vel_mps: SIGMA_VEL_MPS,
        sigma_att_rad: sigma_att,
        sigma_prop_kg: sigma_prop,
    }
}

/// Complete FSW boot configuration: vehicle, pad, navigation handover and
/// mission. Fails if the RTLS profile is asked of a vehicle without
/// `[cluster]`, `[rcs]` or `[grid_fins]`, or if the result does not pass
/// `FswConfig::validate` (the FSW relies on ordered, finite bounds and never
/// checks them itself).
pub fn fsw_config(
    v: &VehicleConfig,
    sim: &Simulation,
    lateral: LateralLaw,
) -> Result<FswConfig, String> {
    let sc = sim.scenario();
    let mission = mission_config(sc);
    if mission.profile == MissionProfile::Rtls
        && (v.cluster.is_none() || v.rcs.is_none() || v.grid_fins.is_none())
    {
        return Err("rtls profile needs [cluster], [rcs] and [grid_fins] in the vehicle".into());
    }
    let cfg = FswConfig {
        vehicle: vehicle_params(v)?,
        pad_lat_rad: sc.pad_lat_deg.to_radians(),
        pad_lon_rad: sc.pad_lon_deg.to_radians(),
        init: nav_init(sim),
        lateral,
        mission,
    };
    cfg.validate()
        .map_err(|e| format!("invalid FSW configuration: {e}"))?;
    Ok(cfg)
}

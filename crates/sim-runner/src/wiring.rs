//! Composition root: builds the FSW boot configuration from the vehicle and the
//! scenario, and generates the navigation handover state.

use fsw::config::{FswConfig, LateralLaw, MAX_AERO_POINTS, VehicleParams};
use fsw::math::{Quat, Vec3};
use msgs::{NavInit, TimeNs};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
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
/// descent). Fails if the Mach grid has more than `MAX_AERO_POINTS` nodes or
/// the aero table is invalid.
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
        // The simulator still ends the run at the nozzle exit plane; Task 6
        // sets the [landing_gear] foot offset together with the contact
        // physics.
        foot_offset_m: 0.0,
    })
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

/// Complete FSW boot configuration: vehicle, pad and navigation handover.
/// Fails if the result does not pass `FswConfig::validate` (the FSW relies
/// on ordered, finite bounds and never checks them itself).
pub fn fsw_config(
    v: &VehicleConfig,
    sim: &Simulation,
    lateral: LateralLaw,
) -> Result<FswConfig, String> {
    let sc = sim.scenario();
    let cfg = FswConfig {
        vehicle: vehicle_params(v)?,
        pad_lat_rad: sc.pad_lat_deg.to_radians(),
        pad_lon_rad: sc.pad_lon_deg.to_radians(),
        init: nav_init(sim),
        lateral,
    };
    cfg.validate()
        .map_err(|e| format!("invalid FSW configuration: {e}"))?;
    Ok(cfg)
}

//! The device task spec of a task: the plain-data description that
//! `orb-lab-gpu`'s device task module (`task.wgsl`) interprets, built with
//! the same expressions, and so the same f32 values, as the host managers
//! (`action.rs`, `obs.rs`, `reward.rs`, `termination.rs`).

use crate::LabError;
use crate::config::{ObsTerm, RewardTermConfig, TaskConfig};
use crate::reward::RewardVehicle;
use orb_lab_gpu::BatchConfig;
use orb_lab_gpu::layout;
use orb_lab_gpu::task::{
    ActionSpec, DeviceTaskSpec, ObsSlotSpec, ObsSource, ObsSpec, RewardSpec, RewardTermSpec,
    TermSpec,
};

/// The source of an observation term: the raw obs column of the host's
/// `build_frame`, the previous action, or the time since contact.
fn source(t: ObsTerm) -> ObsSource {
    let raw = |column: u32| ObsSource::Raw { column };
    match t {
        ObsTerm::Pos => raw(layout::OBS_POS),
        ObsTerm::Vel => raw(layout::OBS_VEL),
        ObsTerm::Quat => raw(layout::OBS_Q),
        ObsTerm::Omega => raw(layout::OBS_OMEGA),
        ObsTerm::SpecForce => raw(layout::OBS_SPEC_FORCE),
        ObsTerm::Prop => raw(layout::OBS_PROP),
        ObsTerm::Throttle => raw(layout::OBS_THROTTLE),
        ObsTerm::Gimbal => raw(layout::OBS_GIMBAL),
        ObsTerm::GearPos => raw(layout::OBS_GEAR_POS),
        ObsTerm::FootAlt => raw(layout::OBS_FOOT_ALT),
        ObsTerm::Alt => raw(layout::OBS_ALT),
        ObsTerm::Tilt => raw(layout::OBS_TILT),
        ObsTerm::LegLoad => raw(layout::OBS_LEG_LOAD),
        ObsTerm::ContactCount => raw(layout::OBS_CONTACT_COUNT),
        ObsTerm::Time => raw(layout::OBS_T),
        ObsTerm::PrevAction => ObsSource::PrevAction,
        ObsTerm::TimeSinceContact => ObsSource::TimeSinceContact,
    }
}

fn reward_term(t: &RewardTermConfig) -> RewardTermSpec {
    match *t {
        RewardTermConfig::Progress {
            weight,
            offset_scale_m,
            vel_scale_mps,
            a_ref_frac,
            v_td_mps,
            v_max_mps,
        } => RewardTermSpec::Progress {
            weight,
            offset_scale_m,
            vel_scale_mps,
            a_ref_frac,
            v_td_mps,
            v_max_mps,
        },
        RewardTermConfig::Fuel { weight } => RewardTermSpec::Fuel { weight },
        RewardTermConfig::Attitude { weight } => RewardTermSpec::Attitude { weight },
        RewardTermConfig::AngRate { weight } => RewardTermSpec::AngRate { weight },
        RewardTermConfig::ActionRate { weight } => RewardTermSpec::ActionRate { weight },
        RewardTermConfig::Invalid { weight } => RewardTermSpec::Invalid { weight },
        RewardTermConfig::Touchdown {
            weight,
            vz_mps,
            vh_mps,
            tilt_deg,
            rate_deg_s,
            offset_m,
        } => RewardTermSpec::Touchdown {
            weight,
            vz_mps,
            vh_mps,
            tilt_deg,
            rate_deg_s,
            offset_m,
        },
        RewardTermConfig::Landed {
            weight,
            prop_bonus,
            prop_ref_kg,
        } => RewardTermSpec::Landed {
            weight,
            prop_bonus,
            prop_ref_kg,
        },
        RewardTermConfig::Crash {
            weight,
            speed_coeff,
        } => RewardTermSpec::Crash {
            weight,
            speed_coeff,
        },
        RewardTermConfig::SettleTimeout { weight } => RewardTermSpec::SettleTimeout { weight },
    }
}

/// The device task spec of `task` on the simulator configured by `bc` (the
/// `BatchConfig` the `VecEnv` builds its simulator from). Every value is
/// the host managers' own expression, so the device sees the same f32s;
/// the f64 termination thresholds are passed as they are (the encoding
/// rounds them, Piano 5b-perf Decision 11). Fails when the spec breaks a
/// device limit (e.g. a frame ring above `MAX_RING_WORDS`).
pub fn device_spec(task: &TaskConfig, bc: &BatchConfig) -> Result<DeviceTaskSpec, LabError> {
    let o = &task.observations;
    let obs = ObsSpec {
        slots: o
            .terms
            .iter()
            .map(|t| ObsSlotSpec {
                source: source(t.name),
                len: t.name.width() as u32,
                scale: t.scale,
            })
            .collect(),
        clip: o.clip,
        history: o.history,
        latency_max: o.latency_max_steps,
    };
    // `ActionManager::new`: `gimbal_scale · max_gimbal_rad`.
    let max_gimbal_rad = bc.vehicle.gimbal.max_angle_deg.to_radians() as f32;
    let action = ActionSpec {
        engine_cutoff: task.actions.engine_cutoff,
        gimbal_rad: task.actions.gimbal_scale * max_gimbal_rad,
    };
    // `RewardSet::new(&task.rewards, task.policy_dt() as f32, ..)`.
    let veh = RewardVehicle::from_env_params(&bc.nominal);
    let reward = RewardSpec {
        gamma: task.rewards.gamma,
        dt: task.policy_dt() as f32,
        mdot_max_kg_s: veh.mdot_max_kg_s,
        thrust_vac_n: veh.thrust_vac_n,
        dry_mass_kg: veh.dry_mass_kg,
        terms: task.rewards.terms.iter().map(reward_term).collect(),
    };
    let c = &task.terminations;
    let term = TermSpec {
        max_steps: task.max_episode_steps(),
        oob_offset_m: c.oob_offset_m,
        oob_alt_margin_m: c.oob_alt_margin_m,
        oob_climb_mps: c.oob_climb_mps,
        // `landed_verdict`: the host's own f32.
        landed_max_tilt_rad: c.landed_max_tilt_deg.to_radians() as f32,
        landed_max_offset_m: c.landed_max_offset_m,
    };
    let spec = DeviceTaskSpec {
        obs,
        action,
        reward,
        term,
    };
    spec.validate()?;
    Ok(spec)
}

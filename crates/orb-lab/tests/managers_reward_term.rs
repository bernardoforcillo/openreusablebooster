use orb_lab::config::{RewardTermConfig, TaskConfig};
use orb_lab::reward::{
    ProgressParams, RewardEnvState, RewardInput, RewardSet, RewardVehicle, potential,
    reset_reward_state, reward_env,
};
use orb_lab::termination::{EndReason, Outcome, TermEnvState, evaluate};
use orb_lab_gpu::layout;
use sim_models::env::earth::geometric_to_geopotential;
use sim_models::env::{Atmosphere, UsStd1976};
use sim_models::vehicle::{Aero, VehicleConfig};
use std::f64::consts::PI;

// The layout constants are u32; the tests index slices with them.
const OBS_DIM: usize = layout::OBS_DIM as usize;
const OBS_FLAGS: usize = layout::OBS_FLAGS as usize;
const OBS_INVALID: usize = layout::OBS_INVALID as usize;
const SIG_DIM: usize = layout::SIG_DIM as usize;
const SIG_POS: usize = layout::SIG_POS as usize;
const SIG_VEL: usize = layout::SIG_VEL as usize;
const SIG_TILT: usize = layout::SIG_TILT as usize;
const SIG_RATE_T: usize = layout::SIG_RATE_T as usize;
const SIG_ALT: usize = layout::SIG_ALT as usize;
const SIG_FOOT_ALT: usize = layout::SIG_FOOT_ALT as usize;
const SIG_FOOT_OFFSET: usize = layout::SIG_FOOT_OFFSET as usize;
const SIG_PROP: usize = layout::SIG_PROP as usize;
const SIG_MDOT: usize = layout::SIG_MDOT as usize;
const SIG_END_REASON: usize = layout::SIG_END_REASON as usize;
const SIG_END_T: usize = layout::SIG_END_T as usize;
const SIG_FIRST_CONTACT_T: usize = layout::SIG_FIRST_CONTACT_T as usize;
const SIG_TD_VZ: usize = layout::SIG_TD_VZ as usize;
const SIG_TD_PROP: usize = layout::SIG_TD_PROP as usize;

const G0: f64 = 9.80665;
const ALT0: f32 = 5000.0;

fn task() -> TaskConfig {
    TaskConfig::builtin("Landing-v0").unwrap()
}

fn vehicle() -> VehicleConfig {
    task().batch_config().unwrap().vehicle
}

fn reward_vehicle() -> RewardVehicle {
    RewardVehicle::from_env_params(&task().batch_config().unwrap().nominal)
}

fn reward_set(dt: f32) -> RewardSet {
    RewardSet::new(&task().rewards, dt, reward_vehicle())
}

fn progress_params() -> ProgressParams {
    let t = task();
    let veh = reward_vehicle();
    t.rewards
        .terms
        .iter()
        .find_map(|t| ProgressParams::from_term(t, &veh))
        .unwrap()
}

/// A running mid-air row pair: no flags, no end reason, no contact.
fn rows() -> (Vec<f32>, Vec<f32>) {
    let obs = vec![0.0; OBS_DIM];
    let mut sig = vec![0.0; SIG_DIM];
    sig[SIG_ALT] = 1000.0;
    sig[SIG_FOOT_ALT] = 980.0;
    sig[SIG_VEL + 2] = -100.0;
    sig[SIG_PROP] = 3000.0;
    sig[SIG_END_T] = -1.0;
    sig[SIG_FIRST_CONTACT_T] = -1.0;
    (obs, sig)
}

fn outcome_of(obs: &[f32], sig: &[f32], steps: u32) -> Outcome {
    let t = task();
    let st = TermEnvState {
        alt0_m: ALT0,
        steps,
    };
    evaluate(&t.terminations, t.max_episode_steps(), &st, obs, sig)
}

fn term_index(set: &RewardSet, name: &str) -> usize {
    set.names().iter().position(|n| *n == name).unwrap()
}

/// Runs one reward step and returns the weighted terms and their sum.
fn step_reward(
    set: &RewardSet,
    st: &mut RewardEnvState,
    obs: &[f32],
    sig: &[f32],
    outcome: Outcome,
) -> (Vec<f32>, f32) {
    let zeros = [0.0f32; 4];
    let mut terms = vec![0.0; set.n_terms()];
    let sum = reward_env(
        set,
        st,
        &RewardInput {
            obs,
            sig,
            action: &zeros,
            prev_action: &zeros,
            outcome,
        },
        &mut terms,
    );
    (terms, sum)
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

#[test]
fn codes_match_sim_core() {
    use sim_core::sim::EndReason as SimEnd;
    let all = [
        SimEnd::Timeout,
        SimEnd::Settled,
        SimEnd::TippedOver,
        SimEnd::LegFailure,
        SimEnd::StructuralImpact,
        SimEnd::SettleTimeout,
    ];
    for r in all {
        let code = u8::try_from(r.code()).unwrap();
        let ours = EndReason::from_code(code).unwrap();
        assert_eq!(ours.name(), format!("{r:?}"));
        assert_eq!(ours.code(), code);
    }
    for (i, r) in EndReason::ALL.iter().enumerate() {
        assert_eq!(usize::from(r.code()), i);
        assert_eq!(EndReason::from_code(r.code()), Some(*r));
        assert_eq!(r.is_truncation(), *r == EndReason::Timeout, "{r:?}");
        let crash = matches!(r.code(), 3 | 4 | 5 | 7 | 8);
        assert_eq!(r.is_crash(), crash, "{r:?}");
    }
    assert_eq!(EndReason::from_code(9), None);
}

#[test]
fn priority_order() {
    let max = task().max_episode_steps();
    let (mut obs, mut sig) = rows();
    obs[OBS_FLAGS] = layout::FLAG_NONFINITE as f32;
    sig[SIG_END_REASON] = 5.0;
    sig[SIG_POS] = 5000.0;
    assert_eq!(outcome_of(&obs, &sig, max).reason, EndReason::NonFinite);
    obs[OBS_FLAGS] = 0.0;
    assert_eq!(
        outcome_of(&obs, &sig, max).reason,
        EndReason::StructuralImpact
    );
    sig[SIG_END_REASON] = 0.0;
    assert_eq!(outcome_of(&obs, &sig, max).reason, EndReason::OutOfBounds);
    sig[SIG_POS] = 0.0;
    assert_eq!(outcome_of(&obs, &sig, max).reason, EndReason::Timeout);
    assert_eq!(outcome_of(&obs, &sig, max - 1).reason, EndReason::Running);
}

#[test]
fn out_of_bounds_rules() {
    let (obs, base) = rows();
    let case = |f: &dyn Fn(&mut Vec<f32>)| {
        let mut s = base.clone();
        f(&mut s);
        outcome_of(&obs, &s, 1).reason
    };
    assert_eq!(case(&|s| s[SIG_POS] = 3000.1), EndReason::OutOfBounds);
    assert_eq!(case(&|s| s[SIG_POS + 1] = -3000.1), EndReason::OutOfBounds);
    assert_eq!(
        case(&|s| s[SIG_ALT] = ALT0 + 1000.1),
        EndReason::OutOfBounds
    );
    assert_eq!(case(&|s| s[SIG_VEL + 2] = 50.1), EndReason::OutOfBounds);
    assert_eq!(case(&|s| s[SIG_POS] = 2999.9), EndReason::Running);
    assert_eq!(case(&|s| s[SIG_ALT] = ALT0 + 999.9), EndReason::Running);
    assert_eq!(case(&|s| s[SIG_VEL + 2] = 49.9), EndReason::Running);
    assert_eq!(EndReason::OutOfBounds.code(), 7);
}

#[test]
fn landed_requires_the_m1_verdict() {
    let (obs, mut sig) = rows();
    sig[SIG_END_REASON] = 2.0;
    sig[SIG_TILT] = 9.9f64.to_radians() as f32;
    sig[SIG_FOOT_OFFSET] = 10.0;
    sig[SIG_TD_PROP] = 1.0;
    let o = outcome_of(&obs, &sig, 10);
    assert_eq!(o.reason, EndReason::Settled);
    assert!(o.landed);

    let mut s = sig.clone();
    s[SIG_TILT] = 10.0f64.to_radians() as f32;
    let o = outcome_of(&obs, &s, 10);
    assert_eq!(o.reason, EndReason::Settled);
    assert!(!o.landed, "tilt 10.0 deg");

    let mut o_flags = obs.clone();
    o_flags[OBS_FLAGS] = (layout::FLAG_LEG_FAILED_0 << 2) as f32;
    let o = outcome_of(&o_flags, &sig, 10);
    assert_eq!(o.reason, EndReason::Settled);
    assert!(!o.landed, "leg failed");

    let mut s = sig.clone();
    s[SIG_FOOT_OFFSET] = 10.01;
    assert!(!outcome_of(&obs, &s, 10).landed, "foot offset 10.01");

    let mut s = sig.clone();
    s[SIG_TD_PROP] = 0.0;
    assert!(!outcome_of(&obs, &s, 10).landed, "td_prop 0");

    // Only Settled can be landed.
    let mut s = sig.clone();
    s[SIG_END_REASON] = 6.0;
    let o = outcome_of(&obs, &s, 10);
    assert_eq!(o.reason, EndReason::SettleTimeout);
    assert!(!o.landed);
}

#[test]
fn potential_and_progress() {
    let p = progress_params();
    let (obs, mut sig) = rows();
    sig[SIG_FOOT_ALT] = 0.0;
    sig[SIG_VEL + 2] = -1.5;
    assert_eq!(potential(&p, &sig), 0.0);
    sig[SIG_POS] = 100.0;
    assert!(close(potential(&p, &sig), -1.0, 1e-6));

    let set = reward_set(0.02);
    let k = term_index(&set, "progress");
    sig[SIG_POS] = 50.0;
    assert!(close(potential(&p, &sig), -0.5, 1e-6));
    let mut st = RewardEnvState {
        phi_prev: -1.0,
        touchdown_paid: false,
        invalid_prev: 0.0,
    };
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert!(close(terms[k], 0.505, 1e-6), "{}", terms[k]);
    assert!(close(st.phi_prev, -0.5, 1e-6));

    let veh = reward_vehicle();
    for prop in [0.0f32, 5830.0] {
        let want = 0.7 * (veh.thrust_vac_n / (veh.dry_mass_kg + prop) - G0 as f32);
        assert!(close(p.a_ref(prop), want, 1e-6), "{prop}");
    }

    // reset_reward_state starts from the potential of the reset row.
    let mut o = obs.clone();
    o[OBS_INVALID] = 3.0;
    let st = reset_reward_state(&set, &o, &sig);
    assert_eq!(st.phi_prev, potential(&p, &sig));
    assert!(!st.touchdown_paid);
    assert_eq!(st.invalid_prev, 3.0);
}

/// Result of one reference-profile descent.
#[derive(Debug)]
struct Profile {
    prop_end: f64,
    burn_s: f64,
    over_one_s: f64,
    min_thr: f64,
    ign_h: f64,
    end_h: f64,
    end_vz: f64,
    /// Largest |vz - (-vz_ref)| once lit.
    max_dev: f64,
}

/// Vertical point-mass descent that follows the progress reference
/// (Decision 13): engine off until `|vz|` reaches the braking curve
/// `v_td + sqrt(2·a_ref·h)`, then the throttle that tracks `vz_ref(h, prop)` (a dead-beat law: the net
/// acceleration that puts the next tick on the reference, drag included),
/// clamped to `[min_throttle, 1]` (ignition delay and throttle lag ignored).
/// It stops only at the pad (`h <= 0`), so the touchdown speed is a measurement. `alt_m` is the CG altitude, as in the
/// envelope; the reference uses the foot altitude of a vertical vehicle with
/// the gear deployed (`cg_x(prop) + foot_below_nozzle_m` below the CG).
///
/// Ignition uses the uncapped curve: the `v_max` cap of `vz_ref` bounds the
/// target speed but asks for no braking. With the capped `vz_ref`, the worst
/// corner (350 m/s = `v_max`) would light on tick 0 at 6000 m and brake
/// against the drag that already slows it, which runs it dry at 0.7.
fn fly_reference(
    v: &VehicleConfig,
    p: &ProgressParams,
    alt_m: f64,
    vd: f64,
    prop0: f64,
) -> Profile {
    const DT: f64 = 1.0e-3;
    let aero = v.aero().unwrap();
    let mass = v.mass_model();
    let e = &v.engine;
    let mdot_max = e.thrust_vac / (e.isp_vac * G0);
    let v_td = f64::from(p.v_td_mps);
    let (mut h_cg, mut vz, mut prop) = (alt_m, -vd, prop0);
    let mut lit = false;
    let mut r = Profile {
        prop_end: 0.0,
        burn_s: 0.0,
        over_one_s: 0.0,
        min_thr: f64::INFINITY,
        ign_h: f64::NAN,
        end_h: 0.0,
        end_vz: 0.0,
        max_dev: 0.0,
    };
    for _ in 0..10_000_000u64 {
        let h = h_cg - mass.properties(prop.max(0.0)).cg_x - v.landing_gear.foot_below_nozzle_m;
        if h <= 0.0 {
            r.end_h = h;
            break;
        }
        let m = v.mass.dry_mass + prop.max(0.0);
        let a_ref = f64::from(p.a_ref(prop as f32));
        let braking_curve = v_td + (2.0 * a_ref * h).sqrt();
        let atm = UsStd1976.sample(geometric_to_geopotential(h_cg));
        let speed = vz.abs();
        let ca = aero.coeffs(speed / atm.speed_of_sound, PI).ca.abs();
        let drag = ca * 0.5 * atm.density * speed * speed * v.geometry.ref_area;
        if !lit && speed >= braking_curve {
            lit = true;
            r.ign_h = h;
        }
        let mut thrust = 0.0;
        if lit {
            // Dead-beat tracker: the net acceleration that puts the next tick on
            // the reference speed, drag included.
            let vz_target =
                -f64::from(p.vz_ref((h + vz * DT).max(0.0) as f32, prop.max(0.0) as f32));
            r.max_dev = r.max_dev.max((vz - vz_target).abs());
            let a_net = (vz_target - vz) / DT;
            let needed = m * (G0 + a_net) + vz.signum() * drag;
            let thr_req = (needed + atm.pressure * e.exit_area) / e.thrust_vac;
            r.min_thr = r.min_thr.min(thr_req);
            if thr_req > 1.0 {
                r.over_one_s += DT;
            }
            if prop > 0.0 {
                let thr = thr_req.clamp(e.min_throttle, 1.0);
                thrust = thr * e.thrust_vac - atm.pressure * e.exit_area;
                prop -= thr * mdot_max * DT;
            }
            r.burn_s += DT;
        }
        // Drag opposes the (vertical) velocity.
        let a = -G0 + (thrust - vz.signum() * drag) / m;
        vz += a * DT;
        h_cg += vz * DT;
    }
    r.prop_end = prop;
    r.end_vz = vz;
    r
}

#[test]
fn reference_profile_is_flyable() {
    let t = task();
    let v = vehicle();
    let p = progress_params();
    let env = &t.events.envelope;
    let a_ref_frac = match &t.rewards.terms[0] {
        RewardTermConfig::Progress { a_ref_frac, .. } => *a_ref_frac,
        other => panic!("first term is {other:?}"),
    };
    let corners = [
        (
            "worst corner",
            env.alt_m[1],
            env.descent_mps[1],
            env.prop_kg[0],
        ),
        (
            "midpoint",
            0.5 * (env.alt_m[0] + env.alt_m[1]),
            0.5 * (env.descent_mps[0] + env.descent_mps[1]),
            0.5 * (env.prop_kg[0] + env.prop_kg[1]),
        ),
    ];
    assert_eq!(
        (corners[0].1, corners[0].2, corners[0].3),
        (6000.0, 350.0, 3610.0)
    );
    assert_eq!(
        (corners[1].1, corners[1].2, corners[1].3),
        (4500.0, 275.0, 4720.0)
    );
    for (name, alt, vd, prop0) in corners {
        let r = fly_reference(&v, &p, alt, vd, prop0);
        println!(
            "reference profile ({name}, a_ref_frac {a_ref_frac}): from {alt} m, {vd} m/s, \
             {prop0} kg: propellant used {:.0} kg, left {:.0} kg, burn {:.2} s, ignition at \
             foot altitude {:.0} m, min throttle asked {:.3}, throttle > 1 for {:.3} s, \
             end at h {:.2} m, vz {:.2} m/s, max off reference {:.2} m/s",
            prop0 - r.prop_end,
            r.prop_end,
            r.burn_s,
            r.ign_h,
            r.min_thr,
            r.over_one_s,
            r.end_h,
            r.end_vz,
            r.max_dev
        );
        assert!(r.prop_end > 0.0, "{name}: {r:?}");
        assert!(r.over_one_s < 0.5, "{name}: {r:?}");
        assert!(r.burn_s > 0.0, "{name}: {r:?}");
        assert!(
            r.over_one_s > 0.0,
            "{name}: tracking must ask for > 1 sometimes: {r:?}"
        );
        assert!(r.max_dev < 2.0, "{name}: {r:?}");
        assert!(r.end_h.abs() < 0.5 && r.end_vz.abs() < 5.0, "{name}: {r:?}");
    }
}

#[test]
fn fuel_attitude_rate_terms_scale_with_dt() {
    let set = reward_set(0.02);
    let veh = reward_vehicle();
    let (obs, mut sig) = rows();
    sig[SIG_MDOT] = veh.mdot_max_kg_s;
    sig[SIG_TILT] = 0.1;
    sig[SIG_RATE_T] = 0.2;
    let mut st = reset_reward_state(&set, &obs, &sig);
    let (terms, sum) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    let fuel = terms[term_index(&set, "fuel")];
    let att = terms[term_index(&set, "attitude")];
    let rate = terms[term_index(&set, "ang_rate")];
    assert!(close(fuel, -0.006, 1e-6), "{fuel}");
    assert!((att - -1.0e-4).abs() < 1e-9, "{att}");
    assert!((rate - -8.0e-5).abs() < 1e-9, "{rate}");
    assert!(close(sum, terms.iter().sum(), 1e-6));

    // Action rate: -sum((a - a_prev)^2) dt.
    let k = term_index(&set, "action_rate");
    let mut terms = vec![0.0; set.n_terms()];
    reward_env(
        &set,
        &mut st,
        &RewardInput {
            obs: &obs,
            sig: &sig,
            action: &[1.0, 0.5, 0.0, -1.0],
            prev_action: &[0.0, 0.5, 0.5, -1.0],
            outcome: Outcome::RUNNING,
        },
        &mut terms,
    );
    assert!(
        (terms[k] - -0.01 * 1.25 * 0.02).abs() < 1e-9,
        "{}",
        terms[k]
    );
}

#[test]
fn touchdown_paid_once() {
    let set = reward_set(0.02);
    let k = term_index(&set, "touchdown");
    let (obs, mut sig) = rows();
    let mut st = reset_reward_state(&set, &obs, &sig);
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0, "no contact yet");
    assert!(!st.touchdown_paid);

    sig[SIG_FIRST_CONTACT_T] = 12.345;
    sig[SIG_TD_VZ] = -1.5;
    sig[SIG_TD_PROP] = 100.0;
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert!(close(terms[k], 5.0, 1e-6), "{}", terms[k]);
    assert!(st.touchdown_paid);
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0, "paid once");

    let mut s = sig.clone();
    s[SIG_TD_VZ] = -3.0;
    let mut st = reset_reward_state(&set, &obs, &rows().1);
    let (terms, _) = step_reward(&set, &mut st, &obs, &s, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0, "td_vz 3.0");

    let mut s = sig.clone();
    s[SIG_TD_VZ] = -4.0;
    let mut st = reset_reward_state(&set, &obs, &rows().1);
    let (terms, _) = step_reward(&set, &mut st, &obs, &s, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0, "td_vz 4.0");

    let mut s = sig.clone();
    s[SIG_TD_PROP] = 0.0;
    let mut st = reset_reward_state(&set, &obs, &rows().1);
    let (terms, _) = step_reward(&set, &mut st, &obs, &s, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0, "td_prop 0");
}

#[test]
fn crash_and_timeout_terminals() {
    let set = reward_set(0.02);
    let crash = term_index(&set, "crash");
    let landed = term_index(&set, "landed");
    let settle = term_index(&set, "settle_timeout");
    let (obs, mut sig) = rows();
    sig[SIG_VEL + 2] = -20.0;
    let run = |reason: EndReason, landed: bool, sig: &[f32]| {
        let mut st = reset_reward_state(&set, &obs, sig);
        step_reward(&set, &mut st, &obs, sig, Outcome { reason, landed }).0
    };

    let t = run(EndReason::TippedOver, false, &sig);
    assert!(close(t[crash], -100.0, 1e-6), "{}", t[crash]);
    assert_eq!((t[landed], t[settle]), (0.0, 0.0));

    let t = run(EndReason::SettleTimeout, false, &sig);
    assert!(close(t[settle], -10.0, 1e-6), "{}", t[settle]);
    assert_eq!((t[landed], t[crash]), (0.0, 0.0));

    sig[SIG_PROP] = 1500.0;
    let t = run(EndReason::Settled, true, &sig);
    assert!(close(t[landed], 62.5, 1e-6), "{}", t[landed]);
    assert_eq!((t[crash], t[settle]), (0.0, 0.0));

    // Settled without the verdict pays nothing terminal.
    let t = run(EndReason::Settled, false, &sig);
    assert_eq!((t[landed], t[crash], t[settle]), (0.0, 0.0, 0.0));

    let t = run(EndReason::Timeout, false, &sig);
    assert_eq!((t[landed], t[crash], t[settle]), (0.0, 0.0, 0.0));
}

#[test]
fn invalid_term_counts_new_invalid_slots() {
    let set = reward_set(0.02);
    let k = term_index(&set, "invalid");
    let (mut obs, sig) = rows();
    let mut st = reset_reward_state(&set, &obs, &sig);
    st.invalid_prev = 2.0;
    obs[OBS_INVALID] = 5.0;
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert!(close(terms[k], -0.3, 1e-6), "{}", terms[k]);
    assert_eq!(st.invalid_prev, 5.0);
    let (terms, _) = step_reward(&set, &mut st, &obs, &sig, Outcome::RUNNING);
    assert_eq!(terms[k], 0.0);
}

#[test]
fn nonfinite_signals_give_code_8_and_finite_reward() {
    let set = reward_set(0.02);
    let (obs, good) = rows();
    let mut st = reset_reward_state(&set, &obs, &good);
    let phi_before = st.phi_prev;
    assert!(phi_before < 0.0);
    let mut sig = good.clone();
    sig[SIG_POS] = f32::NAN;
    sig[SIG_VEL + 2] = f32::NAN;
    let o = outcome_of(&obs, &sig, 10);
    assert_eq!(o.reason, EndReason::NonFinite);
    assert_eq!(o.reason.code(), 8);
    assert!(!o.landed);
    let (terms, sum) = step_reward(&set, &mut st, &obs, &sig, o);
    assert!(terms.iter().all(|v| v.is_finite()), "{terms:?}");
    assert!(sum.is_finite());
    let crash = terms[term_index(&set, "crash")];
    assert!(close(crash, -50.0, 1e-6), "{crash}");
    assert!(st.phi_prev.is_finite());
    assert_eq!(terms[term_index(&set, "progress")], 0.0);
    assert_eq!(
        st.phi_prev, phi_before,
        "phi_prev kept on a non-finite step"
    );

    // Infinities too.
    sig[SIG_POS] = f32::INFINITY;
    sig[SIG_VEL + 2] = f32::NEG_INFINITY;
    assert_eq!(outcome_of(&obs, &sig, 10).reason, EndReason::NonFinite);
    let (terms, sum) = step_reward(&set, &mut st, &obs, &sig, o);
    assert!(
        terms.iter().all(|v| v.is_finite()) && sum.is_finite(),
        "{terms:?}"
    );
}

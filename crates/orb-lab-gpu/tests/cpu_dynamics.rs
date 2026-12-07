//! CPU single-env physics tick (Task 8): the f64 pad-ENU reference the GPU
//! step kernel mirrors, validated against an ECI integration and against
//! `sim_core::Simulation` in flight and in contact.

mod common;

use common::{ReplayFsw, gear_down_action, open_loop_action};
use nalgebra::{Quaternion, Rotation3, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::actuators::mass_props;
use orb_lab_gpu::cpu::contact::{foot_altitudes, lowest_intact_foot_alt, point_kinematics};
use orb_lab_gpu::cpu::dynamics::{
    CpuEnv, CpuModel, StageConst, apply_actions, body_state, rel_roll_rate, stage_derivative,
    substep,
};
use orb_lab_gpu::cpu::env::{frame_accel, gravity_enu};
use orb_lab_gpu::layout::{
    FLAG_ANY_LEG_FAILED, FLAG_CONTACT, FLAG_NONFINITE, FLAG_PROP_EXHAUSTED, FLAG_STRUCTURAL,
    FLAG_UNLOCKED_TOUCH,
};
use orb_lab_gpu::{EnvInit, EnvParams, EnvState, InitialCondition};
use sim_core::contact::{contact_substeps, friction_roll_lambda_max};
use sim_core::sim::thrust_loads;
use sim_core::{EndReason, Loads, RigidBodyState, Simulation, derivatives, rk4_step};
use sim_models::env::earth::OMEGA_EARTH;
use sim_models::env::{Gravity, PointMassJ2};

const SAFE: [f32; 5] = [0.0; 5];

fn ic(alt_m: f64) -> InitialCondition {
    InitialCondition {
        alt_m,
        offset_en_m: [0.0, 0.0],
        vel_enu_mps: [0.0, 0.0, 0.0],
        tilt_deg: 0.0,
        tilt_azimuth_deg: 0.0,
        omega_b: [0.0, 0.0, 0.0],
        prop_mass_kg: 500.0,
        gear_pos: 0.0,
    }
}

fn make_env(m: &CpuModel, ic: InitialCondition, params: EnvParams) -> CpuEnv {
    CpuEnv::from_init(
        m,
        &EnvInit {
            ic,
            params,
            seed: 7,
        },
        1,
    )
}

fn run(m: &CpuModel, env: &mut CpuEnv, ticks: u32) {
    for _ in 0..ticks {
        substep(m, env);
    }
}

fn v3(a: [f64; 3]) -> Vector3<f64> {
    Vector3::from(a)
}

fn quat(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
}

/// Effective weight `m·|g(p) + frame_accel(p, 0)|` at the CG position `p`.
fn weight(m: &CpuModel, params: &EnvParams, prop: f64, p: &Vector3<f64>) -> f64 {
    let mass = mass_props(&m.cfg.vehicle, params, prop).mass;
    mass * (gravity_enu(&m.pad, p) + frame_accel(&m.pad, p, &Vector3::zeros())).norm()
}

/// Distance from the CG down to the deployed feet, body x.
fn cg_to_feet(m: &CpuModel, params: &EnvParams, prop: f64) -> f64 {
    let cg_x = mass_props(&m.cfg.vehicle, params, prop).cg_x;
    cg_x - m.contact.gear.foot_body(0, 1.0).x
}

/// Upright on locked legs with the feet `feet_alt` above the ground.
fn on_legs(m: &CpuModel, params: &EnvParams, prop: f64, feet_alt: f64) -> InitialCondition {
    InitialCondition {
        prop_mass_kg: prop,
        gear_pos: 1.0,
        ..ic(cg_to_feet(m, params, prop) + feet_alt)
    }
}

/// Static deflection of each leg, `W/(4k)`.
fn static_deflection(m: &CpuModel, params: &EnvParams, prop: f64) -> f64 {
    let alt = cg_to_feet(m, params, prop);
    let w = weight(m, params, prop, &Vector3::new(0.0, 0.0, alt));
    w / (4.0 * m.cfg.vehicle.landing_gear.stiffness_n_per_m)
}

fn speed(env: &CpuEnv) -> f64 {
    env.kin.vel.norm()
}

fn horizontal_speed(m: &CpuModel, env: &CpuEnv) -> f64 {
    let up = m.pad.local_up(&env.kin.pos);
    let v = env.kin.vel;
    (v - up * v.dot(&up)).norm()
}

fn state_bits(s: &EnvState) -> Vec<u64> {
    let mut b: Vec<u64> = Vec::new();
    let f = [
        &s.pos_enu[..],
        &s.vel_enu[..],
        &s.q_eb[..],
        &s.omega_b[..],
        &[s.prop_mass, s.throttle_level][..],
        &s.gimbal[..],
        &[s.gear_pos][..],
        &s.spec_force_b[..],
        &s.leg_load_n[..],
    ];
    for part in f {
        b.extend(part.iter().map(|x| x.to_bits()));
    }
    b.extend([s.episode_id, s.flags, s.contact_count, s.invalid_cmd_count].map(u64::from));
    b
}

#[test]
fn enu_ballistic_matches_eci_reference() {
    let mut cfg = common::booster();
    cfg.atmosphere = false;
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let init = InitialCondition {
        offset_en_m: [2000.0, -1000.0],
        vel_enu_mps: [150.0, -80.0, 50.0],
        omega_b: [0.01, 0.02, -0.01],
        tilt_deg: 20.0,
        tilt_azimuth_deg: 60.0,
        prop_mass_kg: 3000.0,
        ..ic(10_000.0)
    };
    let mut env = make_env(&m, init.clone(), params.clone());
    let k0 = env.kin;

    // ECI reference (ECI = ECEF at t = 0).
    let pad = &m.pad;
    let c = pad.c_ecef_enu;
    let q_ecef_enu = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(c));
    let w_e = Vector3::new(0.0, 0.0, OMEGA_EARTH);
    let p_i = pad.enu_to_ecef(&k0.pos);
    let mut s = RigidBodyState {
        pos_i: p_i,
        vel_i: c * k0.vel + w_e.cross(&p_i),
        att_ib: q_ecef_enu * k0.q_eb,
        omega_b: k0.omega_b,
        prop_mass: k0.prop_mass,
    };
    let mp = mass_props(&cfg.vehicle, &params, k0.prop_mass);
    let f = |s: &RigidBodyState| {
        let loads = Loads {
            force_i: PointMassJ2::EARTH.accel_i(&s.pos_i) * mp.mass,
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        derivatives(s, mp.mass, &mp.inertia_b, &loads)
    };
    let ticks = 60_000;
    for _ in 0..ticks {
        s = rk4_step(&s, m.dt, f);
    }
    run(&m, &mut env, ticks);

    let t = f64::from(ticks) * m.dt;
    let rz = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -OMEGA_EARTH * t);
    let p_ref = pad.ecef_to_enu(&(rz * s.pos_i));
    let v_ref = c.transpose() * (rz * (s.vel_i - w_e.cross(&s.pos_i)));
    let q_ref = q_ecef_enu.inverse() * rz * s.att_ib;

    let dp = (env.kin.pos - p_ref).norm();
    let dv = (env.kin.vel - v_ref).norm();
    let dq = env.kin.q_eb.angle_to(&q_ref);
    let dw = (env.kin.omega_b - s.omega_b).norm();
    println!(
        "ballistic 60 s: |dpos| {dp:.3e} m, |dvel| {dv:.3e} m/s, att {dq:.3e} rad, |domega| {dw:.3e} rad/s"
    );
    assert!(dp <= 1e-3, "pos {dp}");
    assert!(dv <= 1e-5, "vel {dv}");
    assert!(dq <= 1e-7, "att {dq}");
    assert!(dw <= 1e-9, "omega {dw}");
}

#[test]
fn cpu_rollout_matches_sim_core() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let sc = common::scenario_10s();
    let res = Simulation::new(cfg.vehicle.clone(), sc.clone())
        .expect("simulation")
        .run(&mut ReplayFsw(open_loop_action));
    assert_eq!(res.end, EndReason::Timeout);

    let mut env = make_env(
        &m,
        InitialCondition::from_scenario(&sc),
        cfg.nominal.clone(),
    );
    let prop0 = env.kin.prop_mass;
    let end_tick = 10_000u32;
    let mut states = Vec::with_capacity(end_tick as usize + 1);
    for tick in 0..end_tick {
        states.push(env.kin);
        if tick % 10 == 0 {
            apply_actions(&m, &mut env, &open_loop_action(f64::from(tick / 10) * 0.01));
        }
        substep(&m, &mut env);
    }
    states.push(env.kin);

    let (mut wp, mut wv, mut wq, mut ww, mut wm) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    assert_eq!(res.telemetry.rows.len(), 1001);
    for r in &res.telemetry.rows {
        let k = &states[(r.t * 1000.0).round() as usize];
        wp = wp.max((k.pos - Vector3::new(r.pos_e, r.pos_n, r.pos_u)).norm());
        wv = wv.max((k.vel - Vector3::new(r.vel_e, r.vel_n, r.vel_u)).norm());
        wq = wq.max(k.q_eb.angle_to(&quat([r.q_w, r.q_x, r.q_y, r.q_z])));
        ww = ww.max((k.omega_b - Vector3::new(r.omega_x, r.omega_y, r.omega_z)).norm());
        wm = wm.max((k.prop_mass - r.prop_mass).abs());
    }
    println!(
        "rollout worst: |dpos| {wp:.3e} m, |dvel| {wv:.3e} m/s, att {wq:.3e} rad, |domega| {ww:.3e} rad/s, |dprop| {wm:.3e} kg"
    );
    assert!(wp <= 0.05, "pos {wp}");
    assert!(wv <= 5e-3, "vel {wv}");
    assert!(wq <= 1.75e-4, "att {wq}");
    assert!(ww <= 1e-5, "omega {ww}");
    assert!(wm <= 0.01, "prop {wm}");
    assert!(
        prop0 - env.kin.prop_mass > 1500.0,
        "burned {}",
        prop0 - env.kin.prop_mass
    );
}

#[test]
fn cpu_drop_matches_sim_core() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let init = on_legs(&m, &params, 500.0, 0.2);
    let mut base = common::scenario_10s();
    base.duration_s = 3.0;
    base.rates.telemetry_hz = 100;
    let sc = init.to_scenario(&base, [0.0; 3]);
    let res = Simulation::new(cfg.vehicle.clone(), sc.clone())
        .expect("simulation")
        .run(&mut ReplayFsw(gear_down_action));
    println!("drop reference end: {:?}", res.end);

    let mut env = make_env(&m, InitialCondition::from_scenario(&sc), params.clone());
    let w = weight(&m, &params, 500.0, &env.kin.pos);
    let mut states: Vec<EnvState> = Vec::with_capacity(3001);
    for tick in 0..3000u32 {
        states.push(env.to_state());
        if tick % 10 == 0 {
            apply_actions(&m, &mut env, &gear_down_action(f64::from(tick) * 1e-3));
        }
        substep(&m, &mut env);
    }
    states.push(env.to_state());

    let (mut wp, mut wv, mut wq, mut ww, mut wl) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut contact_rows = 0;
    for r in &res.telemetry.rows {
        let s = &states[(r.t * 1000.0).round() as usize];
        wp = wp.max((v3(s.pos_enu) - Vector3::new(r.pos_e, r.pos_n, r.pos_u)).norm());
        wv = wv.max((v3(s.vel_enu) - Vector3::new(r.vel_e, r.vel_n, r.vel_u)).norm());
        wq = wq.max(quat(s.q_eb).angle_to(&quat([r.q_w, r.q_x, r.q_y, r.q_z])));
        ww = ww.max((v3(s.omega_b) - Vector3::new(r.omega_x, r.omega_y, r.omega_z)).norm());
        let legs = [
            r.leg_load_n_1,
            r.leg_load_n_2,
            r.leg_load_n_3,
            r.leg_load_n_4,
        ];
        for (a, b) in s.leg_load_n.iter().zip(legs) {
            wl = wl.max((a - b).abs());
        }
        assert_eq!(
            s.contact_count, r.contact_count,
            "contact count at t = {}",
            r.t
        );
        if r.contact_count > 0 {
            contact_rows += 1;
        }
    }
    println!(
        "drop worst over {} rows ({contact_rows} in contact): |dpos| {wp:.3e} m, |dvel| {wv:.3e} m/s, att {wq:.3e} rad, |domega| {ww:.3e} rad/s, |dleg| {wl:.3e} N (W/4 = {:.1} N)",
        res.telemetry.rows.len(),
        w / 4.0
    );
    assert!(contact_rows > 50, "contact rows {contact_rows}");
    assert!(wp <= 5e-3, "pos {wp}");
    assert!(wv <= 5e-3, "vel {wv}");
    assert!(wq <= 1e-5, "att {wq}");
    assert!(ww <= 1e-4, "omega {ww}");
    assert!(wl <= 1e-2 * w / 4.0, "leg load {wl}");
}

#[test]
fn contact_substeps_match_piano4() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let want = contact_substeps(
        1e-3,
        friction_roll_lambda_max(&cfg.vehicle.landing_gear, 6.0e4),
    );
    assert_eq!(want, 18);
    assert_eq!(m.n_sub, want);

    // One tick of a locked gear 1000 m up is one RK4 step of dt; with the
    // feet 0.5 m up it is n_sub RK4 steps of dt/n_sub.
    for (feet_alt, n) in [(1000.0, 1u32), (0.5, m.n_sub)] {
        let params = cfg.nominal.clone();
        let init = InitialCondition {
            vel_enu_mps: [3.0, -2.0, -40.0],
            omega_b: [0.01, -0.02, 0.03],
            tilt_deg: 3.0,
            tilt_azimuth_deg: 40.0,
            ..on_legs(&m, &params, 500.0, feet_alt)
        };
        let mut env = make_env(&m, init, params.clone());
        apply_actions(&m, &mut env, &gear_down_action(0.0));
        let k0 = env.kin;
        let mp = mass_props(&cfg.vehicle, &params, k0.prop_mass);
        let (thrust_f_b, thrust_t_b) = thrust_loads(0.0, [0.0, 0.0], mp.cg_x);
        let k = StageConst {
            mass: mp.mass,
            cg_x: mp.cg_x,
            inertia: mp.inertia_b.diagonal(),
            thrust_f_b,
            thrust_t_b,
            mdot: 0.0,
            gear_pos: 1.0,
            gear_aero: m.contact.gear.aero(1.0),
            locked: true,
            flags: 0,
        };
        let mut s = RigidBodyState {
            pos_i: k0.pos,
            vel_i: k0.vel,
            att_ib: k0.q_eb,
            omega_b: k0.omega_b,
            prop_mass: k0.prop_mass,
        };
        let h = m.dt / f64::from(n);
        for _ in 0..n {
            s = rk4_step(&s, h, |s: &RigidBodyState| {
                stage_derivative(&m, &params, &k, s).dot
            });
        }
        substep(&m, &mut env);
        assert_eq!(env.kin.pos, s.pos_i, "feet {feet_alt}");
        assert_eq!(env.kin.vel, s.vel_i, "feet {feet_alt}");
        assert_eq!(env.kin.q_eb, s.att_ib, "feet {feet_alt}");
        assert_eq!(env.kin.omega_b, s.omega_b, "feet {feet_alt}");
        assert_eq!(env.kin.prop_mass, s.prop_mass, "feet {feet_alt}");
    }
}

#[test]
fn drop_settles_at_static_deflection() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let mut env = make_env(&m, on_legs(&m, &params, 500.0, 0.2), params.clone());
    apply_actions(&m, &mut env, &gear_down_action(0.0));
    run(&m, &mut env, 10_000);

    let w = weight(&m, &params, env.kin.prop_mass, &env.kin.pos);
    let want = w / (4.0 * cfg.vehicle.landing_gear.stiffness_n_per_m);
    let alts = foot_altitudes(&m.contact, &body_state(&m, &env), 1.0);
    let pen = -alts.iter().sum::<f64>() / 4.0;
    let roll = rel_roll_rate(&m, &env).x;
    println!(
        "drop 10 s: penetration {pen:.5} m (want {want:.5}), |v| {:.2e} m/s, roll {roll:.2e} rad/s, legs {:?}",
        speed(&env),
        env.leg_load_n
    );
    assert!(
        (pen - want).abs() <= 0.05 * want,
        "penetration {pen} want {want}"
    );
    assert!(speed(&env) < 0.05);
    assert!(env.ev.flags & FLAG_CONTACT != 0);
    assert_eq!(env.ev.flags & (FLAG_ANY_LEG_FAILED | FLAG_STRUCTURAL), 0);
    assert_eq!(env.contact_count, 4);
    assert!(roll.abs() < 1e-4, "roll {roll}");
}

#[test]
fn standing_vehicle_has_no_spurious_roll_spin() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let d = static_deflection(&m, &params, 500.0);
    for omega in [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]] {
        let init = InitialCondition {
            omega_b: omega,
            ..on_legs(&m, &params, 500.0, -d)
        };
        let mut env = make_env(&m, init, params.clone());
        apply_actions(&m, &mut env, &gear_down_action(0.0));
        let mut worst = 0.0f64;
        for tick in 1..=5000u32 {
            substep(&m, &mut env);
            if tick >= 1000 && tick % 10 == 0 {
                worst = worst.max(rel_roll_rate(&m, &env).x.abs());
            }
        }
        let end = rel_roll_rate(&m, &env).x;
        println!(
            "standing, omega_b {omega:?}: worst roll after 1 s {worst:.3e} rad/s, at 5 s {end:.3e}"
        );
        assert!(end.abs() < 1e-5, "roll at 5 s {end}");
        assert!(worst < 1e-5, "roll after 1 s {worst}");
        assert_eq!(env.contact_count, 4);
    }
}

#[test]
fn soft_touchdown_keeps_legs() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let init = InitialCondition {
        vel_enu_mps: [0.0, 0.0, -2.0],
        ..on_legs(&m, &params, 500.0, 0.05)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &gear_down_action(0.0));
    run(&m, &mut env, 10_000);
    assert_eq!(env.ev.flags & FLAG_ANY_LEG_FAILED, 0);
    assert!(speed(&env) < 0.05, "speed {}", speed(&env));
}

#[test]
fn hard_touchdown_fails_a_leg() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let init = InitialCondition {
        vel_enu_mps: [0.0, 0.0, -7.0],
        ..on_legs(&m, &params, 500.0, 0.05)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &gear_down_action(0.0));
    let mut failed_at = None;
    for tick in 1..=1000u32 {
        substep(&m, &mut env);
        if env.ev.flags & FLAG_ANY_LEG_FAILED != 0 {
            failed_at = Some(tick);
            break;
        }
    }
    println!("hard touchdown: leg failed at tick {failed_at:?}");
    assert!(failed_at.is_some());
}

/// The slide: the largest tangential (ground-plane) speed of the four feet.
fn foot_slide_speed(m: &CpuModel, env: &CpuEnv) -> f64 {
    let b = body_state(m, env);
    (0..4)
        .map(|k| {
            let (_, up, v) = point_kinematics(&b, &m.contact.gear.foot_body(k, 1.0));
            (v - up * v.dot(&up)).norm()
        })
        .fold(0.0, f64::max)
}

/// Friction stops a short slide. The CG horizontal speed decreases
/// monotonically until it first drops below 0.05 m/s. After that the body
/// rocks about the foot line (Piano 4 physics, identical in `sim_core`: the
/// CG swings at up to 0.37 m/s with a period of about 1.9 s and is
/// 0.067 m/s at 1.5 s), so the 1.5 s check is on the feet, whose slide
/// friction actually stops: below 0.05 m/s from its first drop on.
#[test]
fn friction_stops_slide() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let d = static_deflection(&m, &params, 500.0);
    let init = InitialCondition {
        vel_enu_mps: [1.0, 0.0, 0.0],
        ..on_legs(&m, &params, 500.0, -d)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &gear_down_action(0.0));
    let mut prev_cg = horizontal_speed(&m, &env);
    let mut prev_feet = foot_slide_speed(&m, &env);
    let (mut cg_sliding, mut feet_sliding) = (true, true);
    for tick in 1..=1500u32 {
        substep(&m, &mut env);
        if tick % 10 != 0 {
            continue;
        }
        let (cg, feet) = (horizontal_speed(&m, &env), foot_slide_speed(&m, &env));
        if cg_sliding {
            assert!(
                cg <= prev_cg + 1e-6,
                "tick {tick}: CG |v_h| {cg} > {prev_cg}"
            );
            prev_cg = cg;
            if cg < 0.05 {
                cg_sliding = false;
                println!("slide: CG |v_h| < 0.05 m/s at tick {tick}");
            }
        }
        if feet_sliding {
            assert!(
                feet <= prev_feet + 1e-6,
                "tick {tick}: foot slide {feet} > {prev_feet}"
            );
            prev_feet = feet;
            if feet < 0.05 {
                feet_sliding = false;
                println!("slide: feet < 0.05 m/s at tick {tick}");
            }
        } else {
            assert!(feet < 0.05, "tick {tick}: foot slide {feet} after stopping");
        }
    }
    let feet = foot_slide_speed(&m, &env);
    println!(
        "slide at 1.5 s: feet {feet:.4} m/s, CG |v_h| {:.4} m/s (rocking)",
        horizontal_speed(&m, &env)
    );
    assert!(!feet_sliding && feet < 0.05, "foot slide at 1.5 s {feet}");
    assert_eq!(env.ev.flags & FLAG_STRUCTURAL, 0);
    assert_eq!(env.contact_count, 4);
}

#[test]
fn half_deployed_gear_hits_with_the_nozzle() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let cg_x = mass_props(&cfg.vehicle, &params, 500.0).cg_x;
    let init = InitialCondition {
        gear_pos: 0.5,
        vel_enu_mps: [0.0, 0.0, -3.0],
        ..ic(cg_x + 1.0)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &SAFE);
    let mut hit = None;
    for tick in 1..=1000u32 {
        substep(&m, &mut env);
        assert_eq!(env.contact_count, 0);
        assert_eq!(env.leg_load_n, [0.0; 4]);
        if env.ev.flags & FLAG_STRUCTURAL != 0 {
            hit = Some(tick);
            break;
        }
    }
    println!("half-deployed gear: structural at tick {hit:?}");
    assert!(hit.is_some());
    assert_eq!(env.ev.flags & FLAG_CONTACT, 0);
}

#[test]
fn unlocked_foot_touch_is_structural() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let cg_x = mass_props(&cfg.vehicle, &params, 500.0).cg_x;
    let foot_x = m.contact.gear.foot_body(0, 0.999).x;
    let init = InitialCondition {
        gear_pos: 0.999,
        vel_enu_mps: [0.0, 0.0, -1.0],
        ..ic(cg_x - foot_x - 0.02)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &SAFE);
    let low0 = foot_altitudes(&m.contact, &body_state(&m, &env), env.kin.gear_pos)
        .into_iter()
        .fold(f64::MAX, f64::min);
    assert!((low0 + 0.02).abs() < 1e-3, "lowest foot at t = 0: {low0}");
    substep(&m, &mut env);
    let b = body_state(&m, &env);
    let probe_low = m
        .contact
        .probes
        .iter()
        .map(|p| point_kinematics(&b, p).0)
        .fold(f64::MAX, f64::min);
    assert!(probe_low > 0.0, "lowest probe {probe_low}");
    assert!(env.kin.gear_pos < 0.999);
    let want = FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL;
    assert_eq!(env.ev.flags & want, want, "flags {:#x}", env.ev.flags);
}

#[test]
fn tipped_vehicle_hits_probe() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let params = cfg.nominal.clone();
    let probe = InitialCondition {
        tilt_deg: 60.0,
        prop_mass_kg: 500.0,
        gear_pos: 1.0,
        ..ic(50.0)
    };
    let env = make_env(&m, probe.clone(), params.clone());
    let low = lowest_intact_foot_alt(&m.contact, &body_state(&m, &env), 1.0, 0);
    let init = InitialCondition {
        alt_m: 50.0 - low,
        ..probe
    };
    let mut env = make_env(&m, init, params);
    let low = lowest_intact_foot_alt(&m.contact, &body_state(&m, &env), 1.0, 0);
    assert!(low.abs() < 1e-6, "lowest foot {low}");
    apply_actions(&m, &mut env, &gear_down_action(0.0));
    let mut hit = None;
    for tick in 1..=5000u32 {
        substep(&m, &mut env);
        if env.ev.flags & FLAG_STRUCTURAL != 0 {
            hit = Some(tick);
            break;
        }
    }
    println!("tipped vehicle: structural at tick {hit:?}");
    assert!(hit.is_some());
}

#[test]
fn nonfinite_state_freezes_env() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let init = InitialCondition {
        omega_b: [1e300, 1e300, 0.0],
        prop_mass_kg: 3000.0,
        ..ic(3000.0)
    };
    let mut params = cfg.nominal.clone();
    params.ignition_delay_s = 0.0;
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &[1.0, 0.8, 0.02, -0.01, 0.0]);
    let mut flagged = None;
    for tick in 1..=3u32 {
        substep(&m, &mut env);
        if env.ev.flags & FLAG_NONFINITE != 0 {
            flagged = Some(tick);
            break;
        }
    }
    println!("non-finite flagged at tick {flagged:?}");
    assert!(flagged.is_some());
    let frozen = env.to_state();
    for i in 1..=100u32 {
        substep(&m, &mut env);
        let s = env.to_state();
        assert_eq!(s.tick, frozen.tick + i);
        assert_eq!(state_bits(&s), state_bits(&frozen), "tick {}", s.tick);
    }
}

#[test]
fn prop_exhaustion_flags_and_zeroes() {
    let cfg = common::booster();
    let m = CpuModel::new(&cfg).expect("model");
    let mut params = cfg.nominal.clone();
    params.ignition_delay_s = 0.0;
    let init = InitialCondition {
        prop_mass_kg: 1.0,
        ..ic(3000.0)
    };
    let mut env = make_env(&m, init, params);
    apply_actions(&m, &mut env, &[1.0, 1.0, 0.0, 0.0, 0.0]);
    let mut done = None;
    for tick in 1..=20u32 {
        substep(&m, &mut env);
        if env.kin.prop_mass == 0.0 && env.ev.flags & FLAG_PROP_EXHAUSTED != 0 {
            done = Some(tick);
            break;
        }
    }
    println!("propellant exhausted at tick {done:?}");
    assert!(
        done.is_some(),
        "prop {} flags {:#x}",
        env.kin.prop_mass,
        env.ev.flags
    );
}

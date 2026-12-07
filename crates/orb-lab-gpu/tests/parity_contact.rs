//! Landing gear: actuator, hinged-leg kinematics, penalty foot contact,
//! friction, leg failure and structural probes (Task 7). The CPU twin
//! delegates to Piano 4's `sim-models` gear; the GPU mirrors it in f32.

mod common;

use common::{f2u, u2f};
use msgs::GearCommand;
use nalgebra::{Matrix3, Quaternion, Rotation3, Unit, UnitQuaternion, Vector3};
use orb_lab_gpu::cpu::contact::{
    BodyState, ContactLoads, ContactModel, EventState, contact_events, foot_altitudes,
    foot_force_enu, gear_contact, lowest_intact_foot_alt, lowest_point_alt, point_kinematics,
};
use orb_lab_gpu::frame::PadFrame;
use orb_lab_gpu::gpu::context::GpuContext;
use orb_lab_gpu::gpu::probe::ProbeRunner;
use orb_lab_gpu::layout::{
    FLAG_ANY_LEG_FAILED, FLAG_CONTACT, FLAG_GROUND, FLAG_LEG_FAILED_0, FLAG_STRUCTURAL,
    FLAG_UNLOCKED_TOUCH, PROBE_NONE,
};
use orb_lab_gpu::tables::{TAB_GEAR_AZ_COS, TAB_GEAR_AZ_SIN, TAB_GEAR_FOOT_R, pack_tables};
use sim_models::vehicle::{GearActuator, LEGS, structural_probes};

const CG_X: f64 = 15.0;

fn model() -> ContactModel {
    ContactModel::new(&common::booster())
}

fn pad() -> PadFrame {
    let c = common::booster();
    PadFrame::new(c.pad_lat_deg, c.pad_lon_deg)
}

/// Body x = Up, y = East, z = North.
fn q_upright() -> UnitQuaternion<f64> {
    let (e, n, u) = (Vector3::x(), Vector3::y(), Vector3::z());
    UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::from_columns(
        &[u, e, n],
    )))
}

/// Lying flat: body x = East, y = South, z = Down (the probes at azimuth 90
/// deg point at the ground).
fn q_flat() -> UnitQuaternion<f64> {
    let (e, n, u) = (Vector3::x(), Vector3::y(), Vector3::z());
    UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::from_columns(
        &[e, -n, -u],
    )))
}

fn body(
    pad: &PadFrame,
    pos: Vector3<f64>,
    vel: Vector3<f64>,
    q: UnitQuaternion<f64>,
) -> BodyState<'_> {
    BodyState {
        pad,
        pos,
        vel,
        q_eb: q,
        omega_rel_b: Vector3::zeros(),
        cg_x: CG_X,
    }
}

/// Deterministic test randomness (splitmix64).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn u(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.u()
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() % u64::from(n)) as u32
    }
    /// Uniform direction.
    fn unit(&mut self) -> Vector3<f64> {
        loop {
            let v = Vector3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let n = v.norm();
            if n > 1e-3 && n <= 1.0 {
                return v / n;
            }
        }
    }
    /// Uniform in the ball of radius `r`.
    fn ball(&mut self, r: f64) -> Vector3<f64> {
        self.unit() * (r * self.u().cbrt())
    }
}

/// f64 vector rounded to f32 and widened back.
fn r32(v: Vector3<f64>) -> Vector3<f64> {
    v.map(|x| f64::from(x as f32))
}

fn r32s(x: f64) -> f64 {
    f64::from(x as f32)
}

/// A random attitude tilted by at most `max_tilt_deg` from upright, with a
/// random roll, rounded to f32 components. The CPU uses the rounded
/// components without renormalizing, exactly as the GPU does.
fn random_q(rng: &mut Rng, max_tilt_deg: f64) -> UnitQuaternion<f64> {
    let roll =
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), rng.range(-180.0, 180.0).to_radians());
    let az = rng.range(0.0, 360.0).to_radians();
    let axis = Unit::new_normalize(Vector3::new(az.cos(), az.sin(), 0.0));
    let tilt = UnitQuaternion::from_axis_angle(&axis, rng.range(0.0, max_tilt_deg).to_radians());
    let q = tilt * q_upright() * roll;
    let c = q.quaternion();
    UnitQuaternion::new_unchecked(Quaternion::new(r32s(c.w), r32s(c.i), r32s(c.j), r32s(c.k)))
}

fn push3(buf: &mut Vec<u32>, v: &Vector3<f64>) {
    buf.extend(f2u(&[v.x as f32, v.y as f32, v.z as f32]));
}

fn push_q(buf: &mut Vec<u32>, q: &UnitQuaternion<f64>) {
    let c = q.quaternion();
    buf.extend(f2u(&[c.w as f32, c.i as f32, c.j as f32, c.k as f32]));
}

fn v3(o: &[u32]) -> Vector3<f64> {
    let f = u2f(o);
    Vector3::new(f64::from(f[0]), f64::from(f[1]), f64::from(f[2]))
}

#[test]
fn foot_layout_matches_piano4() {
    let m = model();
    let c45 = 45f64.to_radians().cos();
    let s45 = 45f64.to_radians().sin();
    let d0 = m.gear.foot_body(0, 1.0);
    assert!(
        (d0 - Vector3::new(-0.5, 9.0 * c45, 9.0 * s45)).norm() <= 1e-9,
        "{d0:?}"
    );
    let s2 = m.gear.foot_body(2, 0.0);
    let want = Vector3::new(3.0 + 3.5f64.hypot(7.17), -1.83 * c45, -1.83 * s45);
    assert!((s2 - want).norm() <= 1e-9, "{s2:?}");
    assert!((s2.x - 10.979).abs() < 1e-3);

    let mut prev = f64::INFINITY;
    for k in 0..=100 {
        let x = m.gear.foot_body(0, f64::from(k) / 100.0).x;
        assert!(x < prev, "foot x not decreasing at k = {k}: {x} >= {prev}");
        prev = x;
    }

    let pad = pad();
    let q = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.1) * q_upright();
    let s = BodyState {
        pad: &pad,
        pos: Vector3::new(3.0, -2.0, 16.0),
        vel: Vector3::new(0.5, -0.25, -2.0),
        q_eb: q,
        omega_rel_b: Vector3::new(0.1, -0.2, 0.05),
        cg_x: CG_X,
    };
    for gp in [0.0, 0.37, 1.0] {
        for k in 0..LEGS {
            let foot = m.gear.foot_body(k, gp);
            let (alt, up, v) = point_kinematics(&s, &foot);
            let r = foot - Vector3::new(CG_X, 0.0, 0.0);
            let p = s.pos + q * r;
            assert_eq!(alt, pad.alt_sphere(&p));
            assert_eq!(up, pad.local_up(&p));
            assert_eq!(v, s.vel + q * s.omega_rel_b.cross(&r));
        }
        let alts = foot_altitudes(&m, &s, gp);
        for (k, a) in alts.iter().enumerate() {
            assert_eq!(*a, point_kinematics(&s, &m.gear.foot_body(k, gp)).0);
        }
    }
}

#[test]
fn probes_match_piano4() {
    let cfg = common::booster();
    let m = ContactModel::new(&cfg);
    let want = structural_probes(&cfg.vehicle.geometry, 5.0);
    assert_eq!(m.probes, want);
    assert_eq!(m.probes.len(), 41);
    assert_eq!(m.probes[0], Vector3::zeros());
    assert_eq!(m.probes.iter().filter(|p| p.x == 41.2).count(), 4);
    assert_eq!(m.contact_max_ticks, 100);
    assert_eq!(m.params, m.gear.contact_params());
}

#[test]
fn foot_force_values() {
    let p = model().params;
    let up = Vector3::z();
    let f = foot_force_enu(&p, -0.1, &up, &Vector3::zeros());
    assert!((f.normal_n - 6.0e4).abs() < 1e-6, "{f:?}");
    let f = foot_force_enu(&p, -0.1, &up, &Vector3::new(0.0, 0.0, -1.0));
    assert!((f.normal_n - 1.2e5).abs() < 1e-6, "{f:?}");
    let f = foot_force_enu(&p, -0.01, &up, &Vector3::new(0.0, 0.0, 2.0));
    assert_eq!(f.normal_n, 0.0);
    assert_eq!(f.force, Vector3::zeros());
    let f = foot_force_enu(&p, -0.1, &up, &Vector3::new(1.0, 0.0, 0.0));
    assert!((f.force.x - -35955.08).abs() <= 0.01, "{f:?}");
    assert!((f.force.z - 6.0e4).abs() < 1e-6);
    let f = foot_force_enu(&p, 0.01, &up, &Vector3::new(0.0, 0.0, -3.0));
    assert_eq!(f.normal_n, 0.0);
    assert_eq!(f.force, Vector3::zeros());
}

#[test]
fn gear_actuator_lock_ticks() {
    let mut a = GearActuator::new(2.0, 4.0, 0.0);
    for i in 1..=2000 {
        let s = a.update(GearCommand::Deploy, 1e-3);
        if i < 2000 {
            assert!(s.pos < 1.0 && !s.locked, "update {i}: {s:?}");
        } else {
            assert!(s.pos == 1.0 && s.locked, "update {i}: {s:?}");
        }
    }
    let mut a = GearActuator::new(2.0, 4.0, 1.0);
    assert!(a.state().locked);
    for i in 1..=4000 {
        let s = a.update(GearCommand::Stow, 1e-3);
        assert!(!s.locked);
        if i < 4000 {
            assert!(s.pos > 0.0, "update {i}: {s:?}");
        } else {
            assert_eq!(s.pos, 0.0);
        }
    }
}

/// Upright at rest with the lowest foot at `gear_pos` `depth` m below ground.
fn upright_with_feet_at<'a>(
    m: &ContactModel,
    pad: &'a PadFrame,
    gear_pos: f64,
    depth: f64,
) -> BodyState<'a> {
    let mut s = body(
        pad,
        Vector3::new(0.0, 0.0, 30.0),
        Vector3::zeros(),
        q_upright(),
    );
    for _ in 0..3 {
        let low = foot_altitudes(m, &s, gear_pos)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        s.pos.z -= low + depth;
    }
    s
}

#[test]
fn unlocked_or_failed_legs_carry_no_load() {
    let m = model();
    let pad = pad();
    let s = upright_with_feet_at(&m, &pad, 0.99, 0.05);
    for a in foot_altitudes(&m, &s, 0.99) {
        assert!((a + 0.05).abs() < 1e-4, "foot alt {a}");
    }
    let l = gear_contact(&m, &s, 0.99, 0);
    assert_eq!(l.f_enu, Vector3::zeros());
    assert_eq!(l.t_b, Vector3::zeros());
    assert_eq!(l.n_contact, 0);
    assert_eq!(l.leg_load_n, [0.0; 4]);

    let s = upright_with_feet_at(&m, &pad, 1.0, 0.05);
    let l = gear_contact(&m, &s, 1.0, FLAG_LEG_FAILED_0);
    assert_eq!(l.leg_load_n[0], 0.0);
    assert_eq!(l.n_contact, 3);
    for k in 1..LEGS {
        assert!((l.leg_load_n[k] - 3.0e4).abs() < 1.0, "{:?}", l.leg_load_n);
    }
    let all = gear_contact(&m, &s, 1.0, 0);
    assert_eq!(all.n_contact, 4);
    assert!((all.f_enu.z - 1.2e5).abs() < 5.0, "{:?}", all.f_enu);

    // The sub-step gate ignores failed legs.
    let low = lowest_intact_foot_alt(&m, &s, 1.0, 0);
    assert!((low + 0.05).abs() < 1e-4);
    assert_eq!(
        lowest_intact_foot_alt(&m, &s, 1.0, FLAG_ANY_LEG_FAILED),
        1.0e9
    );
    // The nozzle is 0.45 m above the ground; the feet are the lowest points.
    assert!((lowest_point_alt(&m, &s, 1.0) - low).abs() < 1e-12);
}

const NO_LOADS: ContactLoads = ContactLoads {
    f_enu: Vector3::new(0.0, 0.0, 0.0),
    t_b: Vector3::new(0.0, 0.0, 0.0),
    leg_load_n: [0.0; 4],
    n_contact: 0,
};

fn fresh() -> EventState {
    EventState {
        flags: 0,
        probe_since: None,
    }
}

#[test]
fn contact_events_flags() {
    let m = model();
    let pad = pad();

    // Lying flat, the axis 0.2 m above the ground, falling at 2 m/s.
    let s = body(
        &pad,
        Vector3::new(0.0, 0.0, 0.2),
        Vector3::new(0.0, 0.0, -2.0),
        q_flat(),
    );
    let mut ev = fresh();
    contact_events(&m, &s, 1.0, &NO_LOADS, 10, &mut ev);
    assert_eq!(ev.flags, FLAG_STRUCTURAL | FLAG_GROUND);
    assert_eq!(ev.probe_since, Some(10));

    // Unlocked gear: the lowest foot touches, the nozzle is still clear.
    let s = upright_with_feet_at(&m, &pad, 0.999, 0.01);
    let nozzle = point_kinematics(&s, &Vector3::zeros()).0;
    assert!(nozzle > 0.4, "nozzle alt {nozzle}");
    let mut ev = fresh();
    contact_events(&m, &s, 0.999, &NO_LOADS, 10, &mut ev);
    assert_eq!(
        ev.flags,
        FLAG_UNLOCKED_TOUCH | FLAG_STRUCTURAL | FLAG_GROUND
    );
    assert_eq!(ev.probe_since, None);

    // Leg failure is a strict `>` on the post-step load.
    let high = body(
        &pad,
        Vector3::new(0.0, 0.0, 100.0),
        Vector3::zeros(),
        q_upright(),
    );
    let mut loads = NO_LOADS;
    loads.n_contact = 1;
    loads.leg_load_n[1] = 3.5e5;
    let mut ev = fresh();
    contact_events(&m, &high, 1.0, &loads, 10, &mut ev);
    assert_eq!(ev.flags, FLAG_CONTACT | (FLAG_LEG_FAILED_0 << 1));
    loads.leg_load_n[1] = 3.4e5;
    let mut ev = fresh();
    contact_events(&m, &high, 1.0, &loads, 10, &mut ev);
    assert_eq!(ev.flags & FLAG_ANY_LEG_FAILED, 0);
    assert_eq!(ev.flags, FLAG_CONTACT);

    // Standing on locked gear, nozzle 0.4 m above the ground, at rest.
    let s = body(
        &pad,
        Vector3::new(0.0, 0.0, CG_X + 0.4),
        Vector3::zeros(),
        q_upright(),
    );
    for a in foot_altitudes(&m, &s, 1.0) {
        assert!((a + 0.1).abs() < 1e-4, "foot alt {a}");
    }
    let loads = gear_contact(&m, &s, 1.0, 0);
    assert_eq!(loads.n_contact, 4);
    let mut ev = fresh();
    contact_events(&m, &s, 1.0, &loads, 10, &mut ev);
    assert_eq!(ev.flags & FLAG_STRUCTURAL, 0);
    assert_eq!(ev.flags, FLAG_CONTACT | FLAG_GROUND);
    assert_eq!(ev.probe_since, None);
}

#[test]
fn probe_contact_duration_rule() {
    let m = model();
    let pad = pad();
    // Lowest probes (azimuth 90 deg) 0.01 m in the ground, at rest.
    let touching = body(
        &pad,
        Vector3::new(0.0, 0.0, 1.82),
        Vector3::zeros(),
        q_flat(),
    );
    let lifted = body(
        &pad,
        Vector3::new(0.0, 0.0, 1.9),
        Vector3::zeros(),
        q_flat(),
    );
    let low = lowest_point_alt(&m, &touching, 1.0);
    let probe_low = m
        .probes
        .iter()
        .map(|p| point_kinematics(&touching, p).0)
        .fold(f64::INFINITY, f64::min);
    assert!((probe_low + 0.01).abs() < 1e-3, "probe alt {probe_low}");
    assert!(low <= probe_low);

    let mut ev = fresh();
    for t in 1000..=1100 {
        contact_events(&m, &touching, 1.0, &NO_LOADS, t, &mut ev);
        assert_eq!(ev.probe_since, Some(1000));
        assert_eq!(ev.flags & FLAG_STRUCTURAL, 0, "tick {t}");
    }
    contact_events(&m, &touching, 1.0, &NO_LOADS, 1101, &mut ev);
    assert_eq!(ev.flags & FLAG_STRUCTURAL, FLAG_STRUCTURAL);

    // A break in the contact restarts the count.
    let mut ev = fresh();
    for t in 1000..1050 {
        contact_events(&m, &touching, 1.0, &NO_LOADS, t, &mut ev);
    }
    assert_eq!(ev.probe_since, Some(1000));
    contact_events(&m, &lifted, 1.0, &NO_LOADS, 1050, &mut ev);
    assert_eq!(ev.probe_since, None);
    for t in 1051..=1151 {
        contact_events(&m, &touching, 1.0, &NO_LOADS, t, &mut ev);
        assert_eq!(ev.probe_since, Some(1051));
        assert_eq!(ev.flags & FLAG_STRUCTURAL, 0, "tick {t}");
    }
    contact_events(&m, &touching, 1.0, &NO_LOADS, 1152, &mut ev);
    assert_eq!(ev.flags & FLAG_STRUCTURAL, FLAG_STRUCTURAL);
}

fn runner() -> Option<(GpuContext, ProbeRunner)> {
    let ctx = common::gpu()?;
    let p = ProbeRunner::new(&ctx, &common::booster()).unwrap();
    Some((ctx, p))
}

#[test]
fn gpu_foot_body_matches_cpu() {
    let Some((ctx, p)) = runner() else { return };
    let m = model();
    let (tab, _) = pack_tables(&common::booster()).unwrap();
    let mut items = Vec::new();
    for leg in 0..LEGS as u32 {
        for k in 0..=100 {
            items.push((leg, k as f32 / 100.0));
        }
    }
    let mut input = Vec::new();
    for (leg, gp) in &items {
        input.push(*leg);
        input.push(gp.to_bits());
    }
    let out = p
        .run(&ctx, "probe_foot_body", &input, items.len() as u32, 3)
        .unwrap();
    let mut worst = 0.0f64;
    for ((leg, gp), o) in items.iter().zip(out.chunks(3)) {
        let got = v3(o);
        let want = m.gear.foot_body(*leg as usize, f64::from(*gp));
        let d = (got - want).norm();
        worst = worst.max(d);
        assert!(d <= 2e-5, "leg {leg} gear_pos {gp}: {got:?} vs {want:?}");
        if *gp == 1.0 {
            let l = *leg as usize;
            let f = u2f(o);
            assert_eq!(f[0], -0.5f32);
            assert_eq!(f[1], tab[TAB_GEAR_FOOT_R] * tab[TAB_GEAR_AZ_COS + l]);
            assert_eq!(f[2], tab[TAB_GEAR_FOOT_R] * tab[TAB_GEAR_AZ_SIN + l]);
        }
    }
    println!("foot_body: worst |d| {worst:.3e} m");
}

#[test]
fn gpu_foot_force_matches_cpu() {
    let Some((ctx, p)) = runner() else { return };
    let m = model();
    let mut rng = Rng(7);
    let mut cases = Vec::new();
    for _ in 0..5000 {
        let alt = r32s(rng.range(-0.3, 0.1));
        let az = rng.range(0.0, std::f64::consts::TAU);
        let tilt = rng.range(0.0, 2.0).to_radians();
        let up = r32(Vector3::new(
            tilt.sin() * az.cos(),
            tilt.sin() * az.sin(),
            tilt.cos(),
        ));
        let v = r32(rng.ball(10.0));
        cases.push((alt, up, v));
    }
    let mut input = Vec::new();
    for (alt, up, v) in &cases {
        input.push((*alt as f32).to_bits());
        push3(&mut input, up);
        push3(&mut input, v);
    }
    let out = p
        .run(&ctx, "probe_foot_force", &input, cases.len() as u32, 4)
        .unwrap();
    let (mut worst, mut worst_rel, mut n_contact) = (0.0f64, 0.0f64, 0);
    for ((alt, up, v), o) in cases.iter().zip(out.chunks(4)) {
        let want = foot_force_enu(&m.params, *alt, up, v);
        let got = v3(&o[..3]);
        let got_n = f64::from(f32::from_bits(o[3]));
        let d = (got - want.force).norm();
        let tol = 1e-5 * want.force.norm() + 1e-2;
        worst = worst.max(d);
        worst_rel = worst_rel.max(d / tol);
        if want.normal_n > 0.0 {
            n_contact += 1;
        }
        assert!(
            d <= tol,
            "alt {alt} up {up:?} v {v:?}: F {got:?} vs {:?}",
            want.force
        );
        assert!(
            (got_n - want.normal_n).abs() <= 1e-5 * want.normal_n + 1e-2,
            "alt {alt} v {v:?}: N {got_n} vs {}",
            want.normal_n
        );
    }
    println!(
        "foot_force: {n_contact} cases in contact, worst |dF| {worst:.3e} N, worst |dF|/tol {worst_rel:.3}"
    );
}

/// A random state near the ground: CG altitude [14, 17] m, tilt <= 15 deg,
/// |v| <= 5 m/s, |omega| <= 0.5 rad/s, all rounded to f32.
struct Near {
    pos: Vector3<f64>,
    vel: Vector3<f64>,
    q: UnitQuaternion<f64>,
    w: Vector3<f64>,
    cg_x: f64,
}

fn near_ground(rng: &mut Rng, cg_alt: (f64, f64), max_tilt_deg: f64) -> Near {
    Near {
        pos: r32(Vector3::new(
            rng.range(-20.0, 20.0),
            rng.range(-20.0, 20.0),
            rng.range(cg_alt.0, cg_alt.1),
        )),
        vel: r32(rng.ball(5.0)),
        q: random_q(rng, max_tilt_deg),
        w: r32(rng.ball(0.5)),
        cg_x: r32s(rng.range(14.5, 15.5)),
    }
}

impl Near {
    fn state<'a>(&self, pad: &'a PadFrame) -> BodyState<'a> {
        BodyState {
            pad,
            pos: self.pos,
            vel: self.vel,
            q_eb: self.q,
            omega_rel_b: self.w,
            cg_x: self.cg_x,
        }
    }

    fn push(&self, buf: &mut Vec<u32>, gear_pos: f32) {
        push3(buf, &self.pos);
        push3(buf, &self.vel);
        push_q(buf, &self.q);
        push3(buf, &self.w);
        buf.push(gear_pos.to_bits());
        buf.push((self.cg_x as f32).to_bits());
    }
}

#[test]
fn gpu_gear_contact_matches_cpu() {
    let Some((ctx, p)) = runner() else { return };
    let m = model();
    let pad = pad();
    let mut rng = Rng(11);
    let mut cases = Vec::new();
    while cases.len() < 2000 {
        let s = near_ground(&mut rng, (14.0, 17.0), 15.0);
        let gp = if rng.below(2) == 0 { 0.5f32 } else { 1.0 };
        let failed = rng.below(16) * FLAG_LEG_FAILED_0;
        let alts = foot_altitudes(&m, &s.state(&pad), f64::from(gp));
        if alts.iter().any(|a| a.abs() < 1e-4) {
            continue;
        }
        cases.push((s, gp, failed));
    }
    let mut input = Vec::new();
    for (s, gp, failed) in &cases {
        s.push(&mut input, *gp);
        input.push(*failed);
    }
    let out = p
        .run(&ctx, "probe_gear_contact", &input, cases.len() as u32, 11)
        .unwrap();
    let (mut wf, mut wt, mut wl) = (0.0f64, 0.0f64, 0.0f64);
    let mut legs_loaded = 0;
    for ((s, gp, failed), o) in cases.iter().zip(out.chunks(11)) {
        let want = gear_contact(&m, &s.state(&pad), f64::from(*gp), *failed);
        let f = v3(&o[0..3]);
        let t = v3(&o[3..6]);
        let legs = u2f(&o[6..10]);
        let n = o[10];
        let df = (f - want.f_enu).norm();
        let dt = (t - want.t_b).norm();
        let tf = 1e-4 * want.f_enu.norm() + 1.0;
        let tt = 1e-4 * want.t_b.norm() + 10.0;
        wf = wf.max(df / tf);
        wt = wt.max(dt / tt);
        assert_eq!(n, want.n_contact, "n_contact, gear {gp} failed {failed:#x}");
        assert!(df <= tf, "F {f:?} vs {:?}", want.f_enu);
        assert!(dt <= tt, "T {t:?} vs {:?}", want.t_b);
        for (k, (&g, &w)) in legs.iter().zip(&want.leg_load_n).enumerate() {
            let dl = (f64::from(g) - w).abs();
            let tl = 1e-4 * w + 1.0;
            wl = wl.max(dl / tl);
            if w > 0.0 {
                legs_loaded += 1;
            }
            assert!(dl <= tl, "leg {k}: {g} vs {w}");
        }
    }
    assert!(legs_loaded > 500, "only {legs_loaded} loaded legs");
    println!(
        "gear_contact: {legs_loaded} loaded legs, worst |dF|/tol {wf:.3}, |dT|/tol {wt:.3}, |dleg|/tol {wl:.3}"
    );
}

#[test]
fn gpu_contact_events_match_cpu() {
    let Some((ctx, p)) = runner() else { return };
    let m = model();
    let pad = pad();
    let mut rng = Rng(13);
    let leg_max = 3.4e5;
    let mut cases = Vec::new();
    let mut tries = 0;
    while cases.len() < 2000 {
        tries += 1;
        assert!(tries < 200_000, "too few usable cases");
        // Upright on the feet down to lying flat on the probes.
        let s = if rng.below(2) == 0 {
            near_ground(&mut rng, (14.0, 16.5), 20.0)
        } else {
            near_ground(&mut rng, (-0.5, 3.0), 100.0)
        };
        let gp = [0.5f32, 0.999, 1.0][rng.below(3) as usize];
        let st = s.state(&pad);
        let gp64 = f64::from(gp);
        let feet = foot_altitudes(&m, &st, gp64);
        let probes: Vec<_> = m.probes.iter().map(|q| point_kinematics(&st, q)).collect();
        if feet.iter().any(|a| a.abs() <= 1e-3) || probes.iter().any(|k| k.0.abs() <= 1e-3) {
            continue;
        }
        if probes
            .iter()
            .filter(|k| k.0 <= 0.0)
            .any(|k| ((-k.2.dot(&k.1)) - 1.0).abs() < 0.01)
        {
            continue;
        }
        let mut legs = [0.0f64; 4];
        for l in &mut legs {
            *l = if rng.below(3) == 0 {
                0.0
            } else {
                r32s(rng.range(0.0, 7.0e5))
            };
        }
        if legs
            .iter()
            .any(|&l| l != 0.0 && ((l - leg_max) / leg_max).abs() < 0.01)
        {
            continue;
        }
        let n = rng.below(5);
        let flags = rng.next_u64() as u32 & (0x3F | FLAG_ANY_LEG_FAILED);
        let tick_next = 1000 + rng.below(100_000);
        let since = match rng.below(6) {
            0 => PROBE_NONE,
            k => tick_next - [0, 50, 100, 101, 200][k as usize - 1],
        };
        cases.push((s, gp, legs, n, flags, tick_next, since));
    }
    let mut input = Vec::new();
    for (s, gp, legs, n, flags, tick_next, since) in &cases {
        s.push(&mut input, *gp);
        input.extend(f2u(&legs.map(|l| l as f32)));
        input.push(*n);
        input.push(*flags);
        input.push(*tick_next);
        input.push(*since);
        input.push(0);
    }
    let out = p
        .run(&ctx, "probe_contact_events", &input, cases.len() as u32, 2)
        .unwrap();
    let (mut structural, mut ground, mut probe_contact) = (0, 0, 0);
    for ((s, gp, legs, n, flags, tick_next, since), o) in cases.iter().zip(out.chunks(2)) {
        let loads = ContactLoads {
            f_enu: Vector3::zeros(),
            t_b: Vector3::zeros(),
            leg_load_n: *legs,
            n_contact: *n,
        };
        let mut ev = EventState {
            flags: *flags,
            probe_since: (*since != PROBE_NONE).then_some(*since),
        };
        contact_events(
            &m,
            &s.state(&pad),
            f64::from(*gp),
            &loads,
            *tick_next,
            &mut ev,
        );
        let want_since = ev.probe_since.unwrap_or(PROBE_NONE);
        assert_eq!(
            (o[0], o[1]),
            (ev.flags, want_since),
            "gear {gp} flags {flags:#x} tick {tick_next} since {since:#x}"
        );
        structural += usize::from(ev.flags & FLAG_STRUCTURAL != 0 && flags & FLAG_STRUCTURAL == 0);
        ground += usize::from(ev.flags & FLAG_GROUND != 0 && flags & FLAG_GROUND == 0);
        probe_contact += usize::from(ev.probe_since.is_some());
    }
    assert!(structural > 100 && ground > 100 && probe_contact > 100);
    println!(
        "contact_events: {tries} tries, newly structural {structural}, newly ground {ground}, probe contact {probe_contact}"
    );
}

#[test]
fn gpu_gear_locks_on_the_same_tick() {
    let Some((ctx, p)) = runner() else { return };
    let dt = 1e-3f32;
    let items: [(f32, u32, u32); 4] = [
        (0.0, 1, 1999),
        (0.0, 1, 2000),
        (1.0, 0, 3999),
        (1.0, 0, 4000),
    ];
    let mut input = Vec::new();
    for (pos, deploy, n) in items {
        input.extend([pos.to_bits(), deploy, dt.to_bits(), n]);
    }
    let out = u2f(&p.run(&ctx, "probe_gear_update", &input, 4, 1).unwrap());
    println!("gear_update: {out:?}");
    assert!(out[0] < 1.0, "{}", out[0]);
    assert_eq!(out[1], 1.0);
    assert!(out[2] > 0.0, "{}", out[2]);
    assert_eq!(out[3], 0.0);
}

//! Analytical checks of the RK4 integrator with J2 gravity: energy conservation
//! in orbit (required by the spec), closure of the Keplerian orbit
//! and convergence order 4.

use approx::assert_relative_eq;
use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use sim_core::{Loads, RigidBodyState, derivatives, rk4_step};
use sim_models::env::{Gravity, PointMassJ2};
use std::f64::consts::PI;

fn point(pos: Vector3<f64>, vel: Vector3<f64>) -> RigidBodyState {
    RigidBodyState {
        pos_i: pos,
        vel_i: vel,
        att_ib: UnitQuaternion::identity(),
        omega_b: Vector3::zeros(),
        prop_mass: 0.0,
    }
}

/// Integrates for `duration` seconds with step `dt` (last step shortened).
fn propagate(
    mut s: RigidBodyState,
    duration: f64,
    dt: f64,
    accel: impl Fn(&Vector3<f64>) -> Vector3<f64>,
) -> RigidBodyState {
    let inertia = Matrix3::identity();
    let f = |s: &RigidBodyState| {
        let loads = Loads {
            force_i: accel(&s.pos_i),
            torque_b: Vector3::zeros(),
            mdot: 0.0,
        };
        derivatives(s, 1.0, &inertia, &loads)
    };
    let n = (duration / dt).floor() as u64;
    for _ in 0..n {
        s = rk4_step(&s, dt, f);
    }
    let rest = duration - n as f64 * dt;
    if rest > 0.0 {
        s = rk4_step(&s, rest, f);
    }
    s
}

/// Specific energy `v^2/2 + U` with the J2 potential
/// `U = -mu/r + mu J2 Re^2 (3 sin^2(phi) - 1) / (2 r^3)`.
fn energy(g: &PointMassJ2, s: &RigidBodyState) -> f64 {
    let r = s.pos_i.norm();
    let s2 = (s.pos_i.z / r).powi(2);
    0.5 * s.vel_i.norm_squared() - g.mu / r
        + g.mu * g.j2 * g.re * g.re * (3.0 * s2 - 1.0) / (2.0 * r.powi(3))
}

/// Circular orbit at 400 km inclined 50 degrees, starting at the ascending
/// node. Returns the initial state and the Keplerian period.
fn leo(g: &PointMassJ2) -> (RigidBodyState, f64) {
    let r0 = g.re + 400e3;
    let inc = 50.0_f64.to_radians();
    let v0 = (g.mu / r0).sqrt();
    let s = point(
        Vector3::new(r0, 0.0, 0.0),
        Vector3::new(0.0, inc.cos(), inc.sin()) * v0,
    );
    (s, 2.0 * PI * (r0.powi(3) / g.mu).sqrt())
}

#[test]
fn orbit_conserves_energy_with_j2() {
    let g = PointMassJ2::EARTH;
    let (s0, period) = leo(&g);
    let e0 = energy(&g, &s0);
    let inertia = Matrix3::identity();
    let mut s = s0;
    let mut worst: f64 = 0.0;
    let mut r_dev: f64 = 0.0;
    // One period at dt = 1 s, checking the energy at every step.
    for _ in 0..period.ceil() as u64 {
        s = rk4_step(&s, 1.0, |s| {
            let loads = Loads {
                force_i: g.accel_i(&s.pos_i),
                torque_b: Vector3::zeros(),
                mdot: 0.0,
            };
            derivatives(s, 1.0, &inertia, &loads)
        });
        worst = worst.max(((energy(&g, &s) - e0) / e0).abs());
        r_dev = r_dev.max((s.pos_i.norm() - s0.pos_i.norm()).abs());
    }
    assert!(worst < 1e-9, "relative energy drift {worst:e}");
    // J2 is not negligible: during the orbit the radius oscillates by km
    // (sanity check that the term is active in the test).
    assert!(r_dev > 1000.0, "{r_dev}");
}

#[test]
fn kepler_orbit_closes_after_one_period() {
    let g = PointMassJ2 {
        j2: 0.0,
        ..PointMassJ2::EARTH
    };
    let (s0, period) = leo(&g);
    let s = propagate(s0, period, 1.0, |p| g.accel_i(p));
    let dp = (s.pos_i - s0.pos_i).norm();
    let dv = (s.vel_i - s0.vel_i).norm();
    assert!(dp < 1e-2, "position closure error {dp} m");
    assert!(dv < 1e-5, "velocity closure error {dv} m/s");
    assert_relative_eq!(energy(&g, &s), energy(&g, &s0), max_relative = 1e-12);
}

/// RK4 position error on a harmonic oscillator (omega = 1) after 10 s.
fn harmonic_error(dt: f64) -> f64 {
    let s0 = point(Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0));
    let t = 10.0;
    let s = propagate(s0, t, dt, |p| -p);
    let exact = Vector3::new(t.cos(), t.sin(), 0.0);
    (s.pos_i - exact).norm()
}

#[test]
fn rk4_is_fourth_order() {
    // Halving dt reduces the global error by 2^4 = 16. A scheme with a
    // wrong stage weight drops to order 1-2 (ratio 2-4) and fails.
    let e = [0.2, 0.1, 0.05].map(harmonic_error);
    for w in e.windows(2) {
        let ratio = w[0] / w[1];
        assert!((14.0..18.0).contains(&ratio), "ratio {ratio}, errors {e:?}");
    }
}

#[test]
fn rk4_is_fourth_order_on_kepler() {
    let g = PointMassJ2 {
        j2: 0.0,
        ..PointMassJ2::EARTH
    };
    let (s0, period) = leo(&g);
    let err = |dt: f64| (propagate(s0, period, dt, |p| g.accel_i(p)).pos_i - s0.pos_i).norm();
    let ratio = err(40.0) / err(20.0);
    assert!((14.0..18.0).contains(&ratio), "ratio {ratio}");
}

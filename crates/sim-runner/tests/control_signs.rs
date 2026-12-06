//! Cross-check of the FSW attitude controller against the simulator's own
//! thrust force and torque model (`sim_core::sim::thrust_loads`).

use fsw::control::AttitudeController;
use fsw::math::{Quat, Vec3};
use sim_core::sim::thrust_loads;

const T: f64 = 5e5;
const X: f64 = 14.0;
const IT: f64 = 3e6;

fn max_angle() -> f64 {
    5f64.to_radians()
}

fn up() -> Vec3 {
    Vec3::new(0.0, 0.0, 1.0)
}

/// Quaternion taking body +x onto +U.
fn up_q() -> Quat {
    Quat::from_rotvec(Vec3::new(0.0, -core::f64::consts::FRAC_PI_2, 0.0))
}

fn sim_torque(cmd: [f64; 2]) -> Vec3 {
    let (_, tau) = thrust_loads(T, cmd, X);
    Vec3::new(tau.x, tau.y, tau.z)
}

#[test]
fn gimbal_torque_opposes_rate() {
    for omega in [
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::new(0.0, -0.1, 0.0),
        Vec3::new(0.0, 0.0, 0.1),
        Vec3::new(0.0, 0.0, -0.1),
    ] {
        let mut c = AttitudeController::new();
        let cmd = c.command(up_q(), omega, up(), T, X, IT, max_angle());
        assert!(cmd[0] != 0.0 || cmd[1] != 0.0, "no command for {omega:?}");
        let tau = sim_torque(cmd);
        assert!(
            tau.dot(omega) < 0.0,
            "torque {tau:?} does not oppose {omega:?}"
        );
    }
}

#[test]
fn gimbal_torque_restores_tilt() {
    // Body +x tilted 3 degrees towards East from the vertical.
    let tilt = Quat::from_rotvec(Vec3::new(0.0, 3f64.to_radians(), 0.0)).mul(&up_q());
    let b_x = tilt.rotate(Vec3::new(1.0, 0.0, 0.0));
    assert!(b_x.x > 0.0);
    let mut c = AttitudeController::new();
    let mut cmd = [0.0; 2];
    for _ in 0..30 {
        cmd = c.command(tilt, Vec3::ZERO, up(), T, X, IT, max_angle());
    }
    let tau_n = tilt.rotate(sim_torque(cmd));
    assert!(tau_n.dot(b_x.cross(up())) > 0.0);
}

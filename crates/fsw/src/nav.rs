//! Navigation: error-state EKF fusing IMU, GNSS and radar altimeter.
//!
//! The nominal state `(p, v, q_nb, b_a, b_g)` lives in the pad ENU frame,
//! fixed to the Earth: `p` and `v` are position and Earth-relative velocity in
//! ENU, `q_nb` rotates body vectors into ENU, `b_a` and `b_g` are the
//! accelerometer and gyro biases in body axes. The 15×15 covariance `P`
//! describes the error state `[δp, δv, δθ, δb_a, δb_g]`, where `δθ` is the
//! attitude error in ENU (global, left error): `q_true = exp(δθ) ⊗ q_est`.
//!
//! Each IMU sample propagates the state and the covariance; GNSS and radar
//! give sequential scalar updates in Joseph form, gated on the normalized
//! innovation squared (NIS). Measurements are compared with the state brought
//! back to the measurement instant (latency compensation).
//!
//! The position is the CG's. The radar altimeter is mounted at the nozzle
//! exit plane (body x = 0), `cg_x` behind the CG along body +x: it measures
//! `h_radar = alt(p − cg_x · C_nb·x_b)`. The ground reference of the FSW
//! (`NavState::base_altitude`) is the foot plane of the deployed landing
//! gear, `foot_offset_m` further back: `alt(p − (cg_x + foot_offset_m) ·
//! C_nb·x_b)`. `cg_x` follows the propellant estimate of the caller
//! (`set_cg_x`).

use crate::config::FswConfig;
use crate::env::PadFrame;
use crate::math::{Mat3, Quat, Vec3};
use msgs::{GnssFix, ImuSample, MissionProfile, NavEstimate, RadarAltSample, TimeNs};

/// Size of the error state.
const N: usize = 15;
/// Offsets of the error-state blocks.
const IP: usize = 0;
const IV: usize = 3;
const ITH: usize = 6;
const IBA: usize = 9;
const IBG: usize = 12;

/// Initial accelerometer bias sigma, m/s^2.
const ACCEL_BIAS_SIGMA0: f64 = 0.02;
/// Initial gyro bias sigma, rad/s.
const GYRO_BIAS_SIGMA0: f64 = 5e-5;

/// Velocity process noise while coasting, m/s^2.
const Q_ACCEL_COAST: f64 = 0.05;
/// Velocity process noise while thrust is expected, m/s^2.
const Q_ACCEL_BURN: f64 = 0.2;
/// Velocity process noise on the first IMU sample after a thrust change
/// (step of specific force), m/s^2.
const Q_ACCEL_STEP: f64 = 3.0;
/// Attitude process noise, rad/s.
const Q_ATT: f64 = 2e-4;
/// Accelerometer bias random walk, m/s^2 per sqrt(s).
const Q_ACCEL_BIAS: f64 = 1e-4;
/// Gyro bias random walk, rad/s per sqrt(s).
const Q_GYRO_BIAS: f64 = 1e-6;

/// IMU plausibility limits: specific force (m/s^2) and angular rate (rad/s).
const IMU_MAX_SPECIFIC_FORCE: f64 = 160.0;
const IMU_MAX_RATE: f64 = 3.0;

/// GNSS measurement variances: position (m^2) and velocity ((m/s)^2).
const R_GNSS_POS: f64 = 4.0;
const R_GNSS_VEL: f64 = 0.01;
/// GNSS fixes farther than this from the pad are implausible, m.
const GNSS_MAX_DIST: f64 = 1e6;

/// Radar sigma: `RADAR_SIGMA_CONST + RADAR_SIGMA_FRAC · range`, m.
const RADAR_SIGMA_CONST: f64 = 0.5;
const RADAR_SIGMA_FRAC: f64 = 0.005;
/// Radar ranges below this are implausible, m.
const RADAR_MIN_RANGE: f64 = -5.0;

/// NIS gate of a scalar update.
pub const NIS_GATE: f64 = 23.9;

/// Maximum extrapolation of `state_at`, ns.
const MAX_EXTRAPOLATION_NS: u64 = 50_000_000;

/// Health limits: position sigma (m), attitude sigma (deg) and speed (m/s).
pub const HEALTHY_MAX_POS_SIGMA: f64 = 20.0;
pub const HEALTHY_MAX_ATT_SIGMA_DEG: f64 = 3.0;
/// Speed limit of the `Landing` profile (M1), m/s.
pub const HEALTHY_MAX_SPEED: f64 = 2000.0;
/// Speed limit of the `Rtls` profile (separation at up to about 1.4 km/s,
/// entry interface faster), m/s.
pub const HEALTHY_MAX_SPEED_RTLS: f64 = 3000.0;
/// Fraction of a marked specific-force step used as the velocity process
/// noise of the next sample (`mark_thrust_step`).
const THRUST_STEP_NOISE_FRAC: f64 = 0.2;

/// Navigation solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavState {
    pub t: TimeNs,
    /// Position in pad ENU, m.
    pub pos: Vec3,
    /// Earth-relative velocity in ENU axes, m/s.
    pub vel: Vec3,
    /// Body to ENU.
    pub q_nb: Quat,
    /// Accelerometer bias, body axes, m/s^2.
    pub accel_bias: Vec3,
    /// Gyro bias, body axes, rad/s.
    pub gyro_bias: Vec3,
    /// Bias-corrected specific force of the last IMU sample, body axes, m/s^2.
    pub f_body: Vec3,
    /// Angular rate relative to ENU of the last IMU sample, body axes, rad/s.
    pub omega_body: Vec3,
    /// Altitude of the CG above the reference sphere, m.
    pub altitude: f64,
    /// Altitude above the reference sphere of the base point (foot plane of
    /// the deployed landing gear, `foot_offset_m` below the nozzle exit
    /// plane), `cg_x + foot_offset_m` behind the CG along the body x axis, m.
    pub base_altitude: f64,
    /// Square root of the trace of the 3×3 position covariance, m.
    pub pos_sigma: f64,
    /// Square root of the trace of the 3×3 velocity covariance, m/s.
    pub vel_sigma: f64,
    /// Square root of the trace of the 3×3 attitude covariance, rad.
    pub att_sigma: f64,
}

/// Outcome of an IMU sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuReport {
    /// Time since the previous used sample (or the initial state), s.
    pub dt: f64,
    /// The sample propagated the filter.
    pub used: bool,
    /// The sample is not finite or out of the physical range.
    pub implausible: bool,
}

/// Outcome of a GNSS or radar measurement.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct UpdateReport {
    /// Scalar updates applied.
    pub used: u8,
    /// Scalar updates rejected by the NIS gate.
    pub rejected: u8,
    /// Sum of the scalar NIS computed before the gate (rejected ones
    /// included); 0 when the measurement is implausible or skipped.
    pub nis_sum: f64,
    /// The measurement is not finite or out of range, and was not used.
    pub implausible: bool,
}

/// Error-state covariance.
type Cov = [[f64; N]; N];

/// Error-state EKF.
#[derive(Clone, Debug)]
pub struct Navigator {
    pad: PadFrame,
    q_ecef_enu: Quat,
    /// Earth rate in ENU axes, rad/s.
    earth_rate: Vec3,
    /// Instant of the state (last used IMU sample, or the initial state).
    t: TimeNs,
    pos: Vec3,
    vel: Vec3,
    q_nb: Quat,
    accel_bias: Vec3,
    gyro_bias: Vec3,
    p: Cov,
    /// Navigation acceleration (ENU) of the last propagation.
    acc_n: Vec3,
    f_body: Vec3,
    omega_body: Vec3,
    burning: bool,
    /// The next propagation follows a change of `burning`.
    burn_step: bool,
    /// Velocity process noise of the next propagation after
    /// `mark_thrust_step`, m/s^2 (0 = none pending).
    thrust_step_q: f64,
    /// Health speed limit of the mission profile, m/s.
    max_speed: f64,
    rejects: u32,
    /// Distance of the CG from the nozzle exit plane (radar mount) along
    /// body +x, m.
    cg_x: f64,
    /// Foot plane behind the nozzle exit plane along body x, m.
    foot_offset: f64,
}

impl Navigator {
    /// Filter initialized from the handover state `cfg.init`, converted to
    /// pad ENU, with zero biases and a diagonal covariance.
    pub fn new(cfg: &FswConfig) -> Self {
        let pad = PadFrame::new(cfg.pad_lat_rad, cfg.pad_lon_rad);
        let q_ecef_enu = pad.q_ecef_enu();
        let init = &cfg.init;
        let q_nb = q_ecef_enu
            .conj()
            .mul(&Quat::from_array(init.q_ecef_b))
            .normalized();
        let mut p = [[0.0; N]; N];
        let blocks = [
            (IP, init.sigma_pos_m),
            (IV, init.sigma_vel_mps),
            (ITH, init.sigma_att_rad),
            (IBA, ACCEL_BIAS_SIGMA0),
            (IBG, GYRO_BIAS_SIGMA0),
        ];
        for (i0, sigma) in blocks {
            for (i, row) in p.iter_mut().enumerate().skip(i0).take(3) {
                row[i] = sigma * sigma;
            }
        }
        Navigator {
            pad,
            q_ecef_enu,
            earth_rate: pad.earth_rate_enu(),
            t: init.t,
            pos: pad.to_enu(Vec3::from_array(init.pos_ecef)),
            vel: pad.vec_to_enu(Vec3::from_array(init.vel_ecef)),
            q_nb,
            accel_bias: Vec3::ZERO,
            gyro_bias: Vec3::ZERO,
            p,
            acc_n: Vec3::ZERO,
            f_body: Vec3::ZERO,
            omega_body: Vec3::ZERO,
            burning: false,
            burn_step: false,
            thrust_step_q: 0.0,
            max_speed: match cfg.mission.profile {
                MissionProfile::Landing => HEALTHY_MAX_SPEED,
                MissionProfile::Rtls => HEALTHY_MAX_SPEED_RTLS,
            },
            rejects: 0,
            cg_x: cfg.vehicle.mass_props(init.prop_mass_kg).cg_x,
            foot_offset: cfg.vehicle.foot_offset_m,
        }
    }

    /// Propagates state and covariance to the sample instant. Samples not
    /// newer than the state (`dt <= 0`) and implausible samples (not finite,
    /// `|f| > 160 m/s^2` or `|ω| > 3 rad/s`) are skipped.
    pub fn on_imu(&mut self, s: &ImuSample) -> ImuReport {
        let dt = s.t.secs_since(self.t);
        let f_m = Vec3::from_array(s.accel_b);
        let w_m = Vec3::from_array(s.gyro_b);
        let plausible = vec_finite(f_m)
            && vec_finite(w_m)
            && f_m.norm() <= IMU_MAX_SPECIFIC_FORCE
            && w_m.norm() <= IMU_MAX_RATE;
        if dt <= 0.0 || !plausible {
            return ImuReport {
                dt,
                used: false,
                implausible: !plausible,
            };
        }

        let c_nb = self.q_nb.to_mat();
        let c_bn = c_nb.transpose();
        let f_b = f_m - self.accel_bias;
        let w_b = w_m - self.gyro_bias - c_bn.mul_vec(self.earth_rate);
        let f_n = c_nb.mul_vec(f_b);
        let a = f_n + self.pad.gravity_enu(self.pos) - self.earth_rate.cross(self.vel).scale(2.0);
        let v_old = self.vel;
        self.vel = v_old + a * dt;
        self.pos = self.pos + v_old * dt + a * (0.5 * dt * dt);
        self.q_nb = self.q_nb.mul(&Quat::from_rotvec(w_b * dt)).normalized();
        self.propagate_cov(&c_nb, f_n, dt);

        self.t = s.t;
        self.acc_n = a;
        self.f_body = f_b;
        self.omega_body = w_b;
        ImuReport {
            dt,
            used: true,
            implausible: false,
        }
    }

    /// `P ← Φ P Φᵀ + Q` with `Φ = I + F·dt`.
    fn propagate_cov(&mut self, c_nb: &Mat3, f_n: Vec3, dt: f64) {
        let sw = Mat3::skew(self.earth_rate);
        let mut phi = identity();
        add_block(&mut phi, IP, IV, &Mat3::IDENTITY, dt);
        add_block(&mut phi, IV, IV, &sw, -2.0 * dt);
        add_block(&mut phi, IV, ITH, &Mat3::skew(f_n), -dt);
        add_block(&mut phi, IV, IBA, c_nb, -dt);
        add_block(&mut phi, ITH, ITH, &sw, -dt);
        add_block(&mut phi, ITH, IBG, c_nb, -dt);
        let mut p = mul_abt(&mul(&phi, &self.p), &phi);

        let q_a = self.accel_process_noise();
        self.burn_step = false;
        self.thrust_step_q = 0.0;
        let q = [
            (IV, (q_a * dt) * (q_a * dt)),
            (ITH, (Q_ATT * dt) * (Q_ATT * dt)),
            (IBA, Q_ACCEL_BIAS * Q_ACCEL_BIAS * dt),
            (IBG, Q_GYRO_BIAS * Q_GYRO_BIAS * dt),
        ];
        for (i0, qi) in q {
            for (i, row) in p.iter_mut().enumerate().skip(i0).take(3) {
                row[i] += qi;
            }
        }
        symmetrize(&mut p);
        self.p = p;
    }

    /// GNSS fix: six scalar updates (position, then velocity) in ENU.
    pub fn on_gnss(&mut self, f: &GnssFix) -> UpdateReport {
        let z_p = Vec3::from_array(f.pos_ecef);
        let z_v = Vec3::from_array(f.vel_ecef);
        if !vec_finite(z_p) || !vec_finite(z_v) {
            return IMPLAUSIBLE;
        }
        let z_p = self.pad.to_enu(z_p).to_array();
        let z_v = self.pad.vec_to_enu(z_v).to_array();
        // Also false for a NaN distance.
        let near = Vec3::from_array(z_p).norm() <= GNSS_MAX_DIST;
        if !near {
            return IMPLAUSIBLE;
        }
        let lag = self.t.secs_since(f.t);
        if lag < 0.0 {
            return UpdateReport::default();
        }
        let mut rep = UpdateReport::default();
        for i in 0..3 {
            // State brought back to the measurement instant.
            let (p, v, a) = (
                self.pos.to_array(),
                self.vel.to_array(),
                self.acc_n.to_array(),
            );
            let pred = p[i] - v[i] * lag + 0.5 * a[i] * lag * lag;
            let mut h = [0.0; N];
            h[IP + i] = 1.0;
            h[IV + i] = -lag;
            self.scalar_update(&h, z_p[i] - pred, R_GNSS_POS, &mut rep);
        }
        for i in 0..3 {
            let (v, a) = (self.vel.to_array(), self.acc_n.to_array());
            let pred = v[i] - a[i] * lag;
            let mut h = [0.0; N];
            h[IV + i] = 1.0;
            self.scalar_update(&h, z_v[i] - pred, R_GNSS_VEL, &mut rep);
        }
        rep
    }

    /// Radar model at `lag` seconds before the state: predicted range
    /// (altitude of the nozzle exit plane, where the radar is mounted) and
    /// measurement row. With `n = C_nb·x_b` and `u` the local vertical at
    /// the nozzle, `∂h/∂δp = u`, `∂h/∂δv = −lag·u` and,
    /// with the left attitude error (`δn = δθ × n`),
    /// `∂h/∂δθ = −cg_x · (n × u)`. The attitude change over the latency is
    /// neglected.
    fn radar_model(&self, lag: f64) -> (f64, [f64; N]) {
        let p_m = self.pos - self.vel * lag;
        let nose = self.q_nb.rotate(Vec3::new(1.0, 0.0, 0.0));
        let base = p_m - nose.scale(self.cg_x);
        let pred = self.pad.altitude(base);
        let up = self.pad.vec_to_enu(self.pad.to_ecef(base).normalized());
        let d_att = nose.cross(up).scale(-self.cg_x);
        let mut h = [0.0; N];
        for (i, (u, a)) in up.to_array().into_iter().zip(d_att.to_array()).enumerate() {
            h[IP + i] = u;
            h[IV + i] = -lag * u;
            h[ITH + i] = a;
        }
        (pred, h)
    }

    /// Radar altimeter: one scalar update on the nozzle exit altitude above
    /// the sphere.
    pub fn on_radar(&mut self, r: &RadarAltSample) -> UpdateReport {
        let z = r.range_m;
        // Also false for NaN.
        let plausible = z.is_finite() && z >= RADAR_MIN_RANGE;
        if !plausible {
            return IMPLAUSIBLE;
        }
        let lag = self.t.secs_since(r.t);
        if lag < 0.0 {
            return UpdateReport::default();
        }
        let (pred, h) = self.radar_model(lag);
        let sigma = RADAR_SIGMA_CONST + RADAR_SIGMA_FRAC * z.max(0.0);
        let mut rep = UpdateReport::default();
        self.scalar_update(&h, z - pred, sigma * sigma, &mut rep);
        rep
    }

    /// Scalar update in Joseph form, gated on the NIS; on success the error
    /// is folded into the nominal state and reset.
    fn scalar_update(&mut self, h: &[f64; N], innov: f64, r: f64, rep: &mut UpdateReport) {
        let mut ph = [0.0; N];
        for (x, row) in ph.iter_mut().zip(self.p.iter()) {
            *x = dot(row, h);
        }
        let s = dot(h, &ph) + r;
        let nis = innov * innov / s;
        rep.nis_sum += nis;
        if nis.is_nan() || nis > NIS_GATE {
            rep.rejected = rep.rejected.saturating_add(1);
            self.rejects = self.rejects.saturating_add(1);
            return;
        }
        let k = ph.map(|x| x / s);
        // P ← (I − K H) P (I − K H)ᵀ + K R Kᵀ.
        let mut a = identity();
        for (row, ki) in a.iter_mut().zip(k.iter()) {
            for (x, hj) in row.iter_mut().zip(h.iter()) {
                *x -= ki * hj;
            }
        }
        let mut p = mul_abt(&mul(&a, &self.p), &a);
        for (row, ki) in p.iter_mut().zip(k.iter()) {
            for (x, kj) in row.iter_mut().zip(k.iter()) {
                *x += r * ki * kj;
            }
        }
        symmetrize(&mut p);
        self.p = p;
        self.inject(&k.map(|x| x * innov));
        rep.used = rep.used.saturating_add(1);
    }

    /// Folds the error estimate into the nominal state. The attitude is
    /// corrected on the left, consistently with `F`: `q ← exp(δθ) ⊗ q`.
    fn inject(&mut self, dx: &[f64; N]) {
        let block = |i: usize| Vec3::new(dx[i], dx[i + 1], dx[i + 2]);
        self.pos = self.pos + block(IP);
        self.vel = self.vel + block(IV);
        self.q_nb = Quat::from_rotvec(block(ITH)).mul(&self.q_nb).normalized();
        self.accel_bias = self.accel_bias + block(IBA);
        self.gyro_bias = self.gyro_bias + block(IBG);
    }

    /// Distance of the CG from the nozzle exit plane along body +x (`cg_x`
    /// of the mass model at the estimated propellant), m. Used by the base
    /// altitude and the radar model.
    pub fn set_cg_x(&mut self, cg_x: f64) {
        self.cg_x = cg_x;
    }

    /// `on`: thrust expected at the instant of the next IMU samples. A change
    /// inflates the velocity process noise of the first following sample.
    pub fn set_burning(&mut self, on: bool) {
        if on != self.burning {
            self.burning = on;
            self.burn_step = true;
        }
    }

    /// A change of the expected specific force by `df_mps2` (RTLS engine-set
    /// changes, from 1 to 3 engines and back): the next IMU sample uses the
    /// velocity process noise `max(Q_ACCEL_STEP, 0.2 |df|)`. Several marks
    /// before one sample keep the largest; a NaN step counts as
    /// `Q_ACCEL_STEP`. Never called in the `Landing` profile.
    pub fn mark_thrust_step(&mut self, df_mps2: f64) {
        let q = (THRUST_STEP_NOISE_FRAC * df_mps2.abs()).max(Q_ACCEL_STEP);
        self.thrust_step_q = self.thrust_step_q.max(q);
    }

    /// Velocity process noise of the next propagation, m/s^2: a marked
    /// thrust step, else `Q_ACCEL_STEP` after a change of `burning`, else
    /// the burn or coast value.
    fn accel_process_noise(&self) -> f64 {
        if self.thrust_step_q > 0.0 {
            self.thrust_step_q
        } else if self.burn_step {
            Q_ACCEL_STEP
        } else if self.burning {
            Q_ACCEL_BURN
        } else {
            Q_ACCEL_COAST
        }
    }

    /// State at the instant of the last IMU sample.
    pub fn state(&self) -> NavState {
        NavState {
            t: self.t,
            pos: self.pos,
            vel: self.vel,
            q_nb: self.q_nb,
            accel_bias: self.accel_bias,
            gyro_bias: self.gyro_bias,
            f_body: self.f_body,
            omega_body: self.omega_body,
            altitude: self.pad.altitude(self.pos),
            base_altitude: self.base_altitude(self.pos, self.q_nb),
            pos_sigma: self.block_sigma(IP),
            vel_sigma: self.block_sigma(IV),
            att_sigma: self.block_sigma(ITH),
        }
    }

    /// State extrapolated to `t` without touching the filter, with the last
    /// navigation acceleration and angular rate, over
    /// `Δ = clamp(t − state.t, 0, 50 ms)`. Sigmas are unchanged.
    pub fn state_at(&self, t: TimeNs) -> NavState {
        let mut s = self.state();
        let d_ns = t.0.saturating_sub(self.t.0).min(MAX_EXTRAPOLATION_NS);
        if d_ns == 0 {
            return s;
        }
        let d = d_ns as f64 * 1e-9;
        s.t = TimeNs(self.t.0 + d_ns);
        s.pos = self.pos + self.vel * d + self.acc_n * (0.5 * d * d);
        s.vel = self.vel + self.acc_n * d;
        s.q_nb = self
            .q_nb
            .mul(&Quat::from_rotvec(self.omega_body * d))
            .normalized();
        s.altitude = self.pad.altitude(s.pos);
        s.base_altitude = self.base_altitude(s.pos, s.q_nb);
        s
    }

    /// Altitude of the foot plane of a CG at `pos` with attitude `q_nb`, m.
    fn base_altitude(&self, pos: Vec3, q_nb: Quat) -> f64 {
        let nose = q_nb.rotate(Vec3::new(1.0, 0.0, 0.0));
        self.pad
            .altitude(pos - nose.scale(self.cg_x + self.foot_offset))
    }

    /// `state_at(t)` in ECEF.
    pub fn estimate_at(&self, t: TimeNs) -> NavEstimate {
        let s = self.state_at(t);
        NavEstimate {
            t: s.t,
            pos_ecef: self.pad.to_ecef(s.pos).to_array(),
            vel_ecef: self.pad.vec_to_ecef(s.vel).to_array(),
            q_ecef_b: self.q_ecef_enu.mul(&s.q_nb).to_array(),
        }
    }

    /// False if the state is not finite, `pos_sigma > 20 m`,
    /// `att_sigma > 3°` or `|v|` above the profile limit (`Landing`:
    /// `HEALTHY_MAX_SPEED` = 2000 m/s, `Rtls`: `HEALTHY_MAX_SPEED_RTLS` =
    /// 3000 m/s).
    pub fn healthy(&self) -> bool {
        let s = self.state();
        let finite = [s.pos, s.vel, s.accel_bias, s.gyro_bias]
            .into_iter()
            .all(vec_finite)
            && s.q_nb.to_array().iter().all(|x| x.is_finite())
            && s.vel_sigma.is_finite();
        // Written so that NaN fails every limit.
        finite
            && s.pos_sigma <= HEALTHY_MAX_POS_SIGMA
            && s.att_sigma <= HEALTHY_MAX_ATT_SIGMA_DEG.to_radians()
            && s.vel.norm() <= self.max_speed
    }

    /// Scalar updates rejected by the NIS gate since start.
    pub fn rejects(&self) -> u32 {
        self.rejects
    }

    pub fn pad(&self) -> &PadFrame {
        &self.pad
    }

    /// Square root of the trace of the 3×3 diagonal block at `i0`.
    fn block_sigma(&self, i0: usize) -> f64 {
        libm::sqrt(self.p[i0][i0] + self.p[i0 + 1][i0 + 1] + self.p[i0 + 2][i0 + 2])
    }
}

const IMPLAUSIBLE: UpdateReport = UpdateReport {
    used: 0,
    rejected: 0,
    nis_sum: 0.0,
    implausible: true,
};

fn vec_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn dot(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn identity() -> Cov {
    let mut m = [[0.0; N]; N];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// `a · b`.
fn mul(a: &Cov, b: &Cov) -> Cov {
    let mut c = [[0.0; N]; N];
    for (ci, ai) in c.iter_mut().zip(a.iter()) {
        for (j, x) in ci.iter_mut().enumerate() {
            *x = ai.iter().zip(b.iter()).map(|(aik, bk)| aik * bk[j]).sum();
        }
    }
    c
}

/// `a · bᵀ`.
fn mul_abt(a: &Cov, b: &Cov) -> Cov {
    let mut c = [[0.0; N]; N];
    for (ci, ai) in c.iter_mut().zip(a.iter()) {
        for (x, bj) in ci.iter_mut().zip(b.iter()) {
            *x = dot(ai, bj);
        }
    }
    c
}

/// Adds `k · b` to the 3×3 block of `m` at row `r0`, column `c0`.
fn add_block(m: &mut Cov, r0: usize, c0: usize, b: &Mat3, k: f64) {
    for (row, brow) in m[r0..r0 + 3].iter_mut().zip(b.m.iter()) {
        for (x, bx) in row[c0..c0 + 3].iter_mut().zip(brow.iter()) {
            *x += k * bx;
        }
    }
}

/// `P ← (P + Pᵀ) / 2`.
fn symmetrize(p: &mut Cov) {
    let t = *p;
    for (i, row) in p.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = 0.5 * (t[i][j] + t[j][i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LateralLaw, MissionConfig, booster};
    use msgs::NavInit;

    const DEG: f64 = core::f64::consts::PI / 180.0;
    const T0_NS: u64 = 1_000_000_000;

    fn pad() -> PadFrame {
        PadFrame::new(28.5 * DEG, -80.6 * DEG)
    }

    fn t_s(s: f64) -> TimeNs {
        TimeNs::from_secs_f64(s)
    }

    /// Body +x on +U, +y on E, +z on N.
    fn up_q() -> Quat {
        let (e, n, u) = (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        Quat::from_mat(&Mat3::from_cols(u, e, n))
    }

    /// Navigator from an exact handover at `p`, `v`, `q_nb` (ENU), at t = 1 s,
    /// with sigmas 3 m, 0.3 m/s and 0.5°.
    fn nav_at(p: Vec3, v: Vec3, q_nb: Quat) -> Navigator {
        nav_profile(p, v, q_nb, MissionProfile::Landing)
    }

    /// `nav_at` flying the mission profile `profile`.
    fn nav_profile(p: Vec3, v: Vec3, q_nb: Quat, profile: MissionProfile) -> Navigator {
        let pad = pad();
        let init = NavInit {
            t: TimeNs(T0_NS),
            pos_ecef: pad.to_ecef(p).to_array(),
            vel_ecef: pad.vec_to_ecef(v).to_array(),
            q_ecef_b: pad.q_ecef_enu().mul(&q_nb).to_array(),
            prop_mass_kg: 4000.0,
            sigma_pos_m: 3.0,
            sigma_vel_mps: 0.3,
            sigma_att_rad: 0.5 * DEG,
            sigma_prop_kg: 50.0,
        };
        Navigator::new(&FswConfig {
            vehicle: booster(),
            pad_lat_rad: 28.5 * DEG,
            pad_lon_rad: -80.6 * DEG,
            init,
            lateral: LateralLaw::Cascade,
            mission: MissionConfig {
                profile,
                ..MissionConfig::LANDING
            },
        })
    }

    /// GNSS fix of the ENU state `p`, `v` at `t`.
    fn fix(pad: &PadFrame, t: TimeNs, p: Vec3, v: Vec3) -> GnssFix {
        GnssFix {
            t,
            pos_ecef: pad.to_ecef(p).to_array(),
            vel_ecef: pad.vec_to_ecef(v).to_array(),
        }
    }

    /// IMU sample of a body with attitude `q_nb`, fixed relative to ENU, with
    /// navigation acceleration `a` at rest at `p`: `f_b = C_bn·(a − g_n)`,
    /// `ω_b = C_bn·Ω_n`.
    fn imu_for(pad: &PadFrame, t: TimeNs, q_nb: Quat, p: Vec3, a: Vec3) -> ImuSample {
        let c_bn = q_nb.to_mat().transpose();
        ImuSample {
            t,
            accel_b: c_bn.mul_vec(a - pad.gravity_enu(p)).to_array(),
            gyro_b: c_bn.mul_vec(pad.earth_rate_enu()).to_array(),
        }
    }

    /// Rotation vector of a unit quaternion (shortest rotation).
    fn rotvec(q: Quat) -> Vec3 {
        let q = if q.w < 0.0 {
            Quat::from_array(q.to_array().map(|x| -x))
        } else {
            q
        };
        let u = Vec3::new(q.x, q.y, q.z);
        let s = u.norm();
        if s == 0.0 {
            return Vec3::ZERO;
        }
        u.scale(2.0 * libm::atan2(s, q.w) / s)
    }

    fn vec_bits(v: Vec3) -> [u64; 3] {
        v.to_array().map(f64::to_bits)
    }

    fn assert_same_bits(a: &NavState, b: &NavState) {
        assert_eq!(a.t, b.t);
        for (x, y) in [
            (a.pos, b.pos),
            (a.vel, b.vel),
            (a.accel_bias, b.accel_bias),
            (a.gyro_bias, b.gyro_bias),
            (a.f_body, b.f_body),
            (a.omega_body, b.omega_body),
        ] {
            assert_eq!(vec_bits(x), vec_bits(y));
        }
        assert_eq!(
            a.q_nb.to_array().map(f64::to_bits),
            b.q_nb.to_array().map(f64::to_bits)
        );
        for (x, y) in [
            (a.altitude, b.altitude),
            (a.pos_sigma, b.pos_sigma),
            (a.vel_sigma, b.vel_sigma),
            (a.att_sigma, b.att_sigma),
        ] {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    fn vec_finite(v: Vec3) -> bool {
        v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
    }

    #[test]
    fn gnss_latency_is_compensated() {
        let (p, v) = (Vec3::new(0.0, 0.0, 3000.0), Vec3::new(0.0, 0.0, -300.0));
        let mut nav = nav_at(p, v, up_q());
        let pad = *nav.pad();
        // Measured 50 ms before the state: the vehicle was 15 m higher.
        let rep = nav.on_gnss(&fix(&pad, t_s(0.95), Vec3::new(0.0, 0.0, 3015.0), v));
        assert_eq!((rep.used, rep.rejected, rep.implausible), (6, 0, false));
        assert!((nav.state().pos - p).norm() < 0.05, "{:?}", nav.state().pos);
        assert!((nav.state().vel - v).norm() < 1e-6);
    }

    #[test]
    fn outlier_gnss_rejected_and_counted() {
        let (p, v) = (Vec3::new(0.0, 0.0, 3000.0), Vec3::new(0.0, 0.0, -300.0));
        let mut nav = nav_at(p, v, up_q());
        let pad = *nav.pad();
        let x0 = nav.state().pos.x;
        let rep = nav.on_gnss(&fix(&pad, TimeNs(T0_NS), p + Vec3::new(200.0, 0.0, 0.0), v));
        assert!(rep.rejected >= 1);
        assert_eq!(rep.used + rep.rejected, 6);
        assert!((nav.state().pos.x - x0).abs() < 1e-9);
        assert_eq!(nav.rejects(), rep.rejected as u32);
        // The rejected NIS is part of the sum: 200² / (9 + 4).
        assert!(rep.nis_sum > 200.0 * 200.0 / 13.0 * 0.999);
    }

    #[test]
    fn radar_update_reduces_vertical_sigma() {
        let p = Vec3::new(0.0, 0.0, 50.0);
        let mut nav = nav_at(p, Vec3::ZERO, up_q());
        // The radar measures the nozzle exit altitude, `foot_offset_m`
        // above the foot plane.
        let nozzle = nav.state().base_altitude + booster().foot_offset_m;
        // No IMU: the state stays at t = 1 s, measurements are older.
        for i in 0..20u64 {
            let r = nav.on_radar(&RadarAltSample {
                t: TimeNs(T0_NS - (20 - i) * 5_000_000),
                range_m: nozzle,
            });
            assert_eq!((r.used, r.rejected, r.implausible), (1, 0, false));
        }
        let sz = libm::sqrt(nav.p[IP + 2][IP + 2]);
        assert!(sz < 0.25, "{sz}");
        assert!(sz > 0.1, "{sz}");
        // Horizontal sigma is untouched.
        assert!((libm::sqrt(nav.p[IP][IP]) - 3.0).abs() < 1e-9);
        assert!((nav.state().pos - p).norm() < 1e-6);
    }

    #[test]
    fn duplicate_imu_timestamp_is_skipped() {
        let p = Vec3::new(0.0, 0.0, 100.0);
        let mut nav = nav_at(p, Vec3::ZERO, up_q());
        let pad = *nav.pad();
        let s = imu_for(&pad, t_s(1.01), up_q(), p, Vec3::ZERO);
        let r1 = nav.on_imu(&s);
        assert!(r1.used && !r1.implausible);
        assert!((r1.dt - 0.01).abs() < 1e-12);
        let before = nav.state();
        let r2 = nav.on_imu(&s);
        assert!(!r2.used && !r2.implausible);
        assert_eq!(r2.dt, 0.0);
        assert_same_bits(&nav.state(), &before);
        // An older sample is skipped too.
        let old = imu_for(&pad, t_s(1.005), up_q(), p, Vec3::ZERO);
        assert!(!nav.on_imu(&old).used);
        assert_same_bits(&nav.state(), &before);
    }

    #[test]
    fn nan_sample_is_implausible_and_state_stays_finite() {
        let (p, v) = (Vec3::new(0.0, 0.0, 3000.0), Vec3::new(0.0, 0.0, -300.0));
        let mut nav = nav_at(p, v, up_q());
        let pad = *nav.pad();
        assert!(
            nav.on_imu(&imu_for(&pad, t_s(1.01), up_q(), p, Vec3::ZERO))
                .used
        );
        let before = nav.state();

        let mut bad = imu_for(&pad, t_s(1.02), up_q(), p, Vec3::ZERO);
        bad.accel_b[0] = f64::NAN;
        let r = nav.on_imu(&bad);
        assert!(r.implausible && !r.used);
        let mut big = imu_for(&pad, t_s(1.02), up_q(), p, Vec3::ZERO);
        big.accel_b = [161.0, 0.0, 0.0];
        assert!(nav.on_imu(&big).implausible);
        let mut spin = imu_for(&pad, t_s(1.02), up_q(), p, Vec3::ZERO);
        spin.gyro_b = [0.0, 3.1, 0.0];
        assert!(nav.on_imu(&spin).implausible);
        let mut inf_gyro = imu_for(&pad, t_s(1.02), up_q(), p, Vec3::ZERO);
        inf_gyro.gyro_b[2] = f64::INFINITY;
        assert!(nav.on_imu(&inf_gyro).implausible);

        let g = nav.on_gnss(&GnssFix {
            t: t_s(1.0),
            pos_ecef: [f64::INFINITY, 0.0, 0.0],
            vel_ecef: [0.0; 3],
        });
        assert_eq!(
            g,
            UpdateReport {
                used: 0,
                rejected: 0,
                nis_sum: 0.0,
                implausible: true
            }
        );
        let far = nav.on_gnss(&fix(&pad, t_s(1.0), Vec3::new(0.0, 2e6, 0.0), v));
        assert!(far.implausible && far.used == 0 && far.nis_sum == 0.0);
        for range_m in [f64::NAN, f64::INFINITY, -6.0] {
            let r = nav.on_radar(&RadarAltSample {
                t: t_s(1.0),
                range_m,
            });
            assert!(r.implausible && r.used == 0 && r.rejected == 0 && r.nis_sum == 0.0);
        }
        assert_eq!(nav.rejects(), 0);

        let s = nav.state();
        assert_same_bits(&s, &before);
        for x in [
            s.pos,
            s.vel,
            s.accel_bias,
            s.gyro_bias,
            s.f_body,
            s.omega_body,
        ] {
            assert!(vec_finite(x));
        }
        assert!(s.q_nb.to_array().iter().all(|x| x.is_finite()));
        assert!(s.altitude.is_finite() && s.pos_sigma.is_finite());
        assert!(s.vel_sigma.is_finite() && s.att_sigma.is_finite());
        assert!(nav.healthy());
    }

    #[test]
    fn measurement_newer_than_state_is_skipped() {
        let (p, v) = (Vec3::new(0.0, 0.0, 3000.0), Vec3::new(0.0, 0.0, -300.0));
        let mut nav = nav_at(p, v, up_q());
        let pad = *nav.pad();
        let before = nav.state();
        let g = nav.on_gnss(&fix(&pad, t_s(1.01), p + Vec3::new(5.0, 0.0, 0.0), v));
        assert_eq!(g, UpdateReport::default());
        let r = nav.on_radar(&RadarAltSample {
            t: t_s(1.01),
            range_m: 2990.0,
        });
        assert_eq!(r, UpdateReport::default());
        assert_same_bits(&nav.state(), &before);
    }

    #[test]
    fn stationary_vehicle_stays_put() {
        let p = Vec3::new(0.0, 0.0, 100.0);
        let q = Quat::from_rotvec(Vec3::new(0.3, -0.2, 0.5));
        let mut nav = nav_at(p, Vec3::ZERO, q);
        let pad = *nav.pad();
        for k in 1..=6000u64 {
            let t = TimeNs(T0_NS + k * 10_000_000);
            assert!(nav.on_imu(&imu_for(&pad, t, q, p, Vec3::ZERO)).used);
            if k % 10 == 0 {
                let r = nav.on_gnss(&fix(&pad, t, p, Vec3::ZERO));
                assert_eq!(r.rejected, 0);
            }
        }
        let s = nav.state();
        assert!((s.pos - p).norm() < 0.5, "{:?}", s.pos);
        assert!(s.vel.norm() < 0.05, "{:?}", s.vel);
        let e = rotvec(s.q_nb.mul(&q.conj())).norm();
        assert!(e < 0.1 * DEG, "{}", e / DEG);
        assert!(nav.healthy());
        assert_eq!(nav.rejects(), 0);
    }

    #[test]
    fn tilt_error_converges_without_moving_roll() {
        let pad = pad();
        let q_true = up_q();
        let c_nb = q_true.to_mat();
        let f_b = Vec3::new(12.0, 0.0, 0.0);
        let w = pad.earth_rate_enu();
        let gyro_b = c_nb.transpose().mul_vec(w);
        let (mut p, mut v) = (Vec3::new(0.0, 0.0, 3000.0), Vec3::new(0.0, 0.0, -60.0));
        let east = Vec3::new(1.0, 0.0, 0.0);
        // Known tilt error of 1° about East.
        let q_init = Quat::from_rotvec(east.scale(DEG)).mul(&q_true);
        let mut nav = nav_at(p, v, q_init);
        let dt = 0.01;
        for k in 1..=3000u64 {
            let t = TimeNs(T0_NS + k * 10_000_000);
            // Truth, with the same equations as the filter.
            let a = c_nb.mul_vec(f_b) + pad.gravity_enu(p) - w.cross(v).scale(2.0);
            let v_old = v;
            v = v_old + a * dt;
            p = p + v_old * dt + a * (0.5 * dt * dt);
            let r = nav.on_imu(&ImuSample {
                t,
                accel_b: f_b.to_array(),
                gyro_b: gyro_b.to_array(),
            });
            assert!(r.used);
            if k % 10 == 0 {
                assert_eq!(nav.on_gnss(&fix(&pad, t, p, v)).rejected, 0);
            }
        }
        let e = rotvec(nav.state().q_nb.mul(&q_true.conj()));
        assert!(e.x.abs() < 0.1 * DEG, "e_E {}", e.x / DEG);
        assert!(e.y.abs() < 0.1 * DEG, "e_N {}", e.y / DEG);
        assert!(e.z.abs() < 0.01 * DEG, "e_U {}", e.z / DEG);
        assert!(nav.healthy());
    }

    #[test]
    fn state_at_extrapolates_last_imu() {
        let p = Vec3::new(0.0, 0.0, 500.0);
        let mut nav = nav_at(p, Vec3::new(1.0, -2.0, -30.0), up_q());
        let pad = *nav.pad();
        let a_cmd = Vec3::new(0.5, -0.3, 2.0);
        for k in 1..=5u64 {
            let t = TimeNs(T0_NS + k * 10_000_000);
            assert!(nav.on_imu(&imu_for(&pad, t, up_q(), p, a_cmd)).used);
        }
        let s = nav.state();
        let a = nav.acc_n;
        // Nearly the commanded acceleration (Coriolis and gravity gradient
        // aside).
        assert!((a - a_cmd).norm() < 1e-2, "{a:?}");
        let x = nav.state_at(TimeNs(s.t.0 + 10_000_000));
        assert_eq!(x.t, TimeNs(s.t.0 + 10_000_000));
        let want = s.pos + s.vel * 0.01 + a * (0.5 * 1e-4);
        assert!((x.pos - want).norm() < 1e-9);
        assert!((x.vel - (s.vel + a * 0.01)).norm() < 1e-9);
        let q_want = s.q_nb.mul(&Quat::from_rotvec(s.omega_body * 0.01));
        assert!(rotvec(x.q_nb.mul(&q_want.conj())).norm() < 1e-12);
        assert!((x.altitude - pad.altitude(x.pos)).abs() < 1e-9);
        assert_eq!(
            (x.pos_sigma, x.vel_sigma, x.att_sigma),
            (s.pos_sigma, s.vel_sigma, s.att_sigma)
        );
        assert_same_bits(&nav.state(), &s);
        assert_same_bits(&nav.state_at(TimeNs(s.t.0 - 10_000_000)), &s);
        // The extrapolation is clamped at 50 ms.
        assert_eq!(
            nav.state_at(TimeNs(s.t.0 + 1_000_000_000)).t,
            TimeNs(s.t.0 + 50_000_000)
        );
    }

    #[test]
    fn estimate_is_ecef_of_state() {
        let p = Vec3::new(30.0, -40.0, 800.0);
        let q = Quat::from_rotvec(Vec3::new(0.1, 0.2, -0.3)).mul(&up_q());
        let mut nav = nav_at(p, Vec3::new(2.0, 1.0, -80.0), q);
        let pad = *nav.pad();
        for k in 1..=3u64 {
            let t = TimeNs(T0_NS + k * 10_000_000);
            assert!(
                nav.on_imu(&imu_for(&pad, t, q, p, Vec3::new(0.0, 0.0, 5.0)))
                    .used
            );
        }
        let t = TimeNs(T0_NS + 37_000_000);
        let s = nav.state_at(t);
        let e = nav.estimate_at(t);
        assert_eq!(e.t, s.t);
        assert!((Vec3::from_array(e.pos_ecef) - pad.to_ecef(s.pos)).norm() < 1e-9);
        assert!((Vec3::from_array(e.vel_ecef) - pad.vec_to_ecef(s.vel)).norm() < 1e-9);
        let q_want = pad.q_ecef_enu().mul(&s.q_nb).to_array();
        for (a, b) in e.q_ecef_b.iter().zip(q_want.iter()) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    #[test]
    fn thrust_change_inflates_velocity_noise_once() {
        // Two identical filters, one of which sees the thrust changes: the
        // difference of their velocity variances is the process noise alone.
        let p = Vec3::new(0.0, 0.0, 1000.0);
        let mut a = nav_at(p, Vec3::ZERO, up_q());
        let mut b = a.clone();
        let pad = *a.pad();
        let dt: f64 = 0.01;
        let q = |qa: f64| (qa * dt) * (qa * dt);
        let mut k = 0u64;
        let mut step = |a: &mut Navigator, b: &mut Navigator| {
            k += 1;
            let s = imu_for(&pad, TimeNs(T0_NS + k * 10_000_000), up_q(), p, Vec3::ZERO);
            let d0 = b.p[IV][IV] - a.p[IV][IV];
            assert!(a.on_imu(&s).used && b.on_imu(&s).used);
            b.p[IV][IV] - a.p[IV][IV] - d0
        };
        assert_eq!(step(&mut a, &mut b), 0.0);
        b.set_burning(true);
        let jump = step(&mut a, &mut b);
        assert!((jump - (q(3.0) - q(0.05))).abs() < 1e-12, "{jump}");
        let burn = step(&mut a, &mut b);
        assert!((burn - (q(0.2) - q(0.05))).abs() < 1e-12, "{burn}");
        // Repeating the same value is not a change.
        b.set_burning(true);
        let burn2 = step(&mut a, &mut b);
        assert!((burn2 - (q(0.2) - q(0.05))).abs() < 1e-12, "{burn2}");
        b.set_burning(false);
        let off = step(&mut a, &mut b);
        assert!((off - (q(3.0) - q(0.05))).abs() < 1e-12, "{off}");
    }

    #[test]
    fn healthy_limits() {
        let p = Vec3::new(0.0, 0.0, 1000.0);
        let nav = nav_at(p, Vec3::ZERO, up_q());
        assert!(nav.healthy());
        let mut fast = nav.clone();
        fast.vel = Vec3::new(0.0, 0.0, -2001.0);
        assert!(!fast.healthy());
        let mut lost = nav.clone();
        lost.p[IP][IP] = 21.0 * 21.0;
        assert!(!lost.healthy());
        let mut tumbling = nav.clone();
        tumbling.p[ITH][ITH] = (3.1 * DEG) * (3.1 * DEG);
        assert!(!tumbling.healthy());
        let mut nan = nav.clone();
        nan.pos.y = f64::NAN;
        assert!(!nan.healthy());
    }

    #[test]
    fn healthy_speed_limit_is_per_profile() {
        let p = Vec3::new(0.0, 0.0, 50000.0);
        let v = Vec3::new(-1500.0, 0.0, 2000.0);
        assert_eq!(v.norm(), 2500.0);
        let landing = nav_profile(p, v, up_q(), MissionProfile::Landing);
        let rtls = nav_profile(p, v, up_q(), MissionProfile::Rtls);
        assert!(!landing.healthy());
        assert!(rtls.healthy());
        // Both limits are inclusive and NaN still fails.
        let mut at = nav_profile(
            p,
            Vec3::new(0.0, 0.0, 2000.0),
            up_q(),
            MissionProfile::Landing,
        );
        assert!(at.healthy());
        at.vel.z = 2000.5;
        assert!(!at.healthy());
        let mut r = rtls.clone();
        r.vel = Vec3::new(0.0, 0.0, HEALTHY_MAX_SPEED_RTLS);
        assert!(r.healthy());
        r.vel.z = 3000.5;
        assert!(!r.healthy());
        r.vel.z = f64::NAN;
        assert!(!r.healthy());
        assert_eq!(HEALTHY_MAX_SPEED, 2000.0);
        assert_eq!(HEALTHY_MAX_SPEED_RTLS, 3000.0);
    }

    #[test]
    fn thrust_step_noise_scales() {
        // As `thrust_change_inflates_velocity_noise_once`: the difference of
        // the velocity variances of two filters is the process noise alone.
        let p = Vec3::new(0.0, 0.0, 1000.0);
        let mut a = nav_at(p, Vec3::ZERO, up_q());
        let mut b = a.clone();
        let pad = *a.pad();
        let dt: f64 = 0.01;
        let q = |qa: f64| (qa * dt) * (qa * dt);
        let mut k = 0u64;
        let mut step = |a: &mut Navigator, b: &mut Navigator| {
            k += 1;
            let s = imu_for(&pad, TimeNs(T0_NS + k * 10_000_000), up_q(), p, Vec3::ZERO);
            let d0 = b.p[IV][IV] - a.p[IV][IV];
            assert!(a.on_imu(&s).used && b.on_imu(&s).used);
            b.p[IV][IV] - a.p[IV][IV] - d0
        };
        b.mark_thrust_step(48.0);
        assert!((b.accel_process_noise() - 9.6).abs() < 1e-12);
        let big = step(&mut a, &mut b);
        assert!((big - (q(9.6) - q(0.05))).abs() < 1e-12, "{big}");
        // Used once.
        assert_eq!(b.accel_process_noise(), Q_ACCEL_COAST);
        let none = step(&mut a, &mut b);
        assert!(none.abs() < 1e-12, "{none}");
        // Small steps use the Q_ACCEL_STEP floor, the sign does not matter.
        b.mark_thrust_step(-5.0);
        assert_eq!(b.accel_process_noise(), 3.0);
        let small = step(&mut a, &mut b);
        assert!((small - (q(3.0) - q(0.05))).abs() < 1e-12, "{small}");
        // The largest of several marks wins; NaN counts as the floor.
        b.mark_thrust_step(f64::NAN);
        assert_eq!(b.accel_process_noise(), 3.0);
        b.mark_thrust_step(48.0);
        b.mark_thrust_step(5.0);
        assert!((b.accel_process_noise() - 9.6).abs() < 1e-12);
        // A marked step also covers a simultaneous change of `burning`.
        b.set_burning(true);
        assert!((b.accel_process_noise() - 9.6).abs() < 1e-12);
        step(&mut a, &mut b);
        assert_eq!(b.accel_process_noise(), Q_ACCEL_BURN);
    }

    /// cg_x of the handover propellant of `nav_at` (4000 kg).
    fn cg_x0() -> f64 {
        booster().mass_props(4000.0).cg_x
    }

    #[test]
    fn state_reports_base_altitude() {
        // Nose up: the base (foot plane) is cg_x + foot_offset_m below the
        // CG.
        let p = Vec3::new(0.0, 0.0, 100.0);
        let mut nav = nav_at(p, Vec3::ZERO, up_q());
        let s = nav.state();
        assert!((s.altitude - 100.0).abs() < 1e-6, "{}", s.altitude);
        assert!(
            (s.base_altitude - (100.0 - (cg_x0() + 0.5))).abs() < 1e-6,
            "{}",
            s.base_altitude
        );
        // The offset follows the cg_x set by the caller.
        nav.set_cg_x(14.0);
        assert!((nav.state().base_altitude - (86.0 - 0.5)).abs() < 1e-6);
        assert!((nav.state_at(t_s(1.0)).base_altitude - (86.0 - 0.5)).abs() < 1e-6);
        // Tilted by 30 degrees: the base is (cg_x + foot_offset_m)·cos(30°)
        // below the CG.
        let tilt = Quat::from_rotvec(Vec3::new(30.0 * DEG, 0.0, 0.0)).mul(&up_q());
        let nav = nav_at(p, Vec3::ZERO, tilt);
        let want = 100.0 - (cg_x0() + 0.5) * libm::cos(30.0 * DEG);
        assert!((nav.state().base_altitude - want).abs() < 1e-3);
    }

    #[test]
    fn radar_measures_nozzle_altitude() {
        let (p, v) = (Vec3::new(0.0, 0.0, 300.0), Vec3::new(0.0, 0.0, -50.0));
        // A range equal to the nozzle exit altitude agrees with the state:
        // the radar stays at the nozzle, the foot plane is 0.5 m lower.
        let mut nav = nav_at(p, v, up_q());
        let nozzle = 300.0 - cg_x0();
        let r = nav.on_radar(&RadarAltSample {
            t: TimeNs(T0_NS),
            range_m: nozzle,
        });
        assert_eq!((r.used, r.rejected), (1, 0));
        assert!(r.nis_sum < 1e-6, "{}", r.nis_sum);
        assert!((nav.state().pos - p).norm() < 1e-6);
        let base = nav.state().base_altitude;
        assert!((base - (nozzle - 0.5)).abs() < 0.05, "{base}");
        // Repeated unbiased nozzle readings keep the foot-plane estimate
        // unbiased.
        let mut nav = nav_at(p, Vec3::ZERO, up_q());
        for i in 0..20u64 {
            let r = nav.on_radar(&RadarAltSample {
                t: TimeNs(T0_NS - (20 - i) * 5_000_000),
                range_m: nozzle,
            });
            assert_eq!((r.used, r.rejected), (1, 0));
        }
        let base = nav.state().base_altitude;
        assert!((base - (nozzle - 0.5)).abs() < 0.05, "{base}");
        // The CG altitude read as a range is cg_x too high: the estimate
        // moves up.
        let mut nav = nav_at(p, v, up_q());
        nav.on_radar(&RadarAltSample {
            t: TimeNs(T0_NS),
            range_m: 300.0,
        });
        assert!(nav.state().pos.z > p.z + 1.0, "{:?}", nav.state().pos);
    }

    #[test]
    fn radar_jacobian_matches_finite_differences() {
        // Tilted vehicle: the base altitude depends on the attitude.
        let q = Quat::from_rotvec(Vec3::new(0.2, -0.15, 0.1)).mul(&up_q());
        let (p, v) = (Vec3::new(30.0, -20.0, 400.0), Vec3::new(3.0, -2.0, -60.0));
        let nav = nav_at(p, v, q);
        let lag = 0.01;
        let (pred, h) = nav.radar_model(lag);
        let eps = 1e-5;
        for i in 0..9 {
            let mut x = nav.clone();
            let mut dx = [0.0; N];
            dx[i] = eps;
            x.inject(&dx);
            let (pred_x, _) = x.radar_model(lag);
            let num = (pred_x - pred) / eps;
            assert!(
                (num - h[i]).abs() < 1e-3 * (1.0 + h[i].abs()),
                "column {i}: numeric {num}, analytic {}",
                h[i]
            );
        }
        // The attitude columns are not all zero for a tilted vehicle.
        assert!(h[ITH..ITH + 3].iter().any(|x| x.abs() > 0.1), "{h:?}");
    }
}

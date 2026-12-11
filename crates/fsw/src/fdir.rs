//! Fault detection (FDIR): sensor, thrust, guidance and navigation monitors.
//!
//! [`FaultMonitor`] receives every delivered sensor sample with the report of
//! the navigation filter, plus one [`CycleCheck`] per FSW step, in every mode
//! (Abort included). Each monitor sets one bit of `msgs::fault`; the bits are
//! latched and only accumulate, so a monitor may add bits after the Abort.
//! After touchdown the FSW freezes the monitor ([`FaultMonitor::freeze`]):
//! the code keeps its bits but no new bit is latched.
//!
//! Windows are fixed-size ring buffers (no allocation). The NIS windows are
//! consecutive, non-overlapping blocks: the NIS is summed, compared when the
//! block is full, then the sum restarts from zero.
//!
//! A sample is *received* when it is delivered and plausible
//! (`!implausible`), whether the NIS gate accepted it or not: rejected
//! measurements count for the timeouts and also enter the NIS sums.
//!
//! False-alarm budget. The probability quoted for every statistical threshold
//! is the probability of a false alarm per run (up to 40 s, consistent
//! filter, exact χ² tail). Total of the statistical monitors: about
//! 1.75e-4 per run (< 2e-4, i.e. 0.02 %). The non-statistical monitors
//! (thrust, propellant, stop prediction, IMU dynamics, navigation health) are
//! verified by the nominal mini-campaign of Task 10
//! (`nominal_false_alarm_budget`, 200 runs: no bit in any run).

use crate::config::FswConfig;
use crate::nav::{ImuReport, UpdateReport};
use msgs::{FswMode, GnssFix, ImuSample, RadarAltSample, TimeNs, fault};

// --- Stuck sensors ----------------------------------------------------------

/// `IMU_ACCEL_STUCK` / `IMU_GYRO_STUCK`: accel / gyro vector bitwise
/// identical over this many consecutive samples. False alarm per run ~0
/// (continuous noise).
pub const IMU_STUCK_SAMPLES: u32 = 5;
/// `GNSS_STUCK`: position bitwise identical over this many consecutive
/// fixes. False alarm per run ~0.
pub const GNSS_STUCK_FIXES: u32 = 3;
/// `RADAR_STUCK`: range bitwise identical over this many consecutive
/// samples. False alarm per run ~0.
pub const RADAR_STUCK_SAMPLES: u32 = 3;
/// `RADAR_STUCK` also when at least `RADAR_REJECT_MAX` of the last
/// `RADAR_REJECT_WINDOW` samples are rejected by the gate. False alarm per
/// run < 1e-20 (gate 23.9 at 1 dof: 1.0e-6 per sample).
pub const RADAR_REJECT_WINDOW: usize = 20;
pub const RADAR_REJECT_MAX: usize = 5;

// --- Noisy sensors ----------------------------------------------------------

/// `IMU_NOISY`: per-axis second difference `d = x_k − 2x_{k−1} + x_{k−2}`; a
/// sample counts when at least one tested axis has `|d| > K·σ_d`. Accel
/// `σ_d` (m/s^2) = √6 · 0.01.
pub const IMU_NOISE_SIGMA_D_ACCEL: f64 = 0.0245;
/// Gyro `σ_d` (rad/s) = √6 · 1e-4.
pub const IMU_NOISE_SIGMA_D_GYRO: f64 = 2.45e-4;
/// Threshold of `|d|` in units of `σ_d`.
pub const IMU_NOISE_K_SIGMA: f64 = 5.0;
/// `IMU_NOISY` when at least `IMU_NOISE_MAX` of the last
/// `IMU_NOISE_WINDOW` tested samples count. Samples with `blank` are skipped;
/// with `burning` accel x (moved by the throttle) is not tested. False alarm
/// per run < 1e-9 in theory; with the vehicle dynamics: mini-campaign.
pub const IMU_NOISE_WINDOW: usize = 50;
pub const IMU_NOISE_MAX: usize = 25;
/// Blanking of the IMU noise test after every change of the expected thrust
/// state (ignition at minimum throttle, shutdown), s.
pub const THRUST_TRANSITION_BLANK_S: f64 = 0.2;

/// `GNSS_NOISY`: sum of the NIS of `GNSS_NIS_BLOCK` fixes (6 scalars each,
/// 120 dof) above `GNSS_NIS_MAX`. False alarm per run: 20 blocks × 6.3e-6 =
/// 1.3e-4.
pub const GNSS_NIS_BLOCK: u32 = 20;
pub const GNSS_NIS_MAX: f64 = 200.0;
/// `GNSS_NOISY` also when at least `GNSS_REJECT_MAX` of the last
/// `GNSS_REJECT_WINDOW` scalars are rejected. False alarm per run < 1e-20.
pub const GNSS_REJECT_WINDOW: usize = 60;
pub const GNSS_REJECT_MAX: usize = 10;

/// `RADAR_NOISY`: sum of the NIS of `RADAR_NIS_BLOCK` samples (40 dof) above
/// `RADAR_NIS_MAX`. False alarm per run: 20 blocks × 2.3e-6 = 4.5e-5.
pub const RADAR_NIS_BLOCK: u32 = 40;
pub const RADAR_NIS_MAX: f64 = 95.0;

// --- Thrust -----------------------------------------------------------------

/// Time constant of the thrust-ratio low-pass filter, s.
pub const THRUST_RATIO_TAU_S: f64 = 0.2;
/// The ratio is updated only above this expected thrust, N.
pub const THRUST_RATIO_MIN_EXPECTED_N: f64 = 1000.0;
/// `THRUST_DEFICIT`: filtered ratio below this value ...
pub const THRUST_RATIO_MIN: f64 = 0.85;
/// ... for this long without interruption, s ...
pub const THRUST_LOW_PERSIST_S: f64 = 0.3;
/// ... armed this long after the first `thrust_detected`, s. False alarm per
/// run: mini-campaign.
pub const THRUST_ARM_DELAY_S: f64 = 0.3;
/// `THRUST_DEFICIT` also when Ignition lasts more than `ignition_delay_s` plus
/// this margin without `thrust_detected`, s. False alarm per run:
/// mini-campaign.
pub const IGNITION_DETECT_MARGIN_S: f64 = 0.5;

// --- Guidance feasibility ---------------------------------------------------

/// `GUIDANCE_INFEASIBLE`: the full-throttle stop prediction is checked from
/// this time after ignition, s ...
pub const H_STOP_ARM_S: f64 = 1.0;
/// ... and fails below this altitude, m ...
pub const H_STOP_MIN_M: f64 = -10.0;
/// ... for this long without interruption, s. False alarm per run:
/// mini-campaign.
pub const H_STOP_PERSIST_S: f64 = 0.5;
/// `GUIDANCE_INFEASIBLE` in LandingBurn when `prop_est <= −k·sigma_prop`, or
/// `prop_est <= 0` with the filtered thrust ratio below `THRUST_RATIO_MIN`.
/// The estimate at zero alone never aborts: while the measured thrust holds it
/// is an estimation error. False alarm per run: mini-campaign.
pub const PROP_SIGMA_LIMIT: f64 = 3.0;

// --- Timeouts ---------------------------------------------------------------

/// `SENSOR_TIMEOUT`: gap between received samples at or above these values,
/// s (Plan 2: an IMU gap "of 30 ms or more" is flagged; at 100 Hz that is two
/// samples missing in a row). Gaps are compared in whole nanoseconds, so the
/// boundary is exact. False alarm per run ~0.
pub const IMU_TIMEOUT_S: f64 = 0.03;
pub const GNSS_TIMEOUT_S: f64 = 0.5;
pub const RADAR_TIMEOUT_S: f64 = 0.5;
/// The radar timeout is armed after the first valid measurement and only
/// below this estimated altitude, m.
pub const RADAR_TIMEOUT_MAX_ALT_M: f64 = 4900.0;
/// A gap still open at a step is at least `now − last − margin`: the newest
/// sample available at a step is up to one delivery latency (GNSS 50 ms)
/// plus one FSW cycle (10 ms) old. Catches a sensor that stops delivering.
pub const TIMEOUT_OPEN_GAP_MARGIN_S: f64 = 0.06;

/// Low-pass filter of the measured / expected thrust ratio:
/// `α = 1 − exp(−dt/τ)` with `τ = THRUST_RATIO_TAU_S`, updated only when the
/// expected thrust exceeds `THRUST_RATIO_MIN_EXPECTED_N` (otherwise the value
/// holds). Starts at 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustRatioFilter {
    value: f64,
}

impl Default for ThrustRatioFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThrustRatioFilter {
    pub const fn new() -> Self {
        ThrustRatioFilter { value: 1.0 }
    }

    /// Updates with the measured and expected thrust (N) over `dt` seconds
    /// and returns the filtered ratio. A non-finite measurement is ignored.
    pub fn update(&mut self, measured_thrust: f64, expected_thrust: f64, dt: f64) -> f64 {
        if expected_thrust > THRUST_RATIO_MIN_EXPECTED_N && measured_thrust.is_finite() {
            let alpha = 1.0 - libm::exp(-dt.max(0.0) / THRUST_RATIO_TAU_S);
            self.value += alpha * (measured_thrust / expected_thrust - self.value);
        }
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

/// Per-cycle inputs of the non-sensor monitors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CycleCheck {
    /// Step instant.
    pub now: TimeNs,
    /// Mode in force during the step (before the mode update).
    pub mode: FswMode,
    /// Time since the ignition command, s (`None` before ignition).
    pub since_ignition_s: Option<f64>,
    /// Filtered measured / expected thrust ratio.
    pub thrust_ratio: f64,
    pub thrust_detected: bool,
    /// Stop altitude predicted at full throttle from the current state, m.
    pub h_stop_full: f64,
    /// Propellant estimate, kg (may be negative).
    pub prop_est: f64,
    pub nav_healthy: bool,
    /// Estimated altitude of the base point (radar mount, landing-gear
    /// contact point), m.
    pub altitude: f64,
}

/// Ring buffer of the last `N` flags with their count.
#[derive(Clone, Copy, Debug)]
struct CountWindow<const N: usize> {
    flags: [bool; N],
    next: usize,
    count: usize,
}

impl<const N: usize> CountWindow<N> {
    const fn new() -> Self {
        CountWindow {
            flags: [false; N],
            next: 0,
            count: 0,
        }
    }

    /// Pushes `flag` (dropping the oldest once full) and returns the count of
    /// set flags in the window.
    fn push(&mut self, flag: bool) -> usize {
        let old = core::mem::replace(&mut self.flags[self.next], flag);
        self.count = self.count + usize::from(flag) - usize::from(old);
        self.next = (self.next + 1) % N;
        self.count
    }
}

/// Consecutive, non-overlapping blocks of NIS values.
#[derive(Clone, Copy, Debug)]
struct NisBlock {
    sum: f64,
    n: u32,
}

impl NisBlock {
    const fn new() -> Self {
        NisBlock { sum: 0.0, n: 0 }
    }

    /// Adds `nis`; when `size` values are in, returns whether their sum
    /// exceeds `limit` (a NaN sum also exceeds) and restarts.
    fn push(&mut self, nis: f64, size: u32, limit: f64) -> bool {
        self.sum += nis;
        self.n += 1;
        if self.n < size {
            return false;
        }
        let exceeded = self.sum > limit || self.sum.is_nan();
        *self = NisBlock::new();
        exceeded
    }
}

/// Run length of bitwise-identical values.
#[derive(Clone, Copy, Debug)]
struct RunLength<const K: usize> {
    last: Option<[u64; K]>,
    run: u32,
}

impl<const K: usize> RunLength<K> {
    const fn new() -> Self {
        RunLength { last: None, run: 0 }
    }

    /// Pushes `v` and returns how many consecutive values (this one included)
    /// are bitwise identical.
    fn push(&mut self, v: [f64; K]) -> u32 {
        let bits = v.map(f64::to_bits);
        self.run = if self.last == Some(bits) {
            self.run.saturating_add(1)
        } else {
            1
        };
        self.last = Some(bits);
        self.run
    }
}

/// Instant of the last received sample of a sensor, for the gap checks.
#[derive(Clone, Copy, Debug)]
struct Gap {
    last: Option<TimeNs>,
}

impl Gap {
    const fn new() -> Self {
        Gap { last: None }
    }

    /// Delivered sample at `t`: true if the gap from the last received sample
    /// is at least `limit`. A received sample moves the reference forward.
    fn on_sample(&mut self, t: TimeNs, received: bool, limit: f64) -> bool {
        let gap = self.last.is_some_and(|l| gap_ns(t, l) >= secs_to_ns(limit));
        if received {
            self.last = Some(self.last.map_or(t, |l| l.max(t)));
        }
        gap
    }

    /// True if the gap still open at `now`, less the margin, is at least
    /// `limit` (armed after the first received sample).
    fn open(&self, now: TimeNs, limit: f64) -> bool {
        self.last.is_some_and(|l| {
            gap_ns(now, l) - secs_to_ns(TIMEOUT_OPEN_GAP_MARGIN_S) >= secs_to_ns(limit)
        })
    }
}

/// `t − earlier` in nanoseconds (negative if `t` is earlier).
fn gap_ns(t: TimeNs, earlier: TimeNs) -> i128 {
    i128::from(t.0) - i128::from(earlier.0)
}

/// A timeout constant in whole nanoseconds (nearest).
fn secs_to_ns(s: f64) -> i128 {
    i128::from(TimeNs::from_secs_f64(s).0)
}

/// Fault monitors. See the module documentation.
#[derive(Clone, Debug)]
pub struct FaultMonitor {
    code: u32,
    ignition_delay_s: f64,
    sigma_prop_kg: f64,
    // IMU.
    accel_run: RunLength<3>,
    gyro_run: RunLength<3>,
    /// Last two used samples `[accel, gyro]`, newest first, for `d`.
    imu_hist: [Option<[f64; 6]>; 2],
    imu_noise: CountWindow<IMU_NOISE_WINDOW>,
    imu_gap: Gap,
    // GNSS.
    gnss_run: RunLength<3>,
    gnss_nis: NisBlock,
    gnss_rejects: CountWindow<GNSS_REJECT_WINDOW>,
    gnss_gap: Gap,
    // Radar.
    radar_run: RunLength<1>,
    radar_nis: NisBlock,
    radar_rejects: CountWindow<RADAR_REJECT_WINDOW>,
    radar_gap: Gap,
    /// Estimated altitude of the last cycle (arms the radar timeout).
    altitude: f64,
    // Cycle monitors.
    first_thrust: Option<TimeNs>,
    thrust_low_since: Option<TimeNs>,
    h_stop_low_since: Option<TimeNs>,
    /// After touchdown: no new bit is latched.
    frozen: bool,
}

impl FaultMonitor {
    /// Uses `vehicle.ignition_delay_s` and `init.sigma_prop_kg`.
    pub fn new(cfg: &FswConfig) -> Self {
        FaultMonitor {
            code: fault::NONE,
            ignition_delay_s: cfg.vehicle.ignition_delay_s,
            sigma_prop_kg: cfg.init.sigma_prop_kg,
            accel_run: RunLength::new(),
            gyro_run: RunLength::new(),
            imu_hist: [None; 2],
            imu_noise: CountWindow::new(),
            imu_gap: Gap::new(),
            gnss_run: RunLength::new(),
            gnss_nis: NisBlock::new(),
            gnss_rejects: CountWindow::new(),
            gnss_gap: Gap::new(),
            radar_run: RunLength::new(),
            radar_nis: NisBlock::new(),
            radar_rejects: CountWindow::new(),
            radar_gap: Gap::new(),
            altitude: f64::NAN,
            first_thrust: None,
            thrust_low_since: None,
            h_stop_low_since: None,
            frozen: false,
        }
    }

    fn set(&mut self, bit: u32, cond: bool) {
        if cond && !self.frozen {
            self.code |= bit;
        }
    }

    /// After touchdown: no new bit is latched. The vehicle is on the pad
    /// with the engine off; the monitors keep running, but the contact
    /// transient (accelerometer spike, radar below its minimum range, thrust
    /// gone) must not become a fault. Bits latched before stay.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Delivered IMU sample with its report. `blank`: inside the blanking
    /// after a thrust transition; `burning`: thrust expected at the sample.
    /// Stuck and noise checks use the samples that propagated the filter.
    pub fn on_imu(&mut self, s: &ImuSample, r: &ImuReport, blank: bool, burning: bool) {
        let gap = self.imu_gap.on_sample(s.t, !r.implausible, IMU_TIMEOUT_S);
        self.set(fault::SENSOR_TIMEOUT, gap);
        if !r.used {
            return;
        }
        let accel_run = self.accel_run.push(s.accel_b);
        let gyro_run = self.gyro_run.push(s.gyro_b);
        self.set(fault::IMU_ACCEL_STUCK, accel_run >= IMU_STUCK_SAMPLES);
        self.set(fault::IMU_GYRO_STUCK, gyro_run >= IMU_STUCK_SAMPLES);

        let [a0, a1, a2] = s.accel_b;
        let [g0, g1, g2] = s.gyro_b;
        let x = [a0, a1, a2, g0, g1, g2];
        if let [Some(x1), Some(x2)] = self.imu_hist
            && !blank
        {
            // While burning, accel x follows the throttle: not tested.
            let first_axis = usize::from(burning);
            let counts = (first_axis..6).any(|i| {
                let sigma_d = if i < 3 {
                    IMU_NOISE_SIGMA_D_ACCEL
                } else {
                    IMU_NOISE_SIGMA_D_GYRO
                };
                let d = x[i] - 2.0 * x1[i] + x2[i];
                libm::fabs(d) > IMU_NOISE_K_SIGMA * sigma_d
            });
            let n = self.imu_noise.push(counts);
            self.set(fault::IMU_NOISY, n >= IMU_NOISE_MAX);
        }
        self.imu_hist = [Some(x), self.imu_hist[0]];
    }

    /// Delivered GNSS fix with its report.
    pub fn on_gnss(&mut self, f: &GnssFix, r: &UpdateReport) {
        let gap = self.gnss_gap.on_sample(f.t, !r.implausible, GNSS_TIMEOUT_S);
        self.set(fault::SENSOR_TIMEOUT, gap);
        if r.implausible {
            return;
        }
        let run = self.gnss_run.push(f.pos_ecef);
        self.set(fault::GNSS_STUCK, run >= GNSS_STUCK_FIXES);
        if r.used == 0 && r.rejected == 0 {
            return;
        }
        let mut noisy = self.gnss_nis.push(r.nis_sum, GNSS_NIS_BLOCK, GNSS_NIS_MAX);
        let scalars = core::iter::repeat_n(true, usize::from(r.rejected))
            .chain(core::iter::repeat_n(false, usize::from(r.used)));
        for rejected in scalars {
            noisy |= self.gnss_rejects.push(rejected) >= GNSS_REJECT_MAX;
        }
        self.set(fault::GNSS_NOISY, noisy);
    }

    /// Delivered radar sample with its report.
    pub fn on_radar(&mut self, s: &RadarAltSample, r: &UpdateReport) {
        let armed = self.altitude < RADAR_TIMEOUT_MAX_ALT_M;
        let gap = self
            .radar_gap
            .on_sample(s.t, !r.implausible, RADAR_TIMEOUT_S);
        self.set(fault::SENSOR_TIMEOUT, armed && gap);
        if r.implausible {
            return;
        }
        let run = self.radar_run.push([s.range_m]);
        self.set(fault::RADAR_STUCK, run >= RADAR_STUCK_SAMPLES);
        if r.used == 0 && r.rejected == 0 {
            return;
        }
        let rejects = self.radar_rejects.push(r.rejected > 0);
        self.set(fault::RADAR_STUCK, rejects >= RADAR_REJECT_MAX);
        let noisy = self
            .radar_nis
            .push(r.nis_sum, RADAR_NIS_BLOCK, RADAR_NIS_MAX);
        self.set(fault::RADAR_NOISY, noisy);
    }

    /// Thrust, propellant, stop prediction, navigation health and open
    /// sensor gaps, once per step.
    pub fn on_cycle(&mut self, c: &CycleCheck) {
        let now = c.now;
        self.altitude = c.altitude;
        let burn_mode = matches!(c.mode, FswMode::Ignition | FswMode::LandingBurn);

        // Timeouts of a sensor that stopped delivering.
        let radar_armed = c.altitude < RADAR_TIMEOUT_MAX_ALT_M;
        let open = self.imu_gap.open(now, IMU_TIMEOUT_S)
            || self.gnss_gap.open(now, GNSS_TIMEOUT_S)
            || (radar_armed && self.radar_gap.open(now, RADAR_TIMEOUT_S));
        self.set(fault::SENSOR_TIMEOUT, open);

        self.set(fault::NAV_DIVERGENCE, !c.nav_healthy);

        // Thrust: ratio armed after the first detection, ignition timeout.
        if burn_mode && c.thrust_detected && self.first_thrust.is_none() {
            self.first_thrust = Some(now);
        }
        let armed = self
            .first_thrust
            .is_some_and(|t0| now.secs_since(t0) >= THRUST_ARM_DELAY_S);
        let low = burn_mode && armed && c.thrust_ratio < THRUST_RATIO_MIN;
        let low_for = persist(&mut self.thrust_low_since, low, now);
        self.set(fault::THRUST_DEFICIT, low_for >= THRUST_LOW_PERSIST_S);
        let ignition_timeout = c.mode == FswMode::Ignition
            && !c.thrust_detected
            && c.since_ignition_s
                .is_some_and(|s| s > self.ignition_delay_s + IGNITION_DETECT_MARGIN_S);
        self.set(fault::THRUST_DEFICIT, ignition_timeout);

        // Guidance feasibility: stop prediction and propellant.
        let stop_low = burn_mode
            && c.since_ignition_s.is_some_and(|s| s >= H_STOP_ARM_S)
            && c.h_stop_full < H_STOP_MIN_M;
        let stop_low_for = persist(&mut self.h_stop_low_since, stop_low, now);
        let prop_out = c.mode == FswMode::LandingBurn
            && (c.prop_est <= -PROP_SIGMA_LIMIT * self.sigma_prop_kg
                || (c.prop_est <= 0.0 && c.thrust_ratio < THRUST_RATIO_MIN));
        self.set(
            fault::GUIDANCE_INFEASIBLE,
            stop_low_for >= H_STOP_PERSIST_S || prop_out,
        );
    }

    /// Fault bitmask (latched).
    pub fn code(&self) -> u32 {
        self.code
    }
}

/// How long `cond` has held without interruption at `now` (s); negative
/// when `cond` is false.
fn persist(since: &mut Option<TimeNs>, cond: bool, now: TimeNs) -> f64 {
    if !cond {
        *since = None;
        return -1.0;
    }
    now.secs_since(*since.get_or_insert(now))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LateralLaw, MissionConfig, booster};
    use msgs::NavInit;
    use msgs::fault::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    /// Nominal IMU noise used by the tests: accel m/s^2, gyro rad/s (1σ).
    const ACCEL_NOISE: f64 = 0.01;
    const GYRO_NOISE: f64 = 1e-4;
    /// 100 Hz.
    const IMU_DT_NS: u64 = 10_000_000;

    fn cfg() -> FswConfig {
        FswConfig {
            vehicle: booster(),
            pad_lat_rad: 28.5f64.to_radians(),
            pad_lon_rad: -80.6f64.to_radians(),
            init: NavInit {
                t: TimeNs(0),
                pos_ecef: [0.0; 3],
                vel_ecef: [0.0; 3],
                q_ecef_b: [1.0, 0.0, 0.0, 0.0],
                prop_mass_kg: 4000.0,
                sigma_pos_m: 3.0,
                sigma_vel_mps: 0.3,
                sigma_att_rad: 0.5f64.to_radians(),
                sigma_prop_kg: 50.0,
            },
            lateral: LateralLaw::Cascade,
            mission: MissionConfig::LANDING,
        }
    }

    fn monitor() -> FaultMonitor {
        FaultMonitor::new(&cfg())
    }

    fn rng(seed: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(seed)
    }

    fn gauss(r: &mut ChaCha8Rng, sigma: f64) -> f64 {
        let z: f64 = StandardNormal.sample(r);
        sigma * z
    }

    fn ms(k: u64) -> TimeNs {
        TimeNs(k * 1_000_000)
    }

    fn secs(s: f64) -> TimeNs {
        TimeNs::from_secs_f64(s)
    }

    const IMU_OK: ImuReport = ImuReport {
        dt: 0.01,
        used: true,
        implausible: false,
    };

    /// Noisy IMU sample number `k` (100 Hz) around a constant specific force.
    fn noisy_imu(r: &mut ChaCha8Rng, k: u64, factor: f64) -> ImuSample {
        let base = [9.81, 0.1, -0.2];
        let mut a = [0.0; 3];
        let mut g = [0.0; 3];
        for i in 0..3 {
            a[i] = base[i] + gauss(r, factor * ACCEL_NOISE);
            g[i] = 1e-3 + gauss(r, factor * GYRO_NOISE);
        }
        ImuSample {
            t: TimeNs(k * IMU_DT_NS),
            accel_b: a,
            gyro_b: g,
        }
    }

    fn fix(k: u64) -> GnssFix {
        GnssFix {
            t: ms(100 * k),
            pos_ecef: [1000.0 + k as f64, 2.0, 3.0],
            vel_ecef: [10.0, 0.0, -0.5 * k as f64],
        }
    }

    fn gnss_report(rejected: u8, nis_sum: f64) -> UpdateReport {
        UpdateReport {
            used: 6 - rejected,
            rejected,
            nis_sum,
            implausible: false,
        }
    }

    fn radar(k: u64, range_m: f64) -> RadarAltSample {
        RadarAltSample {
            t: ms(50 * k),
            range_m,
        }
    }

    /// Radar report with the gate decision consistent with `nis`.
    fn radar_report(nis: f64) -> UpdateReport {
        let rejected = u8::from(nis > crate::nav::NIS_GATE);
        UpdateReport {
            used: 1 - rejected,
            rejected,
            nis_sum: nis,
            implausible: false,
        }
    }

    /// Cycle with every monitor quiet.
    fn quiet(now: TimeNs, mode: FswMode) -> CycleCheck {
        CycleCheck {
            now,
            mode,
            since_ignition_s: None,
            thrust_ratio: 1.0,
            thrust_detected: false,
            h_stop_full: 100.0,
            prop_est: 3000.0,
            nav_healthy: true,
            altitude: 5500.0,
        }
    }

    #[test]
    fn imu_stuck_after_five_identical() {
        let mut m = monitor();
        let s = |k: u64| ImuSample {
            t: TimeNs(k * IMU_DT_NS),
            accel_b: [9.81, 0.1, -0.2],
            gyro_b: [1e-3, 2e-3, 3e-3],
        };
        for k in 1..=4 {
            m.on_imu(&s(k), &IMU_OK, false, false);
            assert_eq!(m.code(), 0, "sample {k}");
        }
        m.on_imu(&s(5), &IMU_OK, false, false);
        assert_eq!(m.code() & 0x0003, 0x0003);
        assert_eq!(m.code() & !0x0003, 0);
    }

    #[test]
    fn gnss_stuck_after_three_identical() {
        let mut m = monitor();
        // Same position, different velocity and time.
        let f = |k: u64| GnssFix {
            t: ms(100 * k),
            vel_ecef: [10.0, 0.0, -0.5 * k as f64],
            ..fix(1)
        };
        let rep = gnss_report(0, 6.0);
        for k in 1..=2 {
            m.on_gnss(&f(k), &rep);
            assert_eq!(m.code(), 0, "fix {k}");
        }
        m.on_gnss(&f(3), &rep);
        assert_ne!(m.code() & GNSS_STUCK, 0);
    }

    #[test]
    fn radar_stuck_and_reject_ratio() {
        let mut m = monitor();
        for k in 1..=2 {
            m.on_radar(&radar(k, 1234.5), &radar_report(1.0));
            assert_eq!(m.code(), 0, "sample {k}");
        }
        m.on_radar(&radar(3, 1234.5), &radar_report(1.0));
        assert_eq!(m.code(), RADAR_STUCK);

        // 5 rejected over the last 20 (spread out), then 4.
        for (n_rej, expect) in [(5, RADAR_STUCK), (4, 0)] {
            let mut m = monitor();
            for k in 0..20u64 {
                let nis = if k % 4 == 0 && k / 4 < n_rej {
                    30.0
                } else {
                    1.0
                };
                m.on_radar(&radar(k, 1000.0 - k as f64), &radar_report(nis));
            }
            assert_eq!(m.code(), expect, "{n_rej} rejected");
        }
    }

    #[test]
    fn imu_noise_window() {
        let mut m = monitor();
        let mut r = rng(1);
        let mut k = 0;
        while k < 1000 {
            m.on_imu(&noisy_imu(&mut r, k, 1.0), &IMU_OK, false, false);
            k += 1;
        }
        assert_eq!(m.code(), 0);
        let start = k;
        while m.code() == 0 && k < start + 100 {
            m.on_imu(&noisy_imu(&mut r, k, 10.0), &IMU_OK, false, false);
            k += 1;
        }
        assert_eq!(m.code(), IMU_NOISY);
        assert!(k - start <= 30, "{} samples", k - start);
    }

    #[test]
    fn imu_noise_ignores_accel_x_while_burning() {
        for (burning, expect) in [(true, 0), (false, IMU_NOISY)] {
            let mut m = monitor();
            let mut r = rng(2);
            for k in 0..1000 {
                let mut s = noisy_imu(&mut r, k, 1.0);
                if (k / 2) % 2 == 1 {
                    s.accel_b[0] += 0.3;
                }
                m.on_imu(&s, &IMU_OK, false, burning);
            }
            assert_eq!(m.code(), expect, "burning {burning}");
        }
    }

    #[test]
    fn imu_noise_blanked_on_thrust_transitions() {
        let mut m = monitor();
        let mut r = rng(3);
        // Step of 20 m/s^2 at sample 100 (shutdown), blank for 0.2 s.
        for k in 0..400 {
            let mut s = noisy_imu(&mut r, k, 1.0);
            if k >= 100 {
                s.accel_b[0] -= 20.0;
            }
            let blank = (100..120).contains(&k);
            m.on_imu(&s, &IMU_OK, blank, false);
        }
        assert_eq!(m.code(), 0);
    }

    #[test]
    fn gnss_noise_nis_window() {
        let mut m = monitor();
        let mut r = rng(4);
        let chi2_6 = |r: &mut ChaCha8Rng| (0..6).map(|_| gauss(r, 1.0).powi(2)).sum::<f64>();
        let mut k = 0;
        while k < 200 {
            m.on_gnss(&fix(k), &gnss_report(0, chi2_6(&mut r)));
            k += 1;
        }
        assert_eq!(m.code(), 0);
        let start = k;
        while m.code() == 0 && k < start + 100 {
            m.on_gnss(&fix(k), &gnss_report(0, 100.0 * chi2_6(&mut r)));
            k += 1;
        }
        assert_eq!(m.code(), GNSS_NOISY);
        assert!(k - start <= 20, "{} fixes", k - start);
    }

    #[test]
    fn gnss_reject_ratio() {
        // One rejected scalar per fix: 10 consecutive fixes put 10 rejected
        // scalars in the last 60; with 9 the window never reaches 10.
        for (n_rej, expect) in [(10, GNSS_NOISY), (9, 0)] {
            let mut m = monitor();
            for k in 0..40u64 {
                let rej = u8::from(k >= 5 && k < 5 + n_rej);
                m.on_gnss(&fix(k), &gnss_report(rej, 5.0));
            }
            assert_eq!(m.code(), expect, "{n_rej} rejected");
        }
    }

    #[test]
    fn radar_noise_window() {
        let mut m = monitor();
        let mut r = rng(5);
        let mut k = 0;
        while k < 80 {
            let nis = gauss(&mut r, 1.0).powi(2);
            m.on_radar(&radar(k, 3000.0 - k as f64), &radar_report(nis));
            k += 1;
        }
        assert_eq!(m.code(), 0);
        let start = k;
        while m.code() & RADAR_NOISY == 0 && k < start + 100 {
            let nis = 25.0 * gauss(&mut r, 1.0).powi(2);
            m.on_radar(&radar(k, 3000.0 - k as f64), &radar_report(nis));
            k += 1;
        }
        assert_ne!(m.code() & RADAR_NOISY, 0);
        assert!(k - start <= 40, "{} samples", k - start);
    }

    /// True throttle of the ignition transient: off for 0.2 s, then from 0.4
    /// towards 0.8 with τ = 0.1 s.
    fn ignition_profile(t: f64) -> f64 {
        if t < 0.2 - 1e-9 {
            0.0
        } else {
            0.8 - 0.4 * libm::exp(-(t - 0.2) / 0.1)
        }
    }

    #[test]
    fn thrust_ratio_filter_ignition_transient() {
        let p = booster();
        let t_min = p.thrust(p.min_throttle, 0.0);
        let dt = 0.01;
        // Expected thrust taken at t_{k-1}, t_k and t_{k+1}.
        for shift in [-1i64, 0, 1] {
            let mut f = ThrustRatioFilter::new();
            assert_eq!(f.value(), 1.0);
            let mut m = monitor();
            let mut mode = FswMode::Ignition;
            let mut min = f64::INFINITY;
            for k in 0..300i64 {
                let t = k as f64 * dt;
                let measured = p.thrust(ignition_profile(t), 0.0);
                let expected = p.thrust(ignition_profile((k + shift) as f64 * dt), 0.0);
                let ratio = f.update(measured, expected, dt);
                assert_eq!(ratio, f.value());
                min = min.min(ratio);
                let detected = measured > 0.5 * t_min;
                m.on_cycle(&CycleCheck {
                    since_ignition_s: Some(t),
                    thrust_ratio: ratio,
                    thrust_detected: detected,
                    altitude: 1000.0,
                    ..quiet(secs(t), mode)
                });
                if detected {
                    mode = FswMode::LandingBurn;
                }
            }
            assert!(min >= 0.9, "shift {shift}: min {min}");
            assert_eq!(m.code(), 0, "shift {shift}");
        }
        // Expected thrust not above 1000 N: the value holds.
        let mut f = ThrustRatioFilter::new();
        f.update(0.0, 1000.0, dt);
        assert_eq!(f.value(), 1.0);
        f.update(500e3, 1e6, dt);
        let alpha = 1.0 - libm::exp(-dt / 0.2);
        assert!((f.value() - (1.0 - 0.5 * alpha)).abs() < 1e-15);
    }

    /// LandingBurn cycles every 10 ms from `from` to `to` (s) with the given
    /// filtered ratio; thrust detected from `t0`.
    fn burn_cycles(m: &mut FaultMonitor, t0: f64, from: f64, to: f64, ratio: f64) {
        let mut k = 0;
        loop {
            let t = from + k as f64 * 0.01;
            if t > to + 1e-9 {
                break;
            }
            m.on_cycle(&CycleCheck {
                since_ignition_s: Some(t - t0 + 0.25),
                thrust_ratio: ratio,
                thrust_detected: true,
                altitude: 1000.0,
                ..quiet(secs(t), FswMode::LandingBurn)
            });
            k += 1;
        }
    }

    #[test]
    fn thrust_deficit_ratio() {
        let t0 = 10.0;
        // Low for 0.3 s from arming.
        let mut m = monitor();
        burn_cycles(&mut m, t0, t0, t0 + 0.29, 1.0);
        burn_cycles(&mut m, t0, t0 + 0.30, t0 + 0.60, 0.7);
        assert_eq!(m.code(), THRUST_DEFICIT);
        // Low for slightly less than 0.3 s: nothing.
        let mut m = monitor();
        burn_cycles(&mut m, t0, t0, t0 + 0.29, 1.0);
        burn_cycles(&mut m, t0, t0 + 0.30, t0 + 0.58, 0.7);
        burn_cycles(&mut m, t0, t0 + 0.59, t0 + 2.0, 1.0);
        assert_eq!(m.code(), 0);
        // 0.9 is above the threshold.
        let mut m = monitor();
        burn_cycles(&mut m, t0, t0, t0 + 2.0, 0.9);
        assert_eq!(m.code(), 0);
        // 0.7 only before arming.
        let mut m = monitor();
        burn_cycles(&mut m, t0, t0, t0 + 0.29, 0.7);
        burn_cycles(&mut m, t0, t0 + 0.30, t0 + 2.0, 1.0);
        assert_eq!(m.code(), 0);
    }

    #[test]
    fn ignition_failure_is_thrust_deficit() {
        for (duration, expect) in [(0.71, THRUST_DEFICIT), (0.69, 0)] {
            let mut m = monitor();
            let t_ign = 8.0;
            let mut k = 0;
            loop {
                let since = k as f64 * 0.01;
                if since > duration + 1e-9 {
                    break;
                }
                m.on_cycle(&CycleCheck {
                    since_ignition_s: Some(since),
                    altitude: 1000.0,
                    ..quiet(secs(t_ign + since), FswMode::Ignition)
                });
                k += 1;
            }
            assert_eq!(m.code(), expect, "{duration} s");
        }
    }

    #[test]
    fn imu_gap_at_threshold_is_flagged() {
        // Last received sample at 490 ms; the next one exactly 30 ms later is
        // a timeout, 1 ns earlier it is not.
        let mut r = rng(7);
        for (gap_ns, expect) in [(30_000_000, SENSOR_TIMEOUT), (29_999_999, 0)] {
            let mut m = monitor();
            for k in 0..50 {
                m.on_imu(&noisy_imu(&mut r, k, 1.0), &IMU_OK, false, false);
            }
            let mut s = noisy_imu(&mut r, 52, 1.0);
            s.t = TimeNs(49 * IMU_DT_NS + gap_ns);
            m.on_imu(&s, &IMU_OK, false, false);
            assert_eq!(m.code(), expect, "gap {gap_ns} ns");
        }
        // Same boundary for a gap still open at a step (after the margin).
        let margin_ns = 60_000_000;
        for (age_ns, expect) in [(30_000_000, SENSOR_TIMEOUT), (29_999_999, 0)] {
            let mut m = monitor();
            m.on_imu(&noisy_imu(&mut r, 0, 1.0), &IMU_OK, false, false);
            m.on_cycle(&quiet(TimeNs(margin_ns + age_ns), FswMode::Coast));
            assert_eq!(m.code(), expect, "open gap {age_ns} ns");
        }
    }

    #[test]
    fn sensor_timeout_imu_gap() {
        let mut r = rng(6);
        // Gap of 40 ms, then 20 ms.
        for (gap, expect) in [(4, SENSOR_TIMEOUT), (2, 0)] {
            let mut m = monitor();
            for k in (0..50).chain(50 + gap - 1..150) {
                m.on_imu(&noisy_imu(&mut r, k, 1.0), &IMU_OK, false, false);
            }
            assert_eq!(m.code(), expect, "gap {} ms", gap * 10);
        }
        // 4 NaN samples in a row at 100 Hz: not received.
        let mut m = monitor();
        for k in 0..100 {
            let mut s = noisy_imu(&mut r, k, 1.0);
            let mut rep = IMU_OK;
            if (50..54).contains(&k) {
                s.accel_b[1] = f64::NAN;
                rep = ImuReport {
                    dt: 0.01,
                    used: false,
                    implausible: true,
                };
            }
            m.on_imu(&s, &rep, false, false);
        }
        assert_eq!(m.code(), SENSOR_TIMEOUT);
    }

    #[test]
    fn rejected_gnss_is_not_a_timeout() {
        let mut m = monitor();
        let mut r = rng(7);
        for k in 0..200u64 {
            let now = TimeNs(k * IMU_DT_NS);
            if k > 0 {
                m.on_imu(&noisy_imu(&mut r, k - 1, 1.0), &IMU_OK, false, false);
            }
            if k % 10 == 0 {
                let f = GnssFix {
                    t: now,
                    ..fix(k / 10)
                };
                // The second second: every fix rejected by the gate.
                let rep = if k >= 100 {
                    gnss_report(6, 6000.0)
                } else {
                    gnss_report(0, 6.0)
                };
                m.on_gnss(&f, &rep);
            }
            m.on_cycle(&quiet(now, FswMode::Coast));
        }
        assert_eq!(m.code() & SENSOR_TIMEOUT, 0);
        assert_ne!(m.code() & GNSS_NOISY, 0);
    }

    #[test]
    fn radar_timeout_armed_only_below_4900m() {
        let mut m = monitor();
        // No radar at 5500 m for 10 s.
        for k in 0..1000u64 {
            m.on_cycle(&quiet(TimeNs(k * IMU_DT_NS), FswMode::Coast));
        }
        assert_eq!(m.code(), 0);
        // One valid measurement at 4800 m, then 0.6 s without.
        let t_meas = TimeNs(1000 * IMU_DT_NS);
        m.on_radar(
            &RadarAltSample {
                t: t_meas,
                range_m: 4800.0,
            },
            &radar_report(1.0),
        );
        for k in 0..=60u64 {
            let now = TimeNs(t_meas.0 + k * IMU_DT_NS);
            m.on_cycle(&CycleCheck {
                altitude: 4800.0 - k as f64,
                ..quiet(now, FswMode::Coast)
            });
        }
        assert_eq!(m.code(), SENSOR_TIMEOUT);
    }

    #[test]
    fn prop_estimate_exhausted_aborts() {
        let cases: [(f64, f64, u32); 4] = [
            (0.0, 1.0, 0),
            (-149.0, 1.0, 0),
            (-151.0, 1.0, GUIDANCE_INFEASIBLE),
            (0.0, 0.8, GUIDANCE_INFEASIBLE),
        ];
        for (prop_est, ratio, expect) in cases {
            let mut m = monitor();
            m.on_cycle(&CycleCheck {
                since_ignition_s: Some(5.0),
                thrust_ratio: ratio,
                thrust_detected: true,
                prop_est,
                altitude: 300.0,
                ..quiet(secs(15.0), FswMode::LandingBurn)
            });
            assert_eq!(m.code(), expect, "prop {prop_est}, ratio {ratio}");
        }
        // Coast with a negative estimate: not checked.
        let mut m = monitor();
        m.on_cycle(&CycleCheck {
            prop_est: -500.0,
            ..quiet(secs(1.0), FswMode::Coast)
        });
        assert_eq!(m.code(), 0);
    }

    #[test]
    fn infeasible_stop_after_ignition_plus_one_second() {
        // h_stop_full low between `from` and `to` (s after ignition).
        let run = |h_stop: f64, from: f64, to: f64| {
            let mut m = monitor();
            let mut k = 0;
            loop {
                let since = k as f64 * 0.01;
                if since > 3.0 {
                    break;
                }
                let h = if since >= from - 1e-9 && since <= to + 1e-9 {
                    h_stop
                } else {
                    50.0
                };
                let mode = if since >= 0.25 {
                    FswMode::LandingBurn
                } else {
                    FswMode::Ignition
                };
                m.on_cycle(&CycleCheck {
                    since_ignition_s: Some(since),
                    thrust_detected: since >= 0.25,
                    h_stop_full: h,
                    altitude: 2000.0,
                    ..quiet(secs(5.0 + since), mode)
                });
                k += 1;
            }
            m.code()
        };
        assert_eq!(run(-500.0, 1.0, 1.5), GUIDANCE_INFEASIBLE);
        assert_eq!(run(-500.0, 1.0, 1.48), 0);
        assert_eq!(run(-9.0, 0.0, 3.0), 0);
        // Before ignition + 1 s it does not count.
        assert_eq!(run(-500.0, 0.0, 0.99), 0);
        assert_eq!(run(-500.0, 0.6, 1.4), 0);
    }

    #[test]
    fn nav_divergence_in_one_cycle() {
        let mut m = monitor();
        m.on_cycle(&quiet(secs(1.0), FswMode::Coast));
        assert_eq!(m.code(), 0);
        m.on_cycle(&CycleCheck {
            nav_healthy: false,
            ..quiet(secs(1.01), FswMode::Coast)
        });
        assert_eq!(m.code(), NAV_DIVERGENCE);
    }

    #[test]
    fn code_is_latched_bitmask() {
        let mut m = monitor();
        let s = ImuSample {
            t: TimeNs(0),
            accel_b: [9.81, 0.1, -0.2],
            gyro_b: [1e-3, 2e-3, 3e-3],
        };
        for k in 1..=5 {
            let sk = ImuSample {
                t: TimeNs(k * IMU_DT_NS),
                ..s
            };
            m.on_imu(&sk, &IMU_OK, false, false);
        }
        m.on_cycle(&CycleCheck {
            since_ignition_s: Some(5.0),
            thrust_detected: true,
            prop_est: -200.0,
            altitude: 300.0,
            ..quiet(TimeNs(5 * IMU_DT_NS), FswMode::LandingBurn)
        });
        let two = IMU_ACCEL_STUCK | IMU_GYRO_STUCK | GUIDANCE_INFEASIBLE;
        assert_eq!(m.code(), two);
        // Conditions gone: the bits stay.
        let mut r = rng(8);
        for k in 6..50 {
            m.on_imu(&noisy_imu(&mut r, k, 1.0), &IMU_OK, false, false);
            m.on_cycle(&quiet(TimeNs(k * IMU_DT_NS), FswMode::Abort));
        }
        assert_eq!(m.code(), two);
        // In Abort a new fault adds its bit.
        m.on_cycle(&CycleCheck {
            nav_healthy: false,
            ..quiet(TimeNs(50 * IMU_DT_NS), FswMode::Abort)
        });
        assert_eq!(m.code(), two | NAV_DIVERGENCE);
    }

    #[test]
    fn frozen_monitor_latches_no_new_bits() {
        let mut m = monitor();
        m.on_cycle(&quiet(secs(1.0), FswMode::Touchdown));
        m.freeze();
        m.on_cycle(&CycleCheck {
            nav_healthy: false,
            ..quiet(secs(1.01), FswMode::Touchdown)
        });
        assert_eq!(m.code(), 0);
    }
}

// actuators: command sanitizing (Decision 10), gimbal and throttle
// actuators, engine, thrust loads and mass properties. CPU twin:
// `cpu/actuators.rs` with `GimbalActuator`, `ThrottleActuator`,
// `sim_core::sim::thrust_loads` and `MassModel`.

const ACT_PI: f32 = 3.14159265358979;

struct Cmd {
    engine_on: bool,
    throttle: f32,
    gimbal: vec2<f32>,
    gear_deploy: bool,
}

struct SanCmd {
    cmd: Cmd,
    invalid: u32,
}

// Finiteness of a raw f32 bit pattern, tested on the u32 itself.
fn act_finite_bits(r: u32) -> bool {
    return (r & 0x7f800000u) != 0x7f800000u;
}

// Raw action slots (f32 bits) -> command and number of non-finite slots:
// engine_on > 0.5 (non-finite: off, +1); throttle clamped to [0, 1]
// (non-finite: engine off, throttle 0, +1); gimbal clamped to +-max_angle
// (non-finite axis: 0, +1); gear > 0.5 (non-finite: previous gear, +1).
fn sanitize_raw(r0: u32, r1: u32, r2: u32, r3: u32, r4: u32, prev_gear: bool) -> SanCmd {
    var invalid = 0u;
    var engine_on = false;
    if (act_finite_bits(r0)) {
        engine_on = bitcast<f32>(r0) > 0.5;
    } else {
        invalid += 1u;
    }
    var throttle = 0.0;
    if (act_finite_bits(r1)) {
        throttle = clamp(bitcast<f32>(r1), 0.0, 1.0);
    } else {
        engine_on = false;
        invalid += 1u;
    }
    let gmax = tabv(TAB_GIMBAL_MAX_ANGLE);
    var gimbal = vec2<f32>(0.0, 0.0);
    if (act_finite_bits(r2)) {
        gimbal.x = clamp(bitcast<f32>(r2), -gmax, gmax);
    } else {
        invalid += 1u;
    }
    if (act_finite_bits(r3)) {
        gimbal.y = clamp(bitcast<f32>(r3), -gmax, gmax);
    } else {
        invalid += 1u;
    }
    var gear = prev_gear;
    if (act_finite_bits(r4)) {
        gear = bitcast<f32>(r4) > 0.5;
    } else {
        invalid += 1u;
    }
    return SanCmd(Cmd(engine_on, throttle, gimbal, gear), invalid);
}

// 1 - exp(-x) for x >= 0. Below 0.25 a Taylor polynomial (relative error
// < 1e-9), because the f32 difference 1 - exp(-x) loses about 3e-6 of
// relative accuracy at dt/tau = 0.02, which would bias the first-order lags.
fn act_one_minus_exp_neg(x: f32) -> f32 {
    if (x < 0.25) {
        return x * (1.0 - x * (1.0 / 2.0) * (1.0 - x * (1.0 / 3.0) * (1.0 - x * (1.0 / 4.0)
            * (1.0 - x * (1.0 / 5.0) * (1.0 - x * (1.0 / 6.0) * (1.0 - x * (1.0 / 7.0)))))));
    }
    return 1.0 - exp(-x);
}

// Gain of the exact first-order step; tau <= 0 means instantaneous.
fn act_lag_gain(dt: f32, tau: f32) -> f32 {
    if (tau > 0.0) {
        return act_one_minus_exp_neg(dt / tau);
    }
    return 1.0;
}

// GimbalActuator::update: first-order step towards `cmd`, rate limit
// TAB_GIMBAL_MAX_RATE, angle limit TAB_GIMBAL_MAX_ANGLE.
fn gimbal_update(a: vec2<f32>, cmd: vec2<f32>, tau: f32, dt: f32) -> vec2<f32> {
    let h = max(dt, 0.0);
    let k = act_lag_gain(h, tau);
    let amax = max(tabv(TAB_GIMBAL_MAX_ANGLE), 0.0);
    let smax = max(tabv(TAB_GIMBAL_MAX_RATE), 0.0) * h;
    let step = clamp((cmd - a) * k, vec2<f32>(-smax), vec2<f32>(smax));
    return clamp(a + step, vec2<f32>(-amax), vec2<f32>(amax));
}

struct ThrottleState {
    level: f32,
    // Compensation residual of `level` (the level is `level + lo`).
    lo: f32,
    on_ticks: u32,
    lit: u32,
}

// ThrottleActuator::update with an integer ignition delay (Decision 14):
// off (and reset) when !engine_on or thr <= 0; while unlit, on_ticks += 1
// and the engine lights at TAB_MIN_THROTTLE on the update where
// on_ticks >= ign_ticks; once lit, a first-order step towards min(thr, 1).
// The step is added to the compensated pair (level, lo): in plain f32 the
// lag stops once (cmd - level) * k is below half an ulp of the level, about
// 3e-6 below the command at tau = 0.1 s and 1 kHz, a constant mdot excess
// of about 9e-4 kg/s that the propellant integrates (Piano 5b Task 1).
fn throttle_update(s: ThrottleState, engine_on: bool, thr: f32, tau: f32, ign_ticks: u32, dt: f32) -> ThrottleState {
    if (!engine_on || thr <= 0.0) {
        return ThrottleState(0.0, 0.0, 0u, 0u);
    }
    if (s.lit == 0u) {
        let n = min(s.on_ticks, 0xfffffffeu) + 1u;
        if (n >= ign_ticks) {
            return ThrottleState(clamp(tabv(TAB_MIN_THROTTLE), 0.0, 1.0), 0.0, n, 1u);
        }
        return ThrottleState(0.0, 0.0, n, 0u);
    }
    let cmd = min(thr, 1.0);
    let k = act_lag_gain(max(dt, 0.0), tau);
    // `opaque` keeps the driver from reassociating the gap into
    // `cmd - (level + lo)`, which rounds `lo` away (measured: the lag then
    // stops at `lo` with `level == cmd`).
    let c = add_comp(s.level, s.lo, (opaque(cmd - s.level) - s.lo) * k);
    return ThrottleState(c.x, c.y, s.on_ticks, 1u);
}

struct EngineArgs {
    level: f32,
    p_amb: f32,
    prop: f32,
    thrust_vac: f32,
    isp_vac: f32,
    tick: u32,
    loss_factor: f32,
    loss_onset_tick: u32,
    dt: f32,
}

// LinearEngine::output, the thrust loss on every tick >= loss_onset_tick,
// clamp to >= 0, and the exhaustion scaling k = prop/(mdot dt) (sim.rs `forces`).
// Returns (thrust, mdot, exhausts 0/1).
fn engine_tick(e: EngineArgs) -> vec3<f32> {
    var thrust = 0.0;
    var mdot = 0.0;
    if (!(e.level <= 0.0 || e.prop <= 0.0)) {
        let thr = clamp(e.level, tabv(TAB_MIN_THROTTLE), tabv(TAB_MAX_THROTTLE));
        thrust = thr * e.thrust_vac - e.p_amb * tabv(TAB_EXIT_AREA);
        mdot = thr * e.thrust_vac / (e.isp_vac * G0);
    }
    if (e.tick >= e.loss_onset_tick) {
        thrust = thrust * e.loss_factor;
        mdot = mdot * e.loss_factor;
    }
    thrust = max(thrust, 0.0);
    mdot = max(mdot, 0.0);
    let prop = max(e.prop, 0.0);
    let burn = mdot * e.dt;
    var exhausts = 0.0;
    if (mdot > 0.0 && burn >= prop) {
        let k = prop / burn;
        thrust = thrust * k;
        mdot = mdot * k;
        exhausts = 1.0;
    }
    return vec3<f32>(thrust, mdot, exhausts);
}

struct Loads {
    f_b: vec3<f32>,
    t_b: vec3<f32>,
}

// (sin x, cos x). For |x| <= 0.5 (every gimbal angle) Taylor polynomials
// (error < 2e-11), because WGSL only bounds the builtins' absolute error by
// 2^-11, which at 1 MN and a 16 m arm would exceed the parity tolerance.
fn act_sin_cos(x: f32) -> vec2<f32> {
    if (abs(x) <= 0.5) {
        let x2 = x * x;
        let s = x * (1.0 - x2 * (1.0 / 6.0) * (1.0 - x2 * (1.0 / 20.0) * (1.0 - x2 * (1.0 / 42.0)
            * (1.0 - x2 * (1.0 / 72.0)))));
        let c = 1.0 - x2 * (1.0 / 2.0) * (1.0 - x2 * (1.0 / 12.0) * (1.0 - x2 * (1.0 / 30.0)
            * (1.0 - x2 * (1.0 / 56.0) * (1.0 - x2 * (1.0 / 90.0)))));
        return vec2<f32>(s, c);
    }
    return vec2<f32>(sin(x), cos(x));
}

// sim_core::sim::thrust_loads: f = T Rz(yaw) Ry(pitch) x, applied at the
// nozzle exit, torque r x f about the cg with r = (-cg_x, 0, 0).
fn thrust_loads(thrust: f32, gimbal: vec2<f32>, cg_x: f32) -> Loads {
    let p = act_sin_cos(gimbal.x);
    let y = act_sin_cos(gimbal.y);
    let f = vec3<f32>(y.y * p.y, y.x * p.y, -p.x) * thrust;
    return Loads(f, vec3<f32>(0.0, cg_x * f.z, -cg_x * f.y));
}

struct MassProps {
    mass: f32,
    cg_x: f32,
    inertia: vec3<f32>,
}

// MassModel::properties with the per-env dry mass, dry cg and inertia scale
// (diagonal inertia). The cg and the parallel-axis shift use the equivalent
// forms cg = dry_cg + mp d / m and shift = dry mp d^2 / m, d = xp - dry_cg,
// which avoid the f32 cancellation of dry_cg - cg.
fn mass_props(prop: f32, dry_mass: f32, dry_cg_x: f32, inertia_scale: f32) -> MassProps {
    let i0 = tab3(TAB_DRY_INERTIA) * inertia_scale;
    let mp = max(prop, 0.0);
    if (mp == 0.0) {
        return MassProps(dry_mass, dry_cg_x, i0);
    }
    let r2 = tabv(TAB_TANK_RADIUS) * tabv(TAB_TANK_RADIUS);
    let h = mp / (tabv(TAB_PROP_DENSITY) * ACT_PI * r2);
    let xp = tabv(TAB_TANK_BOTTOM_X) + 0.5 * h;
    let mass = dry_mass + mp;
    let d = xp - dry_cg_x;
    let cg_x = dry_cg_x + mp * d / mass;
    let ip_roll = 0.5 * mp * r2;
    let ip_t = mp * (3.0 * r2 + h * h) * (1.0 / 12.0);
    let shift = dry_mass * mp / mass * d * d;
    return MassProps(mass, cg_x, i0 + vec3<f32>(ip_roll, ip_t + shift, ip_t + shift));
}

fn act_in(b: u32) -> f32 {
    return bitcast<f32>(probe_in[b]);
}

// In: r0..r4 (f32 bits), prev_gear (u32). Out: engine_on, throttle,
// gimbal.x, gimbal.y, gear_deploy, invalid.
@compute @workgroup_size(64)
fn probe_sanitize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 6u * i;
    let s = sanitize_raw(
        probe_in[b],
        probe_in[b + 1u],
        probe_in[b + 2u],
        probe_in[b + 3u],
        probe_in[b + 4u],
        probe_in[b + 5u] != 0u,
    );
    let o = PU.out_stride * i;
    probe_out[o] = select(0u, 1u, s.cmd.engine_on);
    probe_out[o + 1u] = bitcast<u32>(s.cmd.throttle);
    probe_out[o + 2u] = bitcast<u32>(s.cmd.gimbal.x);
    probe_out[o + 3u] = bitcast<u32>(s.cmd.gimbal.y);
    probe_out[o + 4u] = select(0u, 1u, s.cmd.gear_deploy);
    probe_out[o + 5u] = s.invalid;
}

// In: a.xy, cmd.xy, tau, dt (f32 bits), n (u32). Out: a.xy after n updates.
@compute @workgroup_size(64)
fn probe_gimbal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 7u * i;
    var a = vec2<f32>(act_in(b), act_in(b + 1u));
    let c = vec2<f32>(act_in(b + 2u), act_in(b + 3u));
    let tau = act_in(b + 4u);
    let dt = act_in(b + 5u);
    let n = probe_in[b + 6u];
    for (var k = 0u; k < n; k++) {
        a = gimbal_update(a, c, tau, dt);
    }
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(a.x);
    probe_out[o + 1u] = bitcast<u32>(a.y);
}

// In: level (f32), on_ticks, lit, engine_on (u32), thr, tau (f32),
// ign (u32), dt (f32), n (u32), lo (f32). Out: level (f32 bits), on_ticks,
// lit, lo (f32 bits) after n updates.
@compute @workgroup_size(64)
fn probe_throttle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 10u * i;
    var s = ThrottleState(act_in(b), act_in(b + 9u), probe_in[b + 1u], probe_in[b + 2u]);
    let on = probe_in[b + 3u] != 0u;
    let thr = act_in(b + 4u);
    let tau = act_in(b + 5u);
    let ign = probe_in[b + 6u];
    let dt = act_in(b + 7u);
    let n = probe_in[b + 8u];
    for (var k = 0u; k < n; k++) {
        s = throttle_update(s, on, thr, tau, ign, dt);
    }
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(s.level);
    probe_out[o + 1u] = s.on_ticks;
    probe_out[o + 2u] = s.lit;
    probe_out[o + 3u] = bitcast<u32>(s.lo);
}

// In: the 9 EngineArgs fields (f32 bits; tick and loss_onset_tick as u32).
// Out: thrust, mdot (f32 bits), exhausts (u32 0/1).
@compute @workgroup_size(64)
fn probe_engine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 9u * i;
    let r = engine_tick(EngineArgs(
        act_in(b),
        act_in(b + 1u),
        act_in(b + 2u),
        act_in(b + 3u),
        act_in(b + 4u),
        probe_in[b + 5u],
        act_in(b + 6u),
        probe_in[b + 7u],
        act_in(b + 8u),
    ));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(r.x);
    probe_out[o + 1u] = bitcast<u32>(r.y);
    probe_out[o + 2u] = select(0u, 1u, r.z != 0.0);
}

// In: thrust, gimbal.xy, cg_x (f32 bits). Out: f_b.xyz, t_b.xyz.
@compute @workgroup_size(64)
fn probe_thrust_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 4u * i;
    let l = thrust_loads(act_in(b), vec2<f32>(act_in(b + 1u), act_in(b + 2u)), act_in(b + 3u));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(l.f_b.x);
    probe_out[o + 1u] = bitcast<u32>(l.f_b.y);
    probe_out[o + 2u] = bitcast<u32>(l.f_b.z);
    probe_out[o + 3u] = bitcast<u32>(l.t_b.x);
    probe_out[o + 4u] = bitcast<u32>(l.t_b.y);
    probe_out[o + 5u] = bitcast<u32>(l.t_b.z);
}

// In: prop, dry_mass, dry_cg_x, inertia_scale (f32 bits). Out: mass, cg_x,
// inertia.xyz.
@compute @workgroup_size(64)
fn probe_mass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= PU.n_items) {
        return;
    }
    let b = 4u * i;
    let m = mass_props(act_in(b), act_in(b + 1u), act_in(b + 2u), act_in(b + 3u));
    let o = PU.out_stride * i;
    probe_out[o] = bitcast<u32>(m.mass);
    probe_out[o + 1u] = bitcast<u32>(m.cg_x);
    probe_out[o + 2u] = bitcast<u32>(m.inertia.x);
    probe_out[o + 3u] = bitcast<u32>(m.inertia.y);
    probe_out[o + 4u] = bitcast<u32>(m.inertia.z);
}

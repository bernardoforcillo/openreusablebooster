//! RTLS flight with the complete flight software: phase checks of the
//! `rtls_nominal` flight from separation (Task 12). Task 13 adds the
//! landings and the fault cases.

use fsw::GncFsw;
use fsw::config::LateralLaw;
use fsw::math::{Quat, Vec3};
use msgs::FswMode;
use sim_core::scenario::Scenario;
use sim_core::sim::{RunResult, Simulation};
use sim_models::vehicle::VehicleConfig;
use sim_runner::wiring::fsw_config;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use telemetry::TelemetryRow;

/// `scenarios/rtls_nominal.toml` (Task 13 adds the file; until then the
/// content is written to a temporary file).
const RTLS_NOMINAL: &str = r#"# RTLS from stage separation (guidance case B). Approximate.
name = "rtls_nominal"
seed = 42
duration_s = 450.0
pad_lat_deg = 28.5
pad_lon_deg = -80.6

[initial]
alt_m = 62000.0
offset_en_m = [50000.0, 0.0]
vel_enu_mps = [1100.0, 0.0, 900.0]
tilt_deg = 0.0
tilt_azimuth_deg = 0.0
prop_mass_kg = 40000.0
omega_b = [0.0, 0.0, 0.0]
gear_pos = 0.0
frame = "local"
attitude = "prograde"

[env]
atmosphere = true
wind_enu_mps = [0.0, 0.0, 0.0]

[rates]
physics_hz = 1000
fsw_hz = 100
telemetry_hz = 100

[mission]
profile = "rtls"
target_sea_en_m = [1000.0, 0.0]
commit_alt_m = 60000.0
"#;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// Runs a scenario text with `--fsw gnc` (the cascade lateral law).
fn run_text(text: &str) -> RunResult {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scenario.toml");
    std::fs::write(&path, text).unwrap();
    let v = VehicleConfig::load(&repo("vehicles/booster.toml")).unwrap();
    let s = Scenario::load(&path).unwrap();
    let mut sim = Simulation::new(v.clone(), s).unwrap();
    let mut fsw = GncFsw::new(fsw_config(&v, &sim, LateralLaw::Cascade).unwrap());
    sim.run(&mut fsw)
}

/// The nominal flight, run once for every phase test.
fn nominal() -> &'static RunResult {
    static RUN: OnceLock<RunResult> = OnceLock::new();
    RUN.get_or_init(|| {
        let r = run_text(RTLS_NOMINAL);
        eprintln!("{}", summary(&r));
        r
    })
}

const MODE_FLIP: u32 = FswMode::Flip as u32;
const MODE_BOOSTBACK: u32 = FswMode::Boostback as u32;
const MODE_COAST: u32 = FswMode::BallisticCoast as u32;
const MODE_ENTRY: u32 = FswMode::EntryBurn as u32;

/// First row in mode `mode`.
fn first_in(r: &RunResult, mode: u32) -> Option<(usize, &TelemetryRow)> {
    r.telemetry
        .rows
        .iter()
        .enumerate()
        .find(|(_, row)| row.mode == mode)
}

/// Mode sequence with repeats removed, and the time of each first row.
fn modes(r: &RunResult) -> Vec<(u32, f64)> {
    let mut out: Vec<(u32, f64)> = Vec::new();
    for row in &r.telemetry.rows {
        if out.last().is_none_or(|(m, _)| *m != row.mode) {
            out.push((row.mode, row.t));
        }
    }
    out
}

/// Diagnostic summary: the mode sequence and the FSW channels at each mode
/// change.
fn summary(r: &RunResult) -> String {
    let mut s = format!(
        "end {:?} at {:.2} s, status {:?}, peaks {:?}\nmodes {:?}\n",
        r.end,
        r.telemetry.rows.last().map_or(f64::NAN, |x| x.t),
        r.final_status,
        r.peaks,
        modes(r)
    );
    let rows = &r.telemetry.rows;
    for (i, row) in rows.iter().enumerate() {
        let change = i == 0 || rows[i - 1].mode != row.mode;
        let commit = i > 0 && row.dbg_committed && !rows[i - 1].dbg_committed;
        let fault = i > 0 && row.fault_code != rows[i - 1].fault_code;
        if change || commit || fault || i % 1000 == 0 {
            s += &format!(
                "t {:.2} mode {} alt {:.0} v ({:.1}, {:.1}, {:.1}) q {:.0} aoa {:.1} prop {:.0} \
                 mask {:#x} fault {:#x} target ({:.0}, {:.0}) impact ({:.0}, {:.0}) \
                 q_pred {:.0} dv_go {:.1} committed {} nav (pos {:.1} vel {:.2} rejects {}) \
                 est_err {:.1} m\n",
                row.t,
                row.mode,
                row.pos_u,
                row.vel_e,
                row.vel_n,
                row.vel_u,
                row.q_dyn,
                row.aoa_deg,
                row.prop_mass,
                row.engine_lit_mask,
                row.fault_code,
                row.dbg_target_e,
                row.dbg_target_n,
                row.dbg_impact_e,
                row.dbg_impact_n,
                row.dbg_q_peak_pred,
                row.dbg_dv_go,
                row.dbg_committed,
                row.dbg_pos_sigma,
                row.dbg_vel_sigma,
                row.dbg_nav_rejects,
                (row.est_pos_e - row.pos_e)
                    .hypot(row.est_pos_n - row.pos_n)
                    .hypot(row.est_pos_u - row.pos_u)
            );
        }
    }
    s
}

/// True body +x of a row in pad ENU.
fn body_x(row: &TelemetryRow) -> Vec3 {
    Quat::from_array([row.q_w, row.q_x, row.q_y, row.q_z]).rotate(Vec3::new(1.0, 0.0, 0.0))
}

#[test]
fn rtls_waits_for_low_q_then_flips() {
    let r = nominal();
    let (_, flip) = first_in(r, MODE_FLIP).expect("no Flip");
    assert!(
        flip.q_dyn <= 150.0,
        "q {} at the first Flip row",
        flip.q_dyn
    );
    let (_, bb) = first_in(r, MODE_BOOSTBACK).expect("no Boostback");
    assert!(bb.t <= 45.0, "Boostback at {} s", bb.t);
    // Attitude error to the boostback direction the FSW flies at that row:
    // dir = normalize(-miss_hat cos 10 deg + U sin 10 deg).
    let miss = [
        bb.dbg_impact_e - bb.dbg_target_e,
        bb.dbg_impact_n - bb.dbg_target_n,
    ];
    let n = miss[0].hypot(miss[1]);
    let g = 10f64.to_radians();
    let dir = Vec3::new(-miss[0] / n * g.cos(), -miss[1] / n * g.cos(), g.sin()).normalized();
    let err = body_x(bb).dot(dir).clamp(-1.0, 1.0).acos().to_degrees();
    eprintln!(
        "flip: q {:.1} Pa at {:.2} s; boostback at {:.2} s, attitude error {err:.2} deg",
        flip.q_dyn, flip.t, bb.t
    );
    assert!(err <= 15.0, "attitude error {err} deg");
}

#[test]
fn rtls_boostback_cuts_off_on_the_corridor() {
    let r = nominal();
    let (i_bb, _) = first_in(r, MODE_BOOSTBACK).expect("no Boostback");
    let (i_coast, coast) = first_in(r, MODE_COAST).expect("no BallisticCoast");
    let miss =
        (coast.dbg_impact_e - coast.dbg_target_e).hypot(coast.dbg_impact_n - coast.dbg_target_n);
    eprintln!(
        "boostback cutoff at {:.2} s: target ({:.1}, {:.1}), impact ({:.1}, {:.1}), miss {miss:.1} m, fault {:#x}",
        coast.t,
        coast.dbg_target_e,
        coast.dbg_target_n,
        coast.dbg_impact_e,
        coast.dbg_impact_n,
        coast.fault_code
    );
    assert_eq!((coast.dbg_target_e, coast.dbg_target_n), (1000.0, 0.0));
    assert!(miss <= 500.0, "miss {miss} m");
    assert_eq!(coast.fault_code, 0);
    // The engine sets of the burn: three engines, then the centre engine.
    let rows = &r.telemetry.rows[i_bb..i_coast];
    let sets: Vec<u32> = rows
        .iter()
        .map(|row| row.engine_mask_cmd)
        .fold(Vec::new(), |mut v, m| {
            if v.last() != Some(&m) {
                v.push(m);
            }
            v
        });
    eprintln!("boostback engine sets {sets:x?}");
    let three = sets
        .iter()
        .position(|&m| m == 0x023)
        .expect("no 3-engine set");
    let centre = sets
        .iter()
        .rposition(|&m| m == 0x001)
        .expect("no centre set");
    assert!(three < centre, "{sets:x?}");
    assert!(rows.iter().any(|row| row.engine_lit_mask == 0x023));
}

#[test]
fn rtls_commits_before_the_entry_burn() {
    let r = nominal();
    let rows = &r.telemetry.rows;
    let i_commit = rows
        .iter()
        .position(|row| row.dbg_committed)
        .expect("never committed");
    let (i_entry, _) = first_in(r, MODE_ENTRY).expect("no EntryBurn");
    let c = &rows[i_commit];
    eprintln!(
        "commit at {:.2} s, {:.0} m, impact ({:.0}, {:.0}); entry burn at {:.2} s",
        c.t, c.pos_u, c.dbg_impact_e, c.dbg_impact_n, rows[i_entry].t
    );
    assert!(c.pos_u <= 60_000.0, "commit at {} m", c.pos_u);
    assert!(i_commit < i_entry, "commit after the entry burn starts");
    for row in &rows[i_commit..] {
        assert!(row.dbg_committed, "commit cleared at {}", row.t);
        assert_eq!(
            (row.dbg_target_e, row.dbg_target_n),
            (0.0, 0.0),
            "target at {}",
            row.t
        );
    }
}

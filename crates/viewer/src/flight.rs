//! Lettura della telemetria Parquet per nome di colonna.
//!
//! Non usa `telemetry::read_parquet`, che rifiuta le versioni dello schema
//! diverse dalla propria: servono solo le colonne core (presenti dalla v1);
//! tutto il resto e' opzionale e le colonne sconosciute si ignorano.

use crate::mesh::{BOOSTER_CG_X_M, BOOSTER_LENGTH_M};
use arrow::array::{Array, Float64Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use glam::{DQuat, DVec3};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Chiave dei metadati Parquet con la versione dello schema (come in `telemetry`).
pub const SCHEMA_VERSION_KEY: &str = "orb.telemetry.schema_version";
/// Versioni dello schema note (assente = v1).
pub const KNOWN_VERSIONS: [u32; 3] = [2, 3, 4];

/// Colonne obbligatorie, presenti dalla v1.
pub const CORE_COLUMNS: [&str; 21] = [
    "t",
    "pos_e",
    "pos_n",
    "pos_u",
    "vel_e",
    "vel_n",
    "vel_u",
    "q_w",
    "q_x",
    "q_y",
    "q_z",
    "prop_mass",
    "throttle",
    "gimbal_pitch",
    "gimbal_yaw",
    "engine_on",
    "mode",
    "fault_code",
    "altitude",
    "mach",
    "thrust",
];
/// Colonne che il viewer usa se ci sono.
pub const OPTIONAL_COLUMNS: [&str; 11] = [
    "throttle_act",
    "gimbal_pitch_act",
    "gimbal_yaw_act",
    "est_valid",
    "est_t",
    "est_pos_e",
    "est_pos_n",
    "est_pos_u",
    "dbg_pos_sigma",
    "fault_active",
    "base_altitude",
];

/// Below this `cos(tilt)` the CG-to-base distance is not derived from the
/// altitudes: `altitude − base_altitude` shrinks to zero with the tilt and
/// the quotient amplifies its rounding.
const MIN_COS_TILT_FOR_BASE: f64 = 0.2;

#[derive(Debug)]
pub enum LoadError {
    Io { path: PathBuf, message: String },
    Parquet(String),
    MissingColumns(Vec<String>),
    Empty,
    TimeNotMonotonic { row: usize },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "impossibile aprire {}: {message}", path.display())
            }
            Self::Parquet(m) => write!(f, "errore Parquet: {m}"),
            Self::MissingColumns(c) => {
                write!(f, "colonne obbligatorie mancanti: {}", c.join(", "))
            }
            Self::Empty => write!(f, "il file non contiene righe"),
            Self::TimeNotMonotonic { row } => {
                write!(f, "la colonna t non è finita e crescente alla riga {row}")
            }
        }
    }
}

impl std::error::Error for LoadError {}

/// Colonne lette, tutte convertite in `f64`.
#[derive(Debug, Clone, Default)]
pub struct RawColumns {
    pub schema_version: Option<String>,
    pub columns: BTreeMap<String, Vec<f64>>,
}

fn parquet_err(e: impl fmt::Display) -> LoadError {
    LoadError::Parquet(e.to_string())
}

/// Legge le colonne note presenti nel file. Quali colonne ci sono si decide
/// dallo schema del file, non dai batch: un file di 0 righe puo' non averne.
pub fn read_columns(path: &Path) -> Result<RawColumns, LoadError> {
    let file = File::open(path).map_err(|e| LoadError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(parquet_err)?;
    let schema_version = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .into_iter()
        .flatten()
        .find(|kv| kv.key == SCHEMA_VERSION_KEY)
        .map(|kv| kv.value.clone().unwrap_or_default());
    let wanted: Vec<String> = builder
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .filter(|n| CORE_COLUMNS.contains(&n.as_str()) || OPTIONAL_COLUMNS.contains(&n.as_str()))
        .collect();
    let mask = ProjectionMask::columns(builder.parquet_schema(), wanted.iter().map(String::as_str));
    let reader = builder.with_projection(mask).build().map_err(parquet_err)?;
    let mut columns: BTreeMap<String, Vec<f64>> =
        wanted.iter().map(|n| (n.clone(), Vec::new())).collect();
    for batch in reader {
        let batch = batch.map_err(parquet_err)?;
        for name in &wanted {
            let col = batch
                .column_by_name(name)
                .ok_or_else(|| LoadError::Parquet(format!("colonna {name} assente nel batch")))?;
            let cast = cast(col, &DataType::Float64).map_err(parquet_err)?;
            let f = cast
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| LoadError::Parquet(format!("colonna {name}: tipo non numerico")))?;
            let out = columns.get_mut(name).expect("colonna richiesta");
            out.extend(f.iter().map(|v| v.unwrap_or(f64::NAN)));
        }
    }
    Ok(RawColumns {
        schema_version,
        columns,
    })
}

/// Un volo in `f64`, nel frame ENU del pad.
#[derive(Debug, Clone)]
pub struct Flight {
    pub schema_version: Option<u32>,
    pub warnings: Vec<String>,
    pub t: Vec<f64>,
    pub pos: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    pub att: Vec<DQuat>,
    pub prop_mass: Vec<f64>,
    pub throttle: Vec<f64>,
    pub altitude: Vec<f64>,
    pub mach: Vec<f64>,
    pub thrust: Vec<f64>,
    /// `[pitch, yaw]`.
    pub gimbal: Vec<[f64; 2]>,
    pub engine_on: Vec<bool>,
    pub mode: Vec<u32>,
    pub fault_code: Vec<u32>,
    pub throttle_act: Option<Vec<f64>>,
    pub gimbal_act: Option<Vec<[f64; 2]>>,
    /// Stima per riga; `None` se non valida o non finita.
    pub est_pos: Option<Vec<Option<DVec3>>>,
    pub est_t: Option<Vec<f64>>,
    pub pos_sigma: Option<Vec<f64>>,
    pub fault_active: Option<Vec<u32>>,
    /// Distance from the CG to the base (nozzle exit plane) along the body
    /// axis, per row, m: see [`cg_to_base`].
    pub cg_to_base: Vec<f64>,
}

/// CG-to-base distance per row from the v4 column `base_altitude`:
/// `(altitude − base_altitude) / cos(tilt)`, the tilt being the angle of the
/// body +x axis from the ENU up axis. A row without a usable value (column
/// missing, non-finite values, tilt too large, result outside the booster)
/// holds the previous usable one, or [`BOOSTER_CG_X_M`] before the first.
pub fn cg_to_base(altitude: &[f64], base_altitude: Option<&[f64]>, att: &[DQuat]) -> Vec<f64> {
    let Some(base) = base_altitude else {
        return vec![BOOSTER_CG_X_M; att.len()];
    };
    let mut held = BOOSTER_CG_X_M;
    att.iter()
        .zip(altitude.iter().zip(base))
        .map(|(q, (&alt, &base))| {
            let cos_tilt = (*q * DVec3::X).z;
            if cos_tilt.is_finite() && cos_tilt >= MIN_COS_TILT_FOR_BASE {
                let d = (alt - base) / cos_tilt;
                if d.is_finite() && d > 0.0 && d < BOOSTER_LENGTH_M {
                    held = d;
                }
            }
            held
        })
        .collect()
}

fn dvec3(a: &[f64], b: &[f64], c: &[f64]) -> Vec<DVec3> {
    a.iter()
        .zip(b)
        .zip(c)
        .map(|((&x, &y), &z)| DVec3::new(x, y, z))
        .collect()
}

fn to_u32(v: &[f64]) -> Vec<u32> {
    v.iter().map(|&x| x as u32).collect()
}

impl Flight {
    pub fn from_raw(raw: RawColumns) -> Result<Flight, LoadError> {
        let cols = &raw.columns;
        let missing: Vec<String> = CORE_COLUMNS
            .iter()
            .filter(|k| !cols.contains_key(**k))
            .map(|k| k.to_string())
            .collect();
        if !missing.is_empty() {
            return Err(LoadError::MissingColumns(missing));
        }
        let c = |k: &str| cols[k].as_slice();
        let t = c("t").to_vec();
        if t.is_empty() {
            return Err(LoadError::Empty);
        }
        for (i, &x) in t.iter().enumerate() {
            if !x.is_finite() || (i > 0 && x < t[i - 1]) {
                return Err(LoadError::TimeNotMonotonic { row: i });
            }
        }
        let n = t.len();
        let mut warnings = Vec::new();

        let schema_version = match raw.schema_version.as_deref() {
            None => None,
            Some(text) => {
                let parsed = text.trim().parse::<u32>().ok();
                if !parsed.is_some_and(|v| KNOWN_VERSIONS.contains(&v)) {
                    warnings.push(format!(
                        "versione dello schema \"{text}\" non riconosciuta: lettura per nome di colonna"
                    ));
                }
                parsed
            }
        };

        let mut bad_q = 0usize;
        let att: Vec<DQuat> = (0..n)
            .map(|i| {
                let q = DQuat::from_xyzw(c("q_x")[i], c("q_y")[i], c("q_z")[i], c("q_w")[i]);
                let norm = q.length();
                if q.is_finite() && norm >= 1e-9 {
                    q / norm
                } else {
                    bad_q += 1;
                    DQuat::IDENTITY
                }
            })
            .collect();
        if bad_q > 0 {
            warnings.push(format!(
                "quaternioni non validi in {bad_q} righe: sostituiti con l'identità"
            ));
        }

        let pair = |a: &str, b: &str| -> Vec<[f64; 2]> {
            c(a).iter().zip(c(b)).map(|(&x, &y)| [x, y]).collect()
        };
        let opt = |k: &str| cols.get(k).map(|v| v.as_slice());

        let gimbal_act = match (opt("gimbal_pitch_act"), opt("gimbal_yaw_act")) {
            (Some(_), Some(_)) => Some(pair("gimbal_pitch_act", "gimbal_yaw_act")),
            _ => None,
        };

        let est_pos = match (
            opt("est_valid"),
            opt("est_pos_e"),
            opt("est_pos_n"),
            opt("est_pos_u"),
        ) {
            (Some(valid), Some(e), Some(nn), Some(u)) => {
                let v: Vec<Option<DVec3>> = (0..n)
                    .map(|i| {
                        let p = DVec3::new(e[i], nn[i], u[i]);
                        (valid[i] > 0.5 && p.is_finite()).then_some(p)
                    })
                    .collect();
                v.iter().any(Option::is_some).then_some(v)
            }
            _ => None,
        };
        let est_t = if est_pos.is_some() {
            opt("est_t").map(<[f64]>::to_vec)
        } else {
            None
        };

        Ok(Flight {
            schema_version,
            warnings,
            pos: dvec3(c("pos_e"), c("pos_n"), c("pos_u")),
            vel: dvec3(c("vel_e"), c("vel_n"), c("vel_u")),
            prop_mass: c("prop_mass").to_vec(),
            throttle: c("throttle").to_vec(),
            altitude: c("altitude").to_vec(),
            mach: c("mach").to_vec(),
            thrust: c("thrust").to_vec(),
            gimbal: pair("gimbal_pitch", "gimbal_yaw"),
            engine_on: c("engine_on").iter().map(|&x| x != 0.0).collect(),
            mode: to_u32(c("mode")),
            fault_code: to_u32(c("fault_code")),
            throttle_act: opt("throttle_act").map(<[f64]>::to_vec),
            gimbal_act,
            est_pos,
            est_t,
            pos_sigma: opt("dbg_pos_sigma").map(<[f64]>::to_vec),
            fault_active: opt("fault_active").map(to_u32),
            cg_to_base: cg_to_base(c("altitude"), opt("base_altitude"), &att),
            att,
            t,
        })
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// Primo e ultimo istante.
    pub fn t_range(&self) -> (f64, f64) {
        (self.t[0], self.t[self.t.len() - 1])
    }
}

/// Legge un file di telemetria in un `Flight`.
pub fn load_flight(path: &Path) -> Result<Flight, LoadError> {
    Flight::from_raw(read_columns(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{Col, SynthFlight};

    fn roundtrip(s: &SynthFlight) -> Result<Flight, LoadError> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.parquet");
        s.write_parquet(&p).unwrap();
        load_flight(&p)
    }

    #[test]
    fn loads_core_columns_from_parquet() {
        let f = roundtrip(&SynthFlight::descent(101)).unwrap();
        assert_eq!(f.len(), 101);
        assert!((f.t[100] - 10.0).abs() < 1e-12);
        assert!((f.pos[100] - DVec3::new(0.0, 0.0, 500.0)).length() < 1e-9);
        assert!(f.engine_on[0]);
        assert_eq!(f.mode[0], 2);
        assert_eq!(f.schema_version, Some(2));
        assert!(f.warnings.is_empty());
        assert!(f.att[0].abs_diff_eq(DQuat::from_xyzw(-0.5, -0.5, -0.5, 0.5), 1e-12));
    }

    #[test]
    fn missing_core_column_is_named() {
        let mut s = SynthFlight::descent(10);
        s.remove("mode").remove("pos_u");
        match roundtrip(&s) {
            Err(LoadError::MissingColumns(v)) => {
                assert_eq!(v, ["pos_u", "mode"]);
                assert!(LoadError::MissingColumns(v).to_string().contains("pos_u"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn v3_extra_columns_are_accepted() {
        let mut s = SynthFlight::descent(101);
        let fa: Vec<u32> = (0..101).map(|i| if i < 50 { 0 } else { 8 }).collect();
        s.version(Some("3"))
            .set("dbg_h_stop", Col::F64(vec![f64::NAN; 101]))
            .set("dbg_nav_rejects", Col::U32(vec![0; 101]))
            .set("dbg_pos_sigma", Col::F64(vec![2.0; 101]))
            .set("fault_active", Col::U32(fa));
        let f = roundtrip(&s).unwrap();
        assert!(f.warnings.is_empty());
        assert_eq!(f.schema_version, Some(3));
        assert_eq!(f.fault_active.unwrap()[50], 8);
        assert_eq!(f.pos_sigma.unwrap()[0], 2.0);
    }

    #[test]
    fn cg_to_base_from_base_altitude() {
        // Nose up: the distance is the altitude difference. Row 2 has a
        // non-finite base altitude and row 3 lies nearly horizontal: both
        // hold the previous value.
        let up = DQuat::from_xyzw(-0.5, -0.5, -0.5, 0.5);
        let flat = DQuat::from_rotation_x(85f64.to_radians()) * up;
        let tilted = DQuat::from_rotation_x(30f64.to_radians()) * up;
        let att = [up, up, up, flat, tilted];
        let alt = [100.0, 50.0, 40.0, 30.0, 20.0];
        let base = [
            85.8,
            35.9,
            f64::NAN,
            29.0,
            20.0 - 14.1 * 30f64.to_radians().cos(),
        ];
        let d = cg_to_base(&alt, Some(&base), &att);
        let want = [14.2, 14.1, 14.1, 14.1, 14.1];
        for (i, (a, b)) in d.iter().zip(want).enumerate() {
            assert!((a - b).abs() < 1e-9, "row {i}: {a} vs {b}");
        }
        // No usable row yet, or no column: the reference distance.
        let d = cg_to_base(&[10.0], Some(&[f64::NAN]), &[up]);
        assert_eq!(d, [BOOSTER_CG_X_M]);
        assert_eq!(cg_to_base(&alt, None, &att), [BOOSTER_CG_X_M; 5]);
        // Outside the booster: rejected.
        assert_eq!(cg_to_base(&[100.0], Some(&[0.0]), &[up]), [BOOSTER_CG_X_M]);
    }

    #[test]
    fn base_altitude_is_read_from_parquet() {
        let mut s = SynthFlight::descent(101);
        let base: Vec<f64> = (0..101)
            .map(|i| 1000.0 - 5.0 * f64::from(i) - 14.3)
            .collect();
        s.version(Some("4")).set("base_altitude", Col::F64(base));
        let f = roundtrip(&s).unwrap();
        assert!(f.warnings.is_empty());
        assert!(f.cg_to_base.iter().all(|d| (d - 14.3).abs() < 1e-9));
        let f = roundtrip(&SynthFlight::descent(10)).unwrap();
        assert_eq!(f.cg_to_base, vec![BOOSTER_CG_X_M; 10]);
    }

    #[test]
    fn unknown_version_warns_but_loads() {
        let mut s = SynthFlight::descent(10);
        s.version(Some("7"));
        let f = roundtrip(&s).unwrap();
        assert_eq!(f.warnings.len(), 1);
        assert!(f.warnings[0].contains('7'));
        s.version(None);
        let f = roundtrip(&s).unwrap();
        assert_eq!(f.schema_version, None);
        assert!(f.warnings.is_empty());
    }

    #[test]
    fn optional_columns_absent() {
        let mut s = SynthFlight::descent(10);
        s.remove("throttle_act")
            .remove("est_valid")
            .remove("est_pos_e")
            .remove("est_pos_n")
            .remove("est_pos_u");
        let f = roundtrip(&s).unwrap();
        assert!(f.throttle_act.is_none());
        assert!(f.est_pos.is_none());
        assert!(f.gimbal_act.is_none());
    }

    #[test]
    fn estimate_gated_by_est_valid() {
        let mut s = SynthFlight::descent(101);
        let valid: Vec<bool> = (0..101).map(|i| i >= 50).collect();
        let gate = |v: Vec<f64>| {
            Col::F64(
                v.iter()
                    .enumerate()
                    .map(|(i, &x)| if i < 50 { 0.0 } else { x })
                    .collect(),
            )
        };
        let base = SynthFlight::descent(101);
        let get = |name: &str| match &base.columns.iter().find(|(n, _)| n == name).unwrap().1 {
            Col::F64(v) => v.clone(),
            _ => unreachable!(),
        };
        s.set("est_valid", Col::Bool(valid))
            .set("est_pos_e", gate(get("est_pos_e")))
            .set("est_pos_n", gate(get("est_pos_n")))
            .set("est_pos_u", gate(get("est_pos_u")));
        let f = roundtrip(&s).unwrap();
        let est = f.est_pos.unwrap();
        assert_eq!(est[10], None);
        assert_eq!(est[60], Some(f.pos[60] + DVec3::new(3.0, 0.0, 0.0)));
        assert!(f.est_t.is_none());

        s.set("est_valid", Col::Bool(vec![false; 101]));
        assert!(roundtrip(&s).unwrap().est_pos.is_none());
    }

    #[test]
    fn degenerate_quaternion_falls_back_to_identity() {
        let mut s = SynthFlight::descent(10);
        let col = |name: &str| match &s.columns.iter().find(|(n, _)| n == name).unwrap().1 {
            Col::F64(v) => v.clone(),
            _ => unreachable!(),
        };
        let (mut w, mut x, mut y, mut z) = (col("q_w"), col("q_x"), col("q_y"), col("q_z"));
        w[5] = 0.0;
        x[5] = 0.0;
        y[5] = 0.0;
        z[5] = 0.0;
        w[6] = f64::NAN;
        s.set("q_w", Col::F64(w))
            .set("q_x", Col::F64(std::mem::take(&mut x)))
            .set("q_y", Col::F64(std::mem::take(&mut y)))
            .set("q_z", Col::F64(std::mem::take(&mut z)));
        let f = roundtrip(&s).unwrap();
        assert_eq!(f.att[5], DQuat::IDENTITY);
        assert_eq!(f.att[6], DQuat::IDENTITY);
        assert_eq!(f.warnings.len(), 1);
        assert!(f.warnings[0].contains("quaternion"));
    }

    #[test]
    fn non_monotonic_time_is_rejected() {
        let mut s = SynthFlight::descent(20);
        let mut t: Vec<f64> = (0..20).map(|i| 0.1 * i as f64).collect();
        t[10] = t[9] - 0.05;
        s.set("t", Col::F64(t.clone()));
        assert!(matches!(
            roundtrip(&s),
            Err(LoadError::TimeNotMonotonic { row: 10 })
        ));
        t[10] = t[9];
        s.set("t", Col::F64(t));
        assert!(roundtrip(&s).is_ok());
    }

    #[test]
    fn empty_file_is_rejected() {
        assert!(matches!(
            roundtrip(&SynthFlight::descent(0)),
            Err(LoadError::Empty)
        ));
    }

    #[test]
    fn mode_stored_as_float_is_accepted() {
        let mut s = SynthFlight::descent(10);
        s.set("mode", Col::F64(vec![4.0; 10]));
        assert_eq!(roundtrip(&s).unwrap().mode[0], 4);
    }

    #[test]
    fn reads_file_written_by_telemetry_crate() {
        let rows: Vec<telemetry::TelemetryRow> = (0..3)
            .map(|i| telemetry::TelemetryRow {
                t: 0.1 * i as f64,
                pos_u: 100.0,
                q_w: 1.0,
                est_valid: true,
                est_t: 0.1 * i as f64,
                est_pos_e: 1.0,
                est_pos_u: 100.0,
                ..Default::default()
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.parquet");
        telemetry::write_parquet(&telemetry::Telemetry { rows }, &p).unwrap();
        let f = load_flight(&p).unwrap();
        assert_eq!(f.len(), 3);
        assert_eq!(f.schema_version, Some(telemetry::SCHEMA_VERSION));
        assert!(f.warnings.is_empty());
        assert_eq!(f.est_pos.unwrap()[2], Some(DVec3::new(1.0, 0.0, 100.0)));
        assert!(f.est_t.is_some());
        assert!(f.throttle_act.is_some());
    }

    #[test]
    fn schema_names_match_telemetry_crate() {
        let cols = telemetry::TelemetryRow::COLUMNS;
        for n in CORE_COLUMNS.iter().chain(OPTIONAL_COLUMNS.iter()) {
            if n.starts_with("dbg_") || *n == "fault_active" {
                continue;
            }
            assert!(cols.contains(n), "{n} non e' nello schema di telemetry");
        }
        assert_eq!(SCHEMA_VERSION_KEY, telemetry::SCHEMA_VERSION_KEY);
    }
}

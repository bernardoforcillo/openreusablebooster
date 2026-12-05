//! Lettura e scrittura della telemetria in formato Parquet.
//!
//! Una colonna per campo di [`TelemetryRow`], con lo stesso nome
//! ([`TelemetryRow::COLUMNS`]) e senza valori nulli. Tipi: `Float64` per i
//! campi `f64` (copiati bit per bit, NaN e -0.0 compresi), `Boolean` per
//! `engine_on`, `UInt32` per `mode`, `fault_code` e `invalid_cmd_count`.
//! Compressione Snappy.

use crate::telemetry::{Telemetry, TelemetryRow};
use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::errors::ParquetError;
use parquet::file::properties::WriterProperties;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug)]
pub enum TelemetryError {
    Io(std::io::Error),
    Parquet(ParquetError),
    Arrow(ArrowError),
    /// Il file non ha le colonne o i tipi attesi.
    Schema(String),
}

impl fmt::Display for TelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "errore di I/O: {e}"),
            Self::Parquet(e) => write!(f, "errore Parquet: {e}"),
            Self::Arrow(e) => write!(f, "errore Arrow: {e}"),
            Self::Schema(s) => write!(f, "schema di telemetria non valido: {s}"),
        }
    }
}

impl std::error::Error for TelemetryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Parquet(e) => Some(e),
            Self::Arrow(e) => Some(e),
            Self::Schema(_) => None,
        }
    }
}

impl From<std::io::Error> for TelemetryError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ParquetError> for TelemetryError {
    fn from(e: ParquetError) -> Self {
        Self::Parquet(e)
    }
}

impl From<ArrowError> for TelemetryError {
    fn from(e: ArrowError) -> Self {
        Self::Arrow(e)
    }
}

/// Tipo Arrow della colonna `name` di [`TelemetryRow::COLUMNS`].
fn column_type(name: &str) -> DataType {
    match name {
        "engine_on" => DataType::Boolean,
        "mode" | "fault_code" | "invalid_cmd_count" => DataType::UInt32,
        _ => DataType::Float64,
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(
        TelemetryRow::COLUMNS
            .iter()
            .map(|n| Field::new(*n, column_type(n), false))
            .collect::<Vec<_>>(),
    ))
}

fn to_batch(t: &Telemetry) -> Result<RecordBatch, TelemetryError> {
    let rows = &t.rows;
    let f64_col = |f: fn(&TelemetryRow) -> f64| -> ArrayRef {
        Arc::new(Float64Array::from_iter_values(rows.iter().map(f)))
    };
    let u32_col = |f: fn(&TelemetryRow) -> u32| -> ArrayRef {
        Arc::new(UInt32Array::from_iter_values(rows.iter().map(f)))
    };
    // Stesso ordine di `TelemetryRow::COLUMNS`.
    let columns: Vec<ArrayRef> = vec![
        f64_col(|r| r.t),
        f64_col(|r| r.pos_e),
        f64_col(|r| r.pos_n),
        f64_col(|r| r.pos_u),
        f64_col(|r| r.vel_e),
        f64_col(|r| r.vel_n),
        f64_col(|r| r.vel_u),
        f64_col(|r| r.q_w),
        f64_col(|r| r.q_x),
        f64_col(|r| r.q_y),
        f64_col(|r| r.q_z),
        f64_col(|r| r.omega_x),
        f64_col(|r| r.omega_y),
        f64_col(|r| r.omega_z),
        f64_col(|r| r.prop_mass),
        f64_col(|r| r.throttle),
        f64_col(|r| r.gimbal_pitch),
        f64_col(|r| r.gimbal_yaw),
        Arc::new(
            rows.iter()
                .map(|r| Some(r.engine_on))
                .collect::<BooleanArray>(),
        ),
        u32_col(|r| r.mode),
        u32_col(|r| r.fault_code),
        u32_col(|r| r.invalid_cmd_count),
        f64_col(|r| r.altitude),
        f64_col(|r| r.mach),
        f64_col(|r| r.thrust),
    ];
    Ok(RecordBatch::try_new(schema(), columns)?)
}

/// Scrive la telemetria in un file Parquet (creato o sovrascritto).
pub fn write_parquet(t: &Telemetry, path: &Path) -> Result<(), TelemetryError> {
    let batch = to_batch(t)?;
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
    if batch.num_rows() > 0 {
        writer.write(&batch)?;
    }
    let file = writer.into_inner()?;
    file.sync_all()?;
    Ok(())
}

/// Colonna `name` del batch, del tipo concreto `A`, senza nulli.
fn column<'a, A: Array + 'static>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a A, TelemetryError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| TelemetryError::Schema(format!("colonna mancante: {name}")))?;
    if col.null_count() > 0 {
        return Err(TelemetryError::Schema(format!(
            "colonna {name}: valori nulli"
        )));
    }
    col.as_any().downcast_ref::<A>().ok_or_else(|| {
        TelemetryError::Schema(format!(
            "colonna {name}: tipo {} invece di {}",
            col.data_type(),
            column_type(name)
        ))
    })
}

fn append_batch(batch: &RecordBatch, out: &mut Vec<TelemetryRow>) -> Result<(), TelemetryError> {
    let f = |name| column::<Float64Array>(batch, name);
    let u = |name| column::<UInt32Array>(batch, name);
    let (t, pos_e, pos_n, pos_u) = (f("t")?, f("pos_e")?, f("pos_n")?, f("pos_u")?);
    let (vel_e, vel_n, vel_u) = (f("vel_e")?, f("vel_n")?, f("vel_u")?);
    let (q_w, q_x, q_y, q_z) = (f("q_w")?, f("q_x")?, f("q_y")?, f("q_z")?);
    let (omega_x, omega_y, omega_z) = (f("omega_x")?, f("omega_y")?, f("omega_z")?);
    let (prop_mass, throttle) = (f("prop_mass")?, f("throttle")?);
    let (gimbal_pitch, gimbal_yaw) = (f("gimbal_pitch")?, f("gimbal_yaw")?);
    let engine_on = column::<BooleanArray>(batch, "engine_on")?;
    let (mode, fault_code, invalid) = (u("mode")?, u("fault_code")?, u("invalid_cmd_count")?);
    let (altitude, mach, thrust) = (f("altitude")?, f("mach")?, f("thrust")?);
    out.reserve(batch.num_rows());
    for i in 0..batch.num_rows() {
        out.push(TelemetryRow {
            t: t.value(i),
            pos_e: pos_e.value(i),
            pos_n: pos_n.value(i),
            pos_u: pos_u.value(i),
            vel_e: vel_e.value(i),
            vel_n: vel_n.value(i),
            vel_u: vel_u.value(i),
            q_w: q_w.value(i),
            q_x: q_x.value(i),
            q_y: q_y.value(i),
            q_z: q_z.value(i),
            omega_x: omega_x.value(i),
            omega_y: omega_y.value(i),
            omega_z: omega_z.value(i),
            prop_mass: prop_mass.value(i),
            throttle: throttle.value(i),
            gimbal_pitch: gimbal_pitch.value(i),
            gimbal_yaw: gimbal_yaw.value(i),
            engine_on: engine_on.value(i),
            mode: mode.value(i),
            fault_code: fault_code.value(i),
            invalid_cmd_count: invalid.value(i),
            altitude: altitude.value(i),
            mach: mach.value(i),
            thrust: thrust.value(i),
        });
    }
    Ok(())
}

/// Legge una telemetria scritta da [`write_parquet`].
pub fn read_parquet(path: &Path) -> Result<Telemetry, TelemetryError> {
    let file = File::open(path)?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let mut rows = Vec::new();
    for batch in reader {
        append_batch(&batch?, &mut rows)?;
    }
    Ok(Telemetry { rows })
}

/// Nomi delle colonne del file, nell'ordine dello schema.
pub fn column_names(path: &Path) -> Result<Vec<String>, TelemetryError> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    Ok(builder
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_matches_columns() {
        let s = schema();
        assert_eq!(s.fields().len(), TelemetryRow::COLUMNS.len());
        for (f, n) in s.fields().iter().zip(TelemetryRow::COLUMNS) {
            assert_eq!(f.name(), n);
            assert!(!f.is_nullable());
        }
        assert_eq!(column_type("engine_on"), DataType::Boolean);
        assert_eq!(column_type("mode"), DataType::UInt32);
        assert_eq!(column_type("thrust"), DataType::Float64);
    }

    #[test]
    fn wrong_column_type_is_schema_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wrong.parquet");
        let fields: Vec<Field> = TelemetryRow::COLUMNS
            .iter()
            .map(|n| Field::new(*n, DataType::Float64, false))
            .collect();
        let cols: Vec<ArrayRef> = TelemetryRow::COLUMNS
            .iter()
            .map(|_| Arc::new(Float64Array::from(vec![1.0])) as ArrayRef)
            .collect();
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap();
        let mut w =
            ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let e = read_parquet(&path).unwrap_err();
        assert!(
            matches!(&e, TelemetryError::Schema(s) if s.contains("engine_on")),
            "{e}"
        );
    }
}

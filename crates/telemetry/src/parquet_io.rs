//! Lettura e scrittura della telemetria in formato Parquet.
//!
//! Una colonna per campo di [`TelemetryRow`], con lo stesso nome
//! ([`TelemetryRow::COLUMNS`]) e senza valori nulli. Tipi
//! ([`TelemetryRow::KINDS`]): `Float64` per i campi `f64` (copiati bit per
//! bit, NaN e -0.0 compresi), `Boolean` per i flag, `UInt32` per `mode`,
//! `fault_code` e `invalid_cmd_count`. Compressione Snappy. La versione dello
//! schema e' nei metadati chiave-valore del file ([`SCHEMA_VERSION_KEY`]).

use crate::{ColumnKind, SCHEMA_VERSION, Telemetry, TelemetryRow};
use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::error::ArrowError;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::errors::ParquetError;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Chiave dei metadati Parquet con la versione dello schema.
pub const SCHEMA_VERSION_KEY: &str = "orb.telemetry.schema_version";

#[derive(Debug)]
pub enum TelemetryError {
    Io(std::io::Error),
    Parquet(ParquetError),
    Arrow(ArrowError),
    /// Il file non ha le colonne, i tipi o la versione attesi.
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

fn data_type(kind: ColumnKind) -> DataType {
    match kind {
        ColumnKind::Float64 => DataType::Float64,
        ColumnKind::Boolean => DataType::Boolean,
        ColumnKind::UInt32 => DataType::UInt32,
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(
        TelemetryRow::COLUMNS
            .iter()
            .zip(TelemetryRow::KINDS)
            .map(|(n, k)| Field::new(*n, data_type(k), false))
            .collect::<Vec<_>>(),
    ))
}

fn to_batch(t: &Telemetry) -> Result<RecordBatch, TelemetryError> {
    let values: Vec<[f64; TelemetryRow::N_COLUMNS]> = t.rows.iter().map(|r| r.values()).collect();
    let columns: Vec<ArrayRef> = TelemetryRow::KINDS
        .iter()
        .enumerate()
        .map(|(c, kind)| -> ArrayRef {
            let col = values.iter().map(|v| v[c]);
            match kind {
                ColumnKind::Float64 => Arc::new(Float64Array::from_iter_values(col)),
                ColumnKind::Boolean => {
                    Arc::new(col.map(|x| Some(x != 0.0)).collect::<BooleanArray>())
                }
                ColumnKind::UInt32 => {
                    Arc::new(UInt32Array::from_iter_values(col.map(|x| x as u32)))
                }
            }
        })
        .collect();
    Ok(RecordBatch::try_new(schema(), columns)?)
}

/// Scrive la telemetria in un file Parquet (creato o sovrascritto), con
/// [`SCHEMA_VERSION`] nei metadati.
pub fn write_parquet(t: &Telemetry, path: &Path) -> Result<(), TelemetryError> {
    let batch = to_batch(t)?;
    let file = File::create(path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_key_value_metadata(Some(vec![KeyValue::new(
            SCHEMA_VERSION_KEY.to_string(),
            SCHEMA_VERSION.to_string(),
        )]))
        .build();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
    if batch.num_rows() > 0 {
        writer.write(&batch)?;
    }
    let file = writer.into_inner()?;
    file.sync_all()?;
    Ok(())
}

fn builder(path: &Path) -> Result<ParquetRecordBatchReaderBuilder<File>, TelemetryError> {
    Ok(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?)
}

fn version_of(b: &ParquetRecordBatchReaderBuilder<File>) -> Result<Option<u32>, TelemetryError> {
    let kv = b.metadata().file_metadata().key_value_metadata();
    let Some(v) = kv
        .into_iter()
        .flatten()
        .find(|kv| kv.key == SCHEMA_VERSION_KEY)
    else {
        return Ok(None);
    };
    let text = v.value.as_deref().unwrap_or("");
    text.parse()
        .map(Some)
        .map_err(|_| TelemetryError::Schema(format!("{SCHEMA_VERSION_KEY} non numerica: '{text}'")))
}

/// Versione dello schema dichiarata dal file (`None` per i file della
/// versione 1, che non la scrivevano).
pub fn schema_version(path: &Path) -> Result<Option<u32>, TelemetryError> {
    version_of(&builder(path)?)
}

/// Colonna `name` del batch, del tipo concreto `A`, senza nulli.
fn column<'a, A: Array + 'static>(
    batch: &'a RecordBatch,
    name: &str,
    kind: ColumnKind,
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
            data_type(kind)
        ))
    })
}

fn append_batch(batch: &RecordBatch, out: &mut Vec<TelemetryRow>) -> Result<(), TelemetryError> {
    let n = batch.num_rows();
    let mut values = vec![[0.0; TelemetryRow::N_COLUMNS]; n];
    for (c, (name, kind)) in TelemetryRow::COLUMNS
        .iter()
        .zip(TelemetryRow::KINDS)
        .enumerate()
    {
        match kind {
            ColumnKind::Float64 => {
                let a = column::<Float64Array>(batch, name, kind)?;
                for (i, v) in values.iter_mut().enumerate() {
                    v[c] = a.value(i);
                }
            }
            ColumnKind::Boolean => {
                let a = column::<BooleanArray>(batch, name, kind)?;
                for (i, v) in values.iter_mut().enumerate() {
                    v[c] = f64::from(u8::from(a.value(i)));
                }
            }
            ColumnKind::UInt32 => {
                let a = column::<UInt32Array>(batch, name, kind)?;
                for (i, v) in values.iter_mut().enumerate() {
                    v[c] = f64::from(a.value(i));
                }
            }
        }
    }
    out.extend(values.iter().map(TelemetryRow::from_values));
    Ok(())
}

/// Legge una telemetria scritta da [`write_parquet`]. Errore `Schema` se la
/// versione del file non e' [`SCHEMA_VERSION`] o mancano colonne.
pub fn read_parquet(path: &Path) -> Result<Telemetry, TelemetryError> {
    let b = builder(path)?;
    match version_of(&b)? {
        Some(SCHEMA_VERSION) => {}
        v => {
            return Err(TelemetryError::Schema(format!(
                "versione {} invece di {SCHEMA_VERSION}",
                v.map_or("1 (assente)".to_string(), |v| v.to_string())
            )));
        }
    }
    let reader = b.build()?;
    let mut rows = Vec::new();
    for batch in reader {
        append_batch(&batch?, &mut rows)?;
    }
    Ok(Telemetry { rows })
}

/// Nomi delle colonne del file, nell'ordine dello schema.
pub fn column_names(path: &Path) -> Result<Vec<String>, TelemetryError> {
    Ok(builder(path)?
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_raw(path: &Path, fields: Vec<Field>, cols: Vec<ArrayRef>, meta: Option<&str>) {
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap();
        let props = WriterProperties::builder()
            .set_key_value_metadata(
                meta.map(|v| vec![KeyValue::new(SCHEMA_VERSION_KEY.into(), v.to_string())]),
            )
            .build();
        let mut w =
            ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    fn all_f64(path: &Path, meta: Option<&str>) {
        let fields: Vec<Field> = TelemetryRow::COLUMNS
            .iter()
            .map(|n| Field::new(*n, DataType::Float64, false))
            .collect();
        let cols: Vec<ArrayRef> = TelemetryRow::COLUMNS
            .iter()
            .map(|_| Arc::new(Float64Array::from(vec![1.0])) as ArrayRef)
            .collect();
        write_raw(path, fields, cols, meta);
    }

    #[test]
    fn schema_matches_columns() {
        let s = schema();
        assert_eq!(s.fields().len(), TelemetryRow::COLUMNS.len());
        for (f, n) in s.fields().iter().zip(TelemetryRow::COLUMNS) {
            assert_eq!(f.name(), n);
            assert!(!f.is_nullable());
        }
    }

    #[test]
    fn wrong_column_type_is_schema_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wrong.parquet");
        all_f64(&path, Some(&SCHEMA_VERSION.to_string()));
        let e = read_parquet(&path).unwrap_err();
        assert!(
            matches!(&e, TelemetryError::Schema(s) if s.contains("engine_on")),
            "{e}"
        );
    }

    #[test]
    fn schema_version_is_written_and_checked() {
        let dir = tempfile::tempdir().unwrap();
        let ok = dir.path().join("ok.parquet");
        write_parquet(&Telemetry::default(), &ok).unwrap();
        assert_eq!(schema_version(&ok).unwrap(), Some(SCHEMA_VERSION));
        for (meta, label) in [(None, "1 (assente)"), (Some("99"), "99")] {
            let p = dir.path().join(format!("v{label}.parquet"));
            all_f64(&p, meta);
            let e = read_parquet(&p).unwrap_err();
            assert!(
                matches!(&e, TelemetryError::Schema(s) if s.contains(label)),
                "{e}"
            );
        }
        let p = dir.path().join("bad.parquet");
        all_f64(&p, Some("due"));
        assert!(matches!(schema_version(&p), Err(TelemetryError::Schema(_))));
    }

    #[test]
    fn roundtrip_preserves_every_column_bitwise() {
        let mut rows = Vec::new();
        for k in 0..3 {
            let mut v = [0.0; TelemetryRow::N_COLUMNS];
            for (c, (x, kind)) in v.iter_mut().zip(TelemetryRow::KINDS).enumerate() {
                *x = match kind {
                    ColumnKind::Boolean => f64::from(u8::from((c + k) % 2 == 0)),
                    ColumnKind::UInt32 => (c * 1000 + k) as f64,
                    ColumnKind::Float64 => (c as f64 + 0.1) * (k as f64 - 1.3),
                };
            }
            rows.push(TelemetryRow::from_values(&v));
        }
        rows[1].pos_e = -0.0;
        rows[1].mach = f64::INFINITY;
        rows[1].est_q_w = f64::NAN;
        rows[2].fault_code = u32::MAX;
        let t = Telemetry { rows };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("all.parquet");
        write_parquet(&t, &path).unwrap();
        let back = read_parquet(&path).unwrap();
        assert_eq!(back.rows.len(), 3);
        for (a, b) in t.rows.iter().zip(&back.rows) {
            let (va, vb) = (a.values(), b.values());
            for c in 0..TelemetryRow::N_COLUMNS {
                assert_eq!(
                    va[c].to_bits(),
                    vb[c].to_bits(),
                    "{}",
                    TelemetryRow::COLUMNS[c]
                );
            }
        }
    }
}

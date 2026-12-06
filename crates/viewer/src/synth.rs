//! Synthetic flights for tests and examples: written as real Parquet files
//! (non-nullable columns, types as in `telemetry`).

use crate::flight::RawColumns;
use crate::flight::{CORE_COLUMNS, Flight, SCHEMA_VERSION_KEY};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, RecordBatch, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::errors::ParquetError;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// One column of a synthetic flight.
#[derive(Debug, Clone)]
pub enum Col {
    F64(Vec<f64>),
    U32(Vec<u32>),
    Bool(Vec<bool>),
}

impl Col {
    fn len(&self) -> usize {
        match self {
            Col::F64(v) => v.len(),
            Col::U32(v) => v.len(),
            Col::Bool(v) => v.len(),
        }
    }

    fn to_f64(&self) -> Vec<f64> {
        match self {
            Col::F64(v) => v.clone(),
            Col::U32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Col::Bool(v) => v.iter().map(|&x| f64::from(u8::from(x))).collect(),
        }
    }
}

/// A synthetic flight, modifiable before writing it.
#[derive(Debug, Clone)]
pub struct SynthFlight {
    pub columns: Vec<(String, Col)>,
    pub schema_version: Option<String>,
}

impl SynthFlight {
    /// Vertical descent at 50 m/s from 1000 m, nose up, engine on.
    pub fn descent(rows: usize) -> SynthFlight {
        let t: Vec<f64> = (0..rows).map(|i| 0.1 * i as f64).collect();
        let n = |f: &dyn Fn(f64) -> f64| Col::F64(t.iter().map(|&x| f(x)).collect());
        let c = |x: f64| Col::F64(vec![x; rows]);
        let columns = vec![
            ("t", Col::F64(t.clone())),
            ("pos_e", c(0.0)),
            ("pos_n", c(0.0)),
            ("pos_u", n(&|t| 1000.0 - 50.0 * t)),
            ("vel_e", c(0.0)),
            ("vel_n", c(0.0)),
            ("vel_u", c(-50.0)),
            ("q_w", c(0.5)),
            ("q_x", c(-0.5)),
            ("q_y", c(-0.5)),
            ("q_z", c(-0.5)),
            ("prop_mass", n(&|t| 5000.0 - 10.0 * t)),
            ("throttle", c(0.7)),
            ("gimbal_pitch", c(0.0)),
            ("gimbal_yaw", c(0.0)),
            ("engine_on", Col::Bool(vec![true; rows])),
            ("mode", Col::U32(vec![2; rows])),
            ("fault_code", Col::U32(vec![0; rows])),
            ("altitude", n(&|t| 1000.0 - 50.0 * t)),
            ("mach", c(50.0 / 340.0)),
            ("thrust", c(6.0e5)),
            ("throttle_act", c(0.7)),
            ("est_valid", Col::Bool(vec![true; rows])),
            ("est_pos_e", c(3.0)),
            ("est_pos_n", c(0.0)),
            ("est_pos_u", n(&|t| 1000.0 - 50.0 * t)),
        ];
        debug_assert!(
            CORE_COLUMNS
                .iter()
                .all(|k| columns.iter().any(|(n, _)| n == k))
        );
        SynthFlight {
            columns: columns
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            schema_version: Some("2".to_string()),
        }
    }

    fn rows(&self) -> usize {
        self.columns.first().map_or(0, |(_, c)| c.len())
    }

    /// Replaces or adds a column.
    pub fn set(&mut self, name: &str, col: Col) -> &mut Self {
        match self.columns.iter_mut().find(|(n, _)| n == name) {
            Some(slot) => slot.1 = col,
            None => self.columns.push((name.to_string(), col)),
        }
        self
    }

    /// Removes a column (if present).
    pub fn remove(&mut self, name: &str) -> &mut Self {
        self.columns.retain(|(n, _)| n != name);
        self
    }

    pub fn version(&mut self, v: Option<&str>) -> &mut Self {
        self.schema_version = v.map(str::to_string);
        self
    }

    /// Constant position (updates `altitude` and the estimate, if present).
    pub fn place(&mut self, pos: [f64; 3]) -> &mut Self {
        let n = self.rows();
        let c = |x: f64| Col::F64(vec![x; n]);
        self.set("pos_e", c(pos[0]))
            .set("pos_n", c(pos[1]))
            .set("pos_u", c(pos[2]));
        self.set("altitude", c(pos[2]));
        if self.columns.iter().any(|(k, _)| k == "est_pos_e") {
            self.set("est_pos_e", c(pos[0] + 3.0))
                .set("est_pos_n", c(pos[1]))
                .set("est_pos_u", c(pos[2]));
        }
        self
    }

    /// Constant attitude `[w, x, y, z]`.
    pub fn attitude(&mut self, q: [f64; 4]) -> &mut Self {
        let n = self.rows();
        let c = |x: f64| Col::F64(vec![x; n]);
        self.set("q_w", c(q[0]))
            .set("q_x", c(q[1]))
            .set("q_y", c(q[2]))
            .set("q_z", c(q[3]))
    }

    /// Constant engine; an engine that is off has response (`throttle_act`) 0.
    pub fn engine(&mut self, on: bool, throttle: f64, thrust: f64) -> &mut Self {
        let n = self.rows();
        let c = |x: f64| Col::F64(vec![x; n]);
        self.set("engine_on", Col::Bool(vec![on; n]))
            .set("throttle", c(throttle))
            .set("thrust", c(thrust))
            .set("throttle_act", c(if on { throttle } else { 0.0 }))
    }

    /// Writes the flight as Parquet (non-nullable columns).
    pub fn write_parquet(&self, path: &Path) -> Result<(), ParquetError> {
        let fields: Vec<Field> = self
            .columns
            .iter()
            .map(|(n, c)| {
                let ty = match c {
                    Col::F64(_) => DataType::Float64,
                    Col::U32(_) => DataType::UInt32,
                    Col::Bool(_) => DataType::Boolean,
                };
                Field::new(n, ty, false)
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let arrays: Vec<ArrayRef> = self
            .columns
            .iter()
            .map(|(_, c)| -> ArrayRef {
                match c {
                    Col::F64(v) => Arc::new(Float64Array::from(v.clone())),
                    Col::U32(v) => Arc::new(UInt32Array::from(v.clone())),
                    Col::Bool(v) => Arc::new(BooleanArray::from(v.clone())),
                }
            })
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), arrays)?;
        let props = WriterProperties::builder()
            .set_key_value_metadata(
                self.schema_version
                    .as_ref()
                    .map(|v| vec![KeyValue::new(SCHEMA_VERSION_KEY.to_string(), v.clone())]),
            )
            .build();
        let file = File::create(path).map_err(|e| ParquetError::External(Box::new(e)))?;
        let mut w = ArrowWriter::try_new(file, schema, Some(props))?;
        if batch.num_rows() > 0 {
            w.write(&batch)?;
        }
        w.close()?;
        Ok(())
    }

    /// The columns as `read_columns` would give them, without going through disk.
    pub fn to_raw(&self) -> RawColumns {
        RawColumns {
            schema_version: self.schema_version.clone(),
            columns: self
                .columns
                .iter()
                .map(|(n, c)| (n.clone(), c.to_f64()))
                .collect::<BTreeMap<_, _>>(),
        }
    }

    pub fn flight(&self) -> Flight {
        Flight::from_raw(self.to_raw()).expect("valid synthetic flight")
    }
}

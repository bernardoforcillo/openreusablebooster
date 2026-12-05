//! Telemetria registrata dal loop di simulazione.
//!
//! I tipi vivono nel crate `telemetry` (unica definizione dello schema, letta
//! anche da viewer e binding Python senza dipendere dal simulatore); il nucleo
//! li usa senza la feature `parquet`, quindi non dipende da arrow/parquet.

pub use ::telemetry::{ColumnKind, SCHEMA_VERSION, Telemetry, TelemetryRow};

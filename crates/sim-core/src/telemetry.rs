//! Telemetry recorded by the simulation loop.
//!
//! The types live in the `telemetry` crate (single definition of the schema, also read
//! by the viewer and Python bindings without depending on the simulator); the core
//! uses them without the `parquet` feature, so it does not depend on arrow/parquet.

pub use ::telemetry::{ColumnKind, END_REASONS, SCHEMA_VERSION, Telemetry, TelemetryRow};

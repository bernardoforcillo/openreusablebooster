//! ORB Lab GPU batch simulator: N independent boosters stepped in parallel,
//! on the GPU (WGSL compute, f32) or on the CPU (rayon, f64).

pub mod backend;
pub mod config;
pub mod cpu;
pub mod error;
pub mod frame;
pub mod gpu;
pub mod layout;
pub mod rng;
pub mod sim;
pub mod state;
pub mod tables;
pub mod task;

pub use backend::BatchBackend;
pub use config::*;
pub use error::BatchError;
pub use gpu::backend::PassTime;
pub use sim::{Backend, BatchSim};
pub use state::{BatchState, EnvState};

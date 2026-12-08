//! ORB Lab task API: vectorized environments and managers over `orb-lab-gpu`.

pub mod action;
pub mod config;
pub mod curriculum;
pub mod device;
pub mod env;
pub mod error;
pub mod events;
pub mod fall;
pub mod heuristic;
pub mod obs;
pub mod policy;
pub mod reward;
pub mod rollout;
pub mod stats;
pub mod termination;

pub use config::TaskConfig;
pub use device::device_spec;
pub use env::{EpisodeRecord, Managers, StepBuffers, StepInfo, VecEnv, VecEnvOptions};
pub use error::LabError;
pub use events::Fault;
pub use orb_lab_gpu::{Backend, KernelOpts};
pub use policy::{Policy, RandomPolicy};
pub use rollout::rollout;
pub use stats::EpisodeStats;
pub use termination::EndReason;

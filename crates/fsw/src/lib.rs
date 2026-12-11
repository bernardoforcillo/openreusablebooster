//! Booster flight software (FSW).
//!
//! `no_std` and without `alloc`: it depends only on `msgs` (the contract with the
//! simulator) and on `libm` (math functions that `core` does not offer).

#![no_std]

pub mod config;
pub mod control;
pub mod engine;
pub mod env;
pub mod fdir;
pub mod fins;
pub mod gear;
pub mod gnc;
pub mod guidance;
pub mod math;
pub mod modes;
pub mod modes_rtls;
pub mod nav;
pub mod rcs;
pub mod rtls;
pub mod rtls_consts;
pub mod touchdown;

pub use gnc::GncFsw;

//! Software di volo del booster (FSW).
//!
//! `no_std` e senza `alloc`: dipende solo da `msgs` (il contratto con il
//! simulatore) e da `libm` (funzioni matematiche che `core` non offre).

#![no_std]

pub mod config;
pub mod control;
pub mod engine;
pub mod env;
pub mod fdir;
pub mod gnc;
pub mod guidance;
pub mod math;
pub mod modes;
pub mod nav;

pub use gnc::GncFsw;

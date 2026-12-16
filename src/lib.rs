//! A deterministic, bounded CPU heuristic for precedence-constrained machine scheduling.
//!
//! The decoder produces non-preemptive schedules. Independent validation is available
//! for schedules produced by this solver, other optimizers, or external accelerators.

pub mod decode;
pub mod generate;
mod inventory;
pub mod model;
mod resource;
pub mod search;
pub mod validate;

pub use decode::{Genome, decode};
pub use generate::{GenerateOptions, generate};
pub use model::*;
pub use search::{SolveOptions, SolveResult, solve};
pub use validate::{lower_bounds, validate_problem, validate_schedule};

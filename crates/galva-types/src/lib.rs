//! Static checking for Galva: name resolution, type inference and named-axis
//! shape checking — the promise that shape mistakes are caught before running.
//!
//! The checker's first law: **never a false positive**. When a type or shape is
//! not statically knowable, the checker stays silent rather than guess.

mod checker;
mod types;
mod units;

pub use checker::{Checker, check_source, dedupe};

#![doc = include_str!("../PUBLIC_API")]

pub mod detectability;
pub mod fit;
mod lm;
mod model;

pub use model::{Instrument, Layout, Normalization, Parameter, Role};

#![doc = include_str!("../PUBLIC_API")]

pub mod detectability;
pub mod fit;
#[cfg(test)]
mod fixture;
mod lm;
mod model;

pub use model::{Instrument, Layout, Normalization, Parameter, Role};

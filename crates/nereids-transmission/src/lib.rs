#![doc = include_str!("../PUBLIC_API")]

mod lm;

pub use lm::{ActiveBound, LmError, LmFit, LmState, Model, least_squares};

pub mod model;
pub use model::{
    Instrument, Layout, ModelError, Normalization, Parameter, Role, TransmissionModel,
};

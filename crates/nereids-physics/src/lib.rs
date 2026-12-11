//! # nereids-physics
//!
//! Cross-section calculation, Doppler/resolution broadening, and transmission
//! forward model for neutron resonance imaging.
//!
pub mod auxiliary_grid;
pub mod doppler;
pub mod ikeda_carpenter;
pub mod resolution;
mod rmatrix_limited;
pub mod transmission;
pub mod xs;

#[cfg(test)]
mod competitive_range;

//! # nereids-physics
//!
//! Cross-section calculation, Doppler/resolution broadening, and transmission
//! forward model for neutron resonance imaging.
//!
pub mod calibration;
pub mod doppler;
pub mod resolution;
pub mod transmission;
pub mod xs;

#[cfg(test)]
mod competitive_range;

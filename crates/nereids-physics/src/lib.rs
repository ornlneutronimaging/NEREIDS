//! # nereids-physics
//!
//! Cross sections, Doppler broadening, instrument resolution and calibration for neutron resonance imaging.
//!
pub mod calibration;
pub mod doppler;
pub mod resolution;
pub mod xs;

#[cfg(test)]
mod competitive_range;

/// Neutron mass in MeV/c².
pub const NEUTRON_MASS_MEV: f64 = 939.565_420_52;

/// Reduced Planck constant in eV·s.
pub const HBAR_EV_S: f64 = 6.582_119_569e-16;

/// Speed of light in m/s.
pub const SPEED_OF_LIGHT: f64 = 2.997_924_58e8;

/// Absolute comparison tolerance for angular momentum quantum numbers.
pub const QUANTUM_NUMBER_EPS: f64 = 1e-10;

/// Denominator floor for resonance calculations.
pub const DIVISION_FLOOR: f64 = 1e-50;

/// Threshold for negligible penetrability terms.
pub const NEAR_ZERO_FLOOR: f64 = 1e-60;

/// Threshold for singular pivots in the resonance equations.
pub const PIVOT_FLOOR: f64 = 1e-30;

/// Positive floor for logarithms and divisions.
pub const LOG_FLOOR: f64 = 1e-300;

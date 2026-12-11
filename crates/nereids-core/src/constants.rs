/// Neutron mass in MeV/c².
pub const NEUTRON_MASS_MEV: f64 = 939.565_420_52;

/// Planck constant (reduced, ħ) in eV·s.
///
/// Derived from h = 6.626_070_15e-34 J·s (exact, 2019 SI) and
/// e = 1.602_176_634e-19 C (exact): ħ = h / (2π·e).
/// Rounded to 10 significant figures.
pub const HBAR_EV_S: f64 = 6.582_119_569e-16;

/// Speed of light in m/s.
pub const SPEED_OF_LIGHT: f64 = 2.997_924_58e8;

/// Epsilon for floating-point comparison of quantum numbers (J, L, spin).
pub const QUANTUM_NUMBER_EPS: f64 = 1e-10;

/// Floor for Poisson model values to avoid log(0) in NLL computation.
pub const POISSON_EPSILON: f64 = 1e-10;

/// Floor for denominators in physics evaluations (penetrability, shift, etc.)
/// to avoid division by zero.
pub const DIVISION_FLOOR: f64 = 1e-50;

/// Generic tiny positive floor used as a near-zero tolerance across physics
/// calculations (e.g., cross-sections in barns, energies in eV, widths,
/// dimensionless parameters). Values below this are treated as negligible.
pub const NEAR_ZERO_FLOOR: f64 = 1e-60;

/// Floor for pivot detection and division safety in numerical linear algebra
/// (LM solver, Gaussian elimination). Values below this indicate a
/// (near-)singular system.
pub const PIVOT_FLOOR: f64 = 1e-30;

/// Floor for Levenberg-Marquardt diagonal elements to ensure damping stability.
/// Intentionally much larger than PIVOT_FLOOR — LM requires a meaningful
/// minimum curvature for numerical stability of the trust-region step.
pub const LM_DIAGONAL_FLOOR: f64 = 1e-10;

/// Floor for avoiding log(0) or division by zero in general computations.
pub const LOG_FLOOR: f64 = 1e-300;

//! Element identifiers, evaluated material numbers and natural isotope fractions.
//!
//! # Examples
//!
//! ```
//! assert_eq!(endf_mat::element_symbol(92), Some("U"));
//! assert_eq!(endf_mat::symbol_to_z("Fe"), Some(26));
//!
//! assert_eq!(endf_mat::mat_number(92, 235), Some(9228));
//! assert_eq!(endf_mat::isotope_from_mat(9228), Some((92, 235)));
//!
//! let u238 = endf_mat::natural_abundance(92, 238).unwrap();
//! assert!((u238 - 0.992742).abs() < 1e-6);
//!
//! assert_eq!(endf_mat::za(92, 238), 92238);
//! assert_eq!(endf_mat::z_from_za(92238), 92);
//! ```

mod abundances;
mod elements;
mod mat;
mod za;

pub use elements::{element_name, element_symbol, symbol_to_z};

pub use mat::{
    CENDL_3_2_MAT_TABLE, ENDF_MAT_TABLE, ENDFB81, JEFF33, JENDL5, TENDL_2023_MAT_TABLE,
    has_endf_evaluation, has_endf_evaluation_cendl, has_endf_evaluation_tendl, isotope_from_mat,
    known_isotopes, known_isotopes_cendl, known_isotopes_tendl, lookup, masses, mat_number,
    mat_number_cendl, mat_number_tendl,
};

pub use abundances::{natural_abundance, natural_isotopes};

pub use za::{a_from_za, z_from_za, za};

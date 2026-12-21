//! Material identifiers for ground-state neutron evaluations.

mod jeff33;
mod jendl5;
pub use endfb::ENDF_MAT_TABLE as ENDFB81;
pub use jeff33::JEFF33;
pub use jendl5::JENDL5;
mod endfb;
pub use endfb::ENDF_MAT_TABLE;
mod tendl;
pub use tendl::TENDL_2023_MAT_TABLE;
mod cendl;
pub use cendl::CENDL_3_2_MAT_TABLE;

// Consecutive ground states within a run advance by three MAT numbers.
const fn expand<const N: usize>(runs: &[(u32, u32, u32, u32)]) -> [(u32, u32, u32); N] {
    let mut rows = [(0, 0, 0); N];
    let mut n = 0;
    let mut r = 0;
    while r < runs.len() {
        let (z, a, mat, count) = runs[r];
        let mut i = 0;
        while i < count {
            rows[n] = (z, a + i, mat + 3 * i);
            i += 1;
            n += 1;
        }
        r += 1;
    }
    assert!(n == N);
    rows
}

/// Find a material number in a library sorted by (Z, A).
pub fn lookup(table: &[(u32, u32, u32)], z: u32, a: u32) -> Option<u32> {
    table
        .binary_search_by_key(&(z, a), |&(z, a, _)| (z, a))
        .ok()
        .map(|i| table[i].2)
}

/// List mass numbers in a library sorted by (Z, A).
pub fn masses(table: &[(u32, u32, u32)], z: u32) -> Vec<u32> {
    let start = table.partition_point(|&(tz, _, _)| tz < z);
    table[start..]
        .iter()
        .take_while(|&&(tz, _, _)| tz == z)
        .map(|&(_, a, _)| a)
        .collect()
}

/// Look up the ENDF MAT number for a ground-state isotope (Z, A).
///
/// Returns `None` if the isotope is not in the ENDF/B-VIII.0 neutrons sublibrary.
///
/// # Examples
/// ```
/// assert_eq!(endf_mat::mat_number(92, 235), Some(9228));
/// assert_eq!(endf_mat::mat_number(92, 238), Some(9237));
/// assert_eq!(endf_mat::mat_number(26, 56), Some(2631));
/// ```
pub fn mat_number(z: u32, a: u32) -> Option<u32> {
    lookup(ENDF_MAT_TABLE, z, a)
}

/// Reverse lookup: MAT number → (Z, A).
///
/// Returns `None` if the MAT number is not in the table.
///
/// # Examples
/// ```
/// assert_eq!(endf_mat::isotope_from_mat(9228), Some((92, 235)));
/// assert_eq!(endf_mat::isotope_from_mat(9999), None);
/// ```
pub fn isotope_from_mat(mat: u32) -> Option<(u32, u32)> {
    ENDF_MAT_TABLE
        .iter()
        .find(|&&(_, _, m)| m == mat)
        .map(|&(z, a, _)| (z, a))
}

/// All mass numbers with ENDF/B-VIII.0 evaluations for element Z.
///
/// Returns every A value in the MAT table for the given atomic number Z,
/// including synthetic and transuranic isotopes. Returns an empty `Vec`
/// for elements with no evaluations.
///
/// # Examples
/// ```
/// let pu = endf_mat::known_isotopes(94);
/// assert!(pu.contains(&239));
///
/// let tc = endf_mat::known_isotopes(43);
/// assert_eq!(tc, vec![98, 99]);
/// ```
pub fn known_isotopes(z: u32) -> Vec<u32> {
    masses(ENDF_MAT_TABLE, z)
}

/// Whether the ENDF/B-VIII.0 neutrons sublibrary has an evaluation for (Z, A).
///
/// # Examples
/// ```
/// assert!(endf_mat::has_endf_evaluation(94, 239));
/// assert!(!endf_mat::has_endf_evaluation(94, 999));
/// ```
pub fn has_endf_evaluation(z: u32, a: u32) -> bool {
    mat_number(z, a).is_some()
}

/// Return the mass numbers evaluated for element Z in TENDL-2023.
///
/// # Examples
/// ```
/// let fm = endf_mat::known_isotopes_tendl(100);
/// assert!(fm.contains(&247));
/// assert!(!endf_mat::known_isotopes(100).contains(&247));
/// ```
pub fn known_isotopes_tendl(z: u32) -> Vec<u32> {
    masses(TENDL_2023_MAT_TABLE, z)
}

/// Whether the TENDL-2023 neutrons sublibrary has an evaluation for (Z, A).
///
/// # Examples
/// ```
/// assert!(endf_mat::has_endf_evaluation_tendl(100, 247));
/// assert!(!endf_mat::has_endf_evaluation(100, 247));
/// ```
pub fn has_endf_evaluation_tendl(z: u32, a: u32) -> bool {
    mat_number_tendl(z, a).is_some()
}

/// Return the mass numbers evaluated for element Z in CENDL-3.2.
///
/// # Examples
/// ```
/// let ba = endf_mat::known_isotopes_cendl(56);
/// assert_eq!(ba, vec![130, 132, 134, 135, 136, 137, 138]);
///
/// let br = endf_mat::known_isotopes_cendl(35);
/// assert!(br.is_empty());
/// ```
pub fn known_isotopes_cendl(z: u32) -> Vec<u32> {
    masses(CENDL_3_2_MAT_TABLE, z)
}

/// Whether the CENDL-3.2 neutrons sublibrary has an evaluation for (Z, A).
///
/// # Examples
/// ```
/// assert!(endf_mat::has_endf_evaluation_cendl(56, 138));
/// assert!(!endf_mat::has_endf_evaluation_cendl(35, 79));
/// ```
pub fn has_endf_evaluation_cendl(z: u32, a: u32) -> bool {
    mat_number_cendl(z, a).is_some()
}

/// Return the TENDL-2023 MAT number for a ground-state isotope.
///
/// An isotope absent from the neutron sublibrary returns `None`. Es-255 has MAT 9915 in this evaluation.
///
/// # Examples
/// ```
/// assert_eq!(endf_mat::mat_number_tendl(92, 235), Some(9228));
/// assert_eq!(endf_mat::mat_number_tendl(99, 255), Some(9915));
/// assert_eq!(endf_mat::mat_number_tendl(100, 247), Some(9928));
/// ```
pub fn mat_number_tendl(z: u32, a: u32) -> Option<u32> {
    lookup(TENDL_2023_MAT_TABLE, z, a)
}

/// Return the CENDL-3.2 MAT number for a ground-state isotope.
///
/// An isotope absent from the neutron sublibrary returns `None`.
///
/// # Examples
/// ```
/// assert_eq!(endf_mat::mat_number_cendl(56, 138), Some(5649));
/// assert_eq!(endf_mat::mat_number_cendl(72, 177), Some(7234));
/// assert_eq!(endf_mat::mat_number_cendl(35, 79), None);
/// ```
pub fn mat_number_cendl(z: u32, a: u32) -> Option<u32> {
    lookup(CENDL_3_2_MAT_TABLE, z, a)
}

#[cfg(test)]
mod tests;

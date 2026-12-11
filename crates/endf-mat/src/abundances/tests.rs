use super::*;

#[test]
fn test_natural_abundances() {
    for (z, a, expected, tolerance) in [
        (92, 238, 0.992742, 1e-6),
        (92, 235, 0.007204, 1e-6),
        (92, 234, 0.000054, 1e-6),
        (26, 56, 0.91754, 1e-5),
        (26, 54, 0.05845, 1e-5),
    ] {
        let abundance = natural_abundance(z, a);
        assert!(
            abundance.is_some_and(|value| (value - expected).abs() < tolerance),
            "Z={z}, A={a}: expected {expected} within {tolerance}, found {abundance:?}"
        );
    }
}

#[test]
fn test_missing_natural_abundances() {
    for (z, a) in [(43, 99), (61, 147), (94, 239), (200, 400)] {
        assert_eq!(natural_abundance(z, a), None, "Z={z}, A={a}");
    }
}

#[test]
fn test_natural_isotope_counts() {
    for (z, expected) in [(26, 4), (50, 10), (74, 5), (43, 0), (79, 1)] {
        assert_eq!(natural_isotopes(z).len(), expected, "Z={z}");
    }
}

#[test]
fn test_natural_isotope_totals() {
    for z in [26, 50] {
        let total: f64 = natural_isotopes(z)
            .iter()
            .map(|(_, fraction)| fraction)
            .sum();
        assert!((total - 1.0).abs() < 0.001, "Z={z}: total {total}");
    }
}

#[test]
fn test_natural_isotopes_mono_isotopic() {
    let au = natural_isotopes(79);
    assert_eq!(au[0].0, 197);
    assert!((au[0].1 - 1.0).abs() < 1e-10);
}

#[test]
fn test_table_size() {
    assert_eq!(NATURAL_ABUNDANCES.len(), 288);
}

#[test]
fn test_table_sorted() {
    for i in 1..NATURAL_ABUNDANCES.len() {
        let (z1, a1, _) = NATURAL_ABUNDANCES[i - 1];
        let (z2, a2, _) = NATURAL_ABUNDANCES[i];
        assert!(
            (z1, a1) < (z2, a2),
            "Table not sorted at index {}: ({}, {}) >= ({}, {})",
            i,
            z1,
            a1,
            z2,
            a2
        );
    }
}

use super::*;

#[test]
fn test_natural_abundance_uranium() {
    assert!((natural_abundance(92, 238).unwrap() - 0.992742).abs() < 1e-6);
    assert!((natural_abundance(92, 235).unwrap() - 0.007204).abs() < 1e-6);
    assert!((natural_abundance(92, 234).unwrap() - 0.000054).abs() < 1e-6);
}

#[test]
fn test_natural_abundance_iron() {
    assert!((natural_abundance(26, 56).unwrap() - 0.91754).abs() < 1e-5);
    assert!((natural_abundance(26, 54).unwrap() - 0.05845).abs() < 1e-5);
}

#[test]
fn test_natural_abundance_synthetic() {
    assert_eq!(natural_abundance(43, 99), None);
    assert_eq!(natural_abundance(61, 147), None);
    assert_eq!(natural_abundance(94, 239), None);
}

#[test]
fn test_natural_abundance_unknown() {
    assert_eq!(natural_abundance(200, 400), None);
}

#[test]
fn test_natural_isotopes_iron() {
    let fe = natural_isotopes(26);
    assert_eq!(fe.len(), 4);
    let total: f64 = fe.iter().map(|(_, f)| f).sum();
    assert!((total - 1.0).abs() < 0.001);
}

#[test]
fn test_natural_isotopes_tin() {
    let sn = natural_isotopes(50);
    assert_eq!(sn.len(), 10);
    let total: f64 = sn.iter().map(|(_, f)| f).sum();
    assert!((total - 1.0).abs() < 0.001);
}

#[test]
fn test_natural_isotopes_tungsten() {
    let w = natural_isotopes(74);
    assert_eq!(w.len(), 5);
}

#[test]
fn test_natural_isotopes_synthetic() {
    let tc = natural_isotopes(43);
    assert!(tc.is_empty());
}

#[test]
fn test_natural_isotopes_mono_isotopic() {
    let au = natural_isotopes(79);
    assert_eq!(au.len(), 1);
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

use super::*;

#[test]
fn test_mat_number_known_values() {
    assert_eq!(mat_number(92, 235), Some(9228));
    assert_eq!(mat_number(92, 238), Some(9237));
    assert_eq!(mat_number(26, 56), Some(2631));
    assert_eq!(mat_number(1, 1), Some(125));
    assert_eq!(mat_number(0, 1), Some(25));
    assert_eq!(mat_number(94, 239), Some(9437));
}

#[test]
fn test_mat_number_tungsten() {
    assert_eq!(mat_number(74, 182), Some(7431));
    assert_eq!(mat_number(74, 183), Some(7434));
    assert_eq!(mat_number(74, 184), Some(7437));
    assert_eq!(mat_number(74, 186), Some(7443));
}

#[test]
fn test_mat_number_tin_expansion() {
    assert_eq!(mat_number(50, 120), Some(5049));
    assert_eq!(mat_number(50, 116), Some(5037));
    assert_eq!(mat_number(50, 118), Some(5043));
}

#[test]
fn test_mat_number_corrected_regressions() {
    assert_eq!(mat_number(48, 113), Some(4846));
    assert_eq!(isotope_from_mat(4846), Some((48, 113)));

    assert_eq!(mat_number(72, 177), Some(7234));
    assert_eq!(isotope_from_mat(7234), Some((72, 177)));

    assert_eq!(mat_number(72, 178), Some(7237));
    assert_eq!(isotope_from_mat(7237), Some((72, 178)));

    assert_eq!(mat_number(74, 182), Some(7431));
    assert_eq!(mat_number(74, 183), Some(7434));
    assert_eq!(mat_number(74, 184), Some(7437));
    assert_eq!(mat_number(74, 186), Some(7443));
}

#[test]
fn test_mat_number_unknown() {
    assert_eq!(mat_number(200, 400), None);
    assert_eq!(mat_number(0, 0), None);
}

#[test]
fn test_isotope_from_mat() {
    assert_eq!(isotope_from_mat(9228), Some((92, 235)));
    assert_eq!(isotope_from_mat(9237), Some((92, 238)));
    assert_eq!(isotope_from_mat(2631), Some((26, 56)));
    assert_eq!(isotope_from_mat(25), Some((0, 1)));
}

#[test]
fn test_isotope_from_mat_unknown() {
    assert_eq!(isotope_from_mat(9999), None);
    assert_eq!(isotope_from_mat(0), None);
}

#[test]
fn test_table_size() {
    assert_eq!(ENDF_MAT_TABLE.len(), 535);
}

#[test]
fn test_known_isotopes_plutonium() {
    let pu = known_isotopes(94);
    assert_eq!(
        pu,
        vec![236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246]
    );
}

#[test]
fn test_known_isotopes_technetium() {
    let tc = known_isotopes(43);
    assert_eq!(tc, vec![98, 99]);
}

#[test]
fn test_known_isotopes_iron() {
    let fe = known_isotopes(26);
    assert_eq!(fe, vec![54, 55, 56, 57, 58]);
}

#[test]
fn test_known_isotopes_unknown() {
    assert!(known_isotopes(200).is_empty());
    assert!(known_isotopes(119).is_empty());
}

#[test]
fn test_has_endf_evaluation() {
    assert!(has_endf_evaluation(94, 239));
    assert!(has_endf_evaluation(92, 235));
    assert!(!has_endf_evaluation(94, 999));
    assert!(!has_endf_evaluation(200, 400));
}

#[test]
fn test_table_sorted() {
    for i in 1..ENDF_MAT_TABLE.len() {
        let (z1, a1, _) = ENDF_MAT_TABLE[i - 1];
        let (z2, a2, _) = ENDF_MAT_TABLE[i];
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

#[test]
fn test_mat_number_tendl_known_values() {
    assert_eq!(mat_number_tendl(92, 235), Some(9228));
    assert_eq!(mat_number_tendl(92, 238), Some(9237));
    assert_eq!(mat_number_tendl(72, 180), Some(7243));
    assert_eq!(mat_number_tendl(1, 1), Some(125));
    assert_eq!(mat_number_tendl(100, 247), Some(9928));
    assert_eq!(mat_number(100, 247), None);
}

#[test]
fn test_mat_number_tendl_es255_mismatch() {
    assert_eq!(mat_number(99, 255), Some(9916));
    assert_eq!(mat_number_tendl(99, 255), Some(9915));
}

#[test]
fn test_tendl_table_size() {
    assert_eq!(TENDL_2023_MAT_TABLE.len(), 2300);
}

#[test]
fn test_tendl_table_sorted() {
    for i in 1..TENDL_2023_MAT_TABLE.len() {
        let (z1, a1, _) = TENDL_2023_MAT_TABLE[i - 1];
        let (z2, a2, _) = TENDL_2023_MAT_TABLE[i];
        assert!(
            (z1, a1) < (z2, a2),
            "TENDL table not sorted at index {}: ({}, {}) >= ({}, {})",
            i,
            z1,
            a1,
            z2,
            a2
        );
    }
}

#[test]
fn test_mat_number_cendl_known_values() {
    assert_eq!(mat_number_cendl(56, 136), Some(5643));
    assert_eq!(mat_number_cendl(56, 137), Some(5646));
    assert_eq!(mat_number_cendl(56, 138), Some(5649));
    assert_eq!(mat_number_cendl(72, 177), Some(7234));
    assert_eq!(mat_number_cendl(72, 178), Some(7237));
    assert_eq!(mat_number_cendl(92, 238), Some(9237));
    assert_eq!(mat_number_cendl(0, 1), Some(25));
}

#[test]
fn test_mat_number_cendl_br_absent() {
    assert_eq!(mat_number_cendl(35, 79), None);
    assert_eq!(mat_number_cendl(35, 81), None);
    assert!(known_isotopes_cendl(35).is_empty());
    assert!(!has_endf_evaluation_cendl(35, 79));
}

#[test]
fn test_known_isotopes_cendl_ba() {
    let ba = known_isotopes_cendl(56);
    assert_eq!(ba, vec![130, 132, 134, 135, 136, 137, 138]);
}

#[test]
fn test_known_isotopes_cendl_hf() {
    let hf = known_isotopes_cendl(72);
    assert_eq!(hf, vec![174, 176, 177, 178, 179, 180]);
}

#[test]
fn test_cendl_table_size() {
    assert_eq!(CENDL_3_2_MAT_TABLE.len(), 259);
}

#[test]
fn test_cendl_table_sorted() {
    for i in 1..CENDL_3_2_MAT_TABLE.len() {
        let (z1, a1, _) = CENDL_3_2_MAT_TABLE[i - 1];
        let (z2, a2, _) = CENDL_3_2_MAT_TABLE[i];
        assert!(
            (z1, a1) < (z2, a2),
            "CENDL table not sorted at index {}: ({}, {}) >= ({}, {})",
            i,
            z1,
            a1,
            z2,
            a2
        );
    }
}

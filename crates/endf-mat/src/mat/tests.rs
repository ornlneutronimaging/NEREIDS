use super::*;

#[test]
fn test_mat_number() {
    for (z, a, expected) in [
        (92, 235, Some(9228)),
        (92, 238, Some(9237)),
        (26, 56, Some(2631)),
        (1, 1, Some(125)),
        (0, 1, Some(25)),
        (94, 239, Some(9437)),
        (74, 182, Some(7431)),
        (74, 183, Some(7434)),
        (74, 184, Some(7437)),
        (74, 186, Some(7443)),
        (50, 120, Some(5049)),
        (50, 116, Some(5037)),
        (50, 118, Some(5043)),
        (48, 113, Some(4846)),
        (72, 177, Some(7234)),
        (72, 178, Some(7237)),
        (74, 182, Some(7431)),
        (74, 183, Some(7434)),
        (74, 184, Some(7437)),
        (74, 186, Some(7443)),
        (200, 400, None),
        (0, 0, None),
        (100, 247, None),
        (99, 255, Some(9916)),
    ] {
        assert_eq!(mat_number(z, a), expected, "Z={z}, A={a}");
    }
}

#[test]
fn test_mat_number_tendl() {
    for (z, a, expected) in [
        (92, 235, Some(9228)),
        (92, 238, Some(9237)),
        (72, 180, Some(7243)),
        (1, 1, Some(125)),
        (100, 247, Some(9928)),
        (99, 255, Some(9915)),
    ] {
        assert_eq!(mat_number_tendl(z, a), expected, "Z={z}, A={a}");
    }
}

#[test]
fn test_mat_number_cendl() {
    for (z, a, expected) in [
        (56, 136, Some(5643)),
        (56, 137, Some(5646)),
        (56, 138, Some(5649)),
        (72, 177, Some(7234)),
        (72, 178, Some(7237)),
        (92, 238, Some(9237)),
        (0, 1, Some(25)),
        (35, 79, None),
        (35, 81, None),
    ] {
        assert_eq!(mat_number_cendl(z, a), expected, "Z={z}, A={a}");
    }
}

#[test]
fn test_isotope_from_mat() {
    for (mat, expected) in [
        (4846, Some((48, 113))),
        (7234, Some((72, 177))),
        (7237, Some((72, 178))),
        (9228, Some((92, 235))),
        (9237, Some((92, 238))),
        (2631, Some((26, 56))),
        (25, Some((0, 1))),
        (9999, None),
        (0, None),
    ] {
        assert_eq!(isotope_from_mat(mat), expected, "MAT={mat}");
    }
}

#[test]
fn test_known_isotopes() {
    for (z, expected) in [
        (
            94,
            &[236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246][..],
        ),
        (43, &[98, 99]),
        (26, &[54, 55, 56, 57, 58]),
        (200, &[]),
        (119, &[]),
    ] {
        assert_eq!(known_isotopes(z), expected, "Z={z}");
    }
}

#[test]
fn test_known_isotopes_cendl() {
    for (z, expected) in [
        (56, &[130, 132, 134, 135, 136, 137, 138][..]),
        (72, &[174, 176, 177, 178, 179, 180]),
        (35, &[]),
    ] {
        assert_eq!(known_isotopes_cendl(z), expected, "Z={z}");
    }
}

#[test]
fn test_has_endf_evaluation() {
    for (z, a, expected) in [
        (94, 239, true),
        (92, 235, true),
        (94, 999, false),
        (200, 400, false),
    ] {
        assert_eq!(has_endf_evaluation(z, a), expected, "Z={z}, A={a}");
    }
}

#[test]
fn test_has_endf_evaluation_cendl() {
    assert!(!has_endf_evaluation_cendl(35, 79), "Br-79");
}

#[test]
fn test_table_sizes() {
    for (library, table, expected) in [
        ("ENDF/B-VIII.0", ENDF_MAT_TABLE, 535),
        ("TENDL-2023", TENDL_2023_MAT_TABLE, 2300),
        ("CENDL-3.2", CENDL_3_2_MAT_TABLE, 259),
    ] {
        assert_eq!(table.len(), expected, "{library}");
    }
}

#[test]
fn test_tables_sorted() {
    for (library, table) in [
        ("ENDF/B-VIII.0", ENDF_MAT_TABLE),
        ("TENDL-2023", TENDL_2023_MAT_TABLE),
        ("CENDL-3.2", CENDL_3_2_MAT_TABLE),
    ] {
        for pair in table.windows(2) {
            let (z1, a1, _) = pair[0];
            let (z2, a2, _) = pair[1];
            assert!(
                (z1, a1) < (z2, a2),
                "{library}: ({z1}, {a1}) before ({z2}, {a2})"
            );
        }
    }
}

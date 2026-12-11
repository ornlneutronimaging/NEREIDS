use super::*;

#[test]
fn test_za_known_values() {
    assert_eq!(za(92, 238), 92238);
    assert_eq!(za(1, 1), 1001);
    assert_eq!(z_from_za(26056), 26);
    assert_eq!(a_from_za(26056), 56);
    assert_eq!(za(0, 1), 1);
}

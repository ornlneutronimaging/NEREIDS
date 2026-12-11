use super::*;

#[test]
fn test_element_symbol() {
    assert_eq!(element_symbol(0), Some("n"));
    assert_eq!(element_symbol(1), Some("H"));
    assert_eq!(element_symbol(26), Some("Fe"));
    assert_eq!(element_symbol(92), Some("U"));
    assert_eq!(element_symbol(118), Some("Og"));
    assert_eq!(element_symbol(119), None);
}

#[test]
fn test_element_name() {
    assert_eq!(element_name(1), Some("Hydrogen"));
    assert_eq!(element_name(92), Some("Uranium"));
    assert_eq!(element_name(26), Some("Iron"));
    assert_eq!(element_name(119), None);
}

#[test]
fn test_symbol_to_z() {
    assert_eq!(symbol_to_z("H"), Some(1));
    assert_eq!(symbol_to_z("Fe"), Some(26));
    assert_eq!(symbol_to_z("U"), Some(92));
    assert_eq!(symbol_to_z("fe"), Some(26));
    assert_eq!(symbol_to_z("Xx"), None);
    assert_eq!(symbol_to_z("n"), Some(0));
    assert_eq!(symbol_to_z("N"), Some(7));
}

#[test]
fn test_table_sizes() {
    assert_eq!(ELEMENT_SYMBOLS.len(), 119);
    assert_eq!(ELEMENT_NAMES.len(), 119);
}

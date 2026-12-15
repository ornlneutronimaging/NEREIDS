use super::*;
use crate::state::{GroupMemberState, IsotopeEntry, IsotopeGroupEntry};

fn entry(z: u32, a: u32, sym: &str, enabled: bool, status: EndfStatus) -> IsotopeEntry {
    IsotopeEntry {
        z,
        a,
        symbol: sym.into(),
        initial_density: 0.001,
        resonance_data: None,
        enabled,
        endf_status: status,
    }
}

fn member(a: u32, sym: &str, status: EndfStatus) -> GroupMemberState {
    GroupMemberState {
        z: 0,
        a,
        symbol: sym.into(),
        ratio: 1.0,
        resonance_data: None,
        endf_status: status,
    }
}

fn group(
    z: u32,
    name: &str,
    enabled: bool,
    mut members: Vec<GroupMemberState>,
) -> IsotopeGroupEntry {
    for m in &mut members {
        m.z = z;
    }
    IsotopeGroupEntry {
        subset: None,
        z,
        name: name.into(),
        members,
        initial_density: 0.001,
        enabled,
    }
}

#[test]
fn failed_keys_collect_failed_entries_only() {
    let state = AppState {
        isotope_entries: vec![
            entry(73, 181, "Ta-181", true, EndfStatus::Failed),
            entry(72, 180, "Hf-180", true, EndfStatus::Loaded),
            entry(74, 184, "W-184", true, EndfStatus::Pending),
            entry(56, 138, "Ba-138", false, EndfStatus::Failed),
        ],
        ..Default::default()
    };
    let keys = failed_isotope_keys(&state);
    assert_eq!(keys, vec![(73, 181)]);
}

#[test]
fn failed_keys_include_failed_group_members_and_dedup_across_lists() {
    let state = AppState {
        isotope_entries: vec![entry(73, 181, "Ta-181", true, EndfStatus::Failed)],
        isotope_groups: vec![
            group(
                74,
                "W natural",
                true,
                vec![
                    member(182, "W-182", EndfStatus::Loaded),
                    member(184, "W-184", EndfStatus::Failed),
                ],
            ),
            group(
                72,
                "Hf natural",
                false,
                vec![member(180, "Hf-180", EndfStatus::Failed)],
            ),
            group(
                73,
                "Ta dup",
                true,
                vec![member(181, "Ta-181", EndfStatus::Failed)],
            ),
        ],
        ..Default::default()
    };
    let keys = failed_isotope_keys(&state);
    assert_eq!(keys, vec![(73, 181), (74, 184)]);
}

#[test]
fn isotope_in_selection_matches_entries_and_group_members() {
    let state = AppState {
        isotope_entries: vec![entry(73, 181, "Ta-181", true, EndfStatus::Failed)],
        isotope_groups: vec![group(
            74,
            "W natural",
            true,
            vec![
                member(182, "W-182", EndfStatus::Pending),
                member(184, "W-184", EndfStatus::Failed),
            ],
        )],
        ..Default::default()
    };
    assert!(isotope_in_selection(&state, 73, 181), "individual entry");
    assert!(isotope_in_selection(&state, 74, 184), "group member");
    assert!(!isotope_in_selection(&state, 72, 180), "missing isotope");
    assert!(!isotope_in_selection(&state, 74, 200), "missing A in group");
}

#[test]
fn mark_pending_resets_status_and_data_for_entries() {
    let mut state = AppState {
        isotope_entries: vec![entry(73, 181, "Ta-181", true, EndfStatus::Failed)],
        ..Default::default()
    };

    mark_isotope_pending(&mut state, 73, 181);
    assert_eq!(state.isotope_entries[0].endf_status, EndfStatus::Pending);
    assert!(state.isotope_entries[0].resonance_data.is_none());

    let mut state2 = AppState {
        isotope_entries: vec![entry(73, 181, "Ta-181", true, EndfStatus::Failed)],
        ..Default::default()
    };
    mark_isotope_pending(&mut state2, 73, 180);
    assert_eq!(state2.isotope_entries[0].endf_status, EndfStatus::Failed);
}

#[test]
fn mark_pending_resets_group_member_status_too() {
    let mut state = AppState {
        isotope_groups: vec![group(
            74,
            "W natural",
            true,
            vec![
                member(182, "W-182", EndfStatus::Loaded),
                member(184, "W-184", EndfStatus::Failed),
            ],
        )],
        ..Default::default()
    };
    mark_isotope_pending(&mut state, 74, 184);
    assert_eq!(
        state.isotope_groups[0].members[0].endf_status,
        EndfStatus::Loaded,
        "W-182 untouched"
    );
    assert_eq!(
        state.isotope_groups[0].members[1].endf_status,
        EndfStatus::Pending,
        "W-184 reset"
    );
}

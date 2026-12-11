use crate::parser::parse_endf;
use crate::resonance::ResonanceFormalism;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn indices(len: usize) -> Vec<usize> {
    let Some(last) = len.checked_sub(1) else {
        return Vec::new();
    };
    let mut indices = vec![0, len / 2, last];
    indices.dedup();
    indices
}

#[test]
fn independent_parameter_tables() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/endf");
    for name in ["U-238", "Fe-56", "Hf-177", "Ta-181"] {
        let parameters = root.join("parameters");
        let reference: Value =
            serde_json::from_slice(&fs::read(parameters.join(format!("{name}.json"))).unwrap())
                .unwrap();
        let source = if matches!(name, "U-238" | "Fe-56") {
            &parameters
        } else {
            &root
        };
        let text = fs::read_to_string(source.join(format!("{name}.endf"))).unwrap();
        let data = parse_endf(&text).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(data.za as f64, reference["ZA"].as_f64().unwrap());
        assert_eq!(data.awr, reference["AWR"].as_f64().unwrap());
        let mut ranges = Vec::new();
        for r in &data.ranges {
            let mut groups = Vec::new();
            let (lru, lrf) = if let Some(urr) = &r.urr {
                for group in &urr.l_groups {
                    for spin in &group.j_groups {
                        let rows: Vec<_> = indices(spin.energies.len())
                            .into_iter()
                            .map(|i| {
                                json!([
                                    i,
                                    spin.energies[i],
                                    spin.d[i],
                                    spin.gx[i],
                                    spin.gn[i],
                                    spin.gg[i],
                                    spin.gf[i]
                                ])
                            })
                            .collect();
                        groups.push(json!([
                            group.l,
                            group.awri,
                            spin.j,
                            spin.int_code,
                            spin.amun,
                            spin.amuf,
                            rows
                        ]));
                    }
                }
                (2, urr.lrf)
            } else {
                let lrf = match r.formalism {
                    ResonanceFormalism::ReichMoore => 3,
                    ResonanceFormalism::MLBW => 2,
                    _ => panic!("unexpected formalism for {name}"),
                };
                for group in &r.l_groups {
                    let n = group.resonances.len();
                    let mut rows = Vec::new();
                    for i in indices(n) {
                        let p = &group.resonances[i];
                        let mut row = vec![
                            json!(i),
                            json!(p.energy),
                            json!(p.j),
                            json!(p.gn),
                            json!(p.gg),
                            json!(p.gfa),
                        ];
                        if lrf == 3 {
                            row.push(json!(p.gfb));
                        }
                        rows.push(row);
                    }
                    groups.push(json!([
                        group.l, group.awr, group.apl, group.qx, group.lrx, n, rows
                    ]));
                }
                (1, lrf)
            };
            let radius_table = r.ap_table.as_ref().map(|table| {
                indices(table.points.len())
                    .iter()
                    .map(|&i| table.points[i])
                    .collect::<Vec<_>>()
            });
            ranges.push(json!([
                lru,
                lrf,
                r.energy_low,
                r.energy_high,
                r.target_spin,
                r.scattering_radius,
                r.naps,
                r.urr.as_ref().map(|urr| urr.self_shielding_only),
                radius_table,
                groups
            ]));
        }
        assert_eq!(json!(ranges), reference["ranges"], "{name}");
        let capture = &data.smooth[&102];
        assert_eq!(json!(capture.boundaries), reference["NBT"]);
        assert_eq!(json!(capture.interp_codes), reference["INT"]);
        let values: Vec<_> = indices(capture.points.len())
            .into_iter()
            .map(|i| json!([i, capture.points[i].0, capture.points[i].1]))
            .collect();
        assert_eq!(json!(values), reference["capture"], "{name}");
    }
}

#[test]
fn refuses_reconstructed_material() {
    let text = include_str!("../../../../tests/data/endf/parameters/Fe-56.endf");
    let mut bytes = text.as_bytes().to_vec();
    bytes[32] = b'2';
    assert!(
        parse_endf(std::str::from_utf8(&bytes).unwrap())
            .unwrap_err()
            .to_string()
            .contains("LRP=2")
    );
}

#[test]
fn independent_rml_section() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    let stem = "lrf7_krm3_resonance_column_order";
    let source = fs::read_to_string(root.join("synthetic").join(format!("{stem}.endf"))).unwrap();
    let reference: Value = serde_json::from_slice(
        &fs::read(root.join("endf/parameters").join(format!("{stem}.json"))).unwrap(),
    )
    .unwrap();
    let data = parse_endf(&source).unwrap();
    let rml = data.ranges[0].rml.as_ref().unwrap();
    let group = &rml.spin_groups[0];
    assert_eq!(rml.krm as u64, reference["KRM"].as_u64().unwrap());
    assert_eq!(
        rml.particle_pairs.len() as u64,
        reference["NPP"].as_u64().unwrap()
    );
    assert_eq!(group.j, reference["AJ"].as_f64().unwrap());
    assert_eq!(
        group.resonances.len() as u64,
        reference["NRS"].as_u64().unwrap()
    );
    assert_eq!(
        group.resonances[0].energy,
        reference["first_energy"].as_f64().unwrap()
    );
    assert_eq!(
        group.resonances[0].gamma_gamma,
        reference["first_capture"].as_f64().unwrap()
    );
    assert_eq!(
        group.channels[0].true_radius,
        reference["channel_radius_fm"].as_f64().unwrap()
    );
}

#[test]
fn single_material_cardinality() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/synthetic");
    for (name, reason) in [
        ("nis_gt_1_rejected", "one isotope"),
        ("nis_zero_rejected", "one isotope"),
        ("multi_mat_detection", "multiple materials"),
        ("lru0_nonzero_nls_rejected", "scattering-radius record"),
    ] {
        let text = fs::read_to_string(root.join(format!("{name}.endf"))).unwrap();
        assert!(
            parse_endf(&text).unwrap_err().to_string().contains(reason),
            "{name}"
        );
    }
}

#[test]
fn unresolved_fission_flag_layouts() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/synthetic");
    for (name, header) in [
        ("lrf1_urr_roundtrip", 7),
        ("lfw1_urr_gracefully_skipped", 3),
    ] {
        let text = fs::read_to_string(root.join(format!("{name}.endf"))).unwrap();
        let mut records: Vec<_> = text.lines().map(String::from).collect();
        for flag in [0, 1, 2] {
            records[header].replace_range(22..33, &format!("{flag:11}"));
            let result = parse_endf(&records.join("\n"));
            if flag == 2 {
                assert!(result.unwrap_err().to_string().contains("LSSF"));
            } else {
                let data = result.unwrap();
                let urr = data.ranges.iter().find_map(|r| r.urr.as_ref()).unwrap();
                assert_eq!(urr.self_shielding_only, flag == 1, "{name}");
            }
        }
    }
}

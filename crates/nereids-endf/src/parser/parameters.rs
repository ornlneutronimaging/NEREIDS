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

fn background_columns(sr: &str) {
    let rows = sr.lines().collect::<Vec<_>>();
    let record = |v: [i32; 6]| v.map(|x| format!("{x:>11}")).join("") + "3837 2151";
    for pairs in [[1, 2, 3], [2, 1, 3], [2, 3, 1]] {
        for (target, position) in [(2, 0), (3, 1)] {
            let mut text = rows[..4].iter().map(|s| s.to_string()).collect::<Vec<_>>();
            text.push(record([0, 0, 3, 0, 36, 6]));
            text.extend(rows[5..9].iter().map(|s| s.to_string()));
            text.push(rows[7].into());
            text.push(record([-100, 1, 0, 51, 0, 1]));
            text.push(rows[9].replace("         12          2", "         18          3"));
            for pair in pairs {
                text.push(match pair {
                    1 => rows[10].into(),
                    2 => rows[11].into(),
                    _ => rows[11].replacen("2.000000+0", "3.000000+0", 1),
                });
            }
            let lch = pairs.iter().position(|&x| x == target).unwrap() as i32 + 1;
            text.extend([
                record([0, 0, 0, 0, 6, 1]),
                record([0; 6]),
                record([0, 0, lch, 2, 0, 0]),
                rows[80].into(),
                record([1, 2, 3, 4, 5, 0]),
            ]);
            let data = parse_endf(&text.join("\n")).unwrap();
            let channels = &data.ranges[0].rml.as_ref().unwrap().spin_groups[0].channels;
            assert_eq!([channels[0].mt, channels[1].mt], [2, 51]);
            assert!(channels[1 - position].background.is_none());
            let b = channels[position].background.as_ref().unwrap();
            assert_eq!([b.r0, b.r1, b.r2, b.s0, b.s1], [1., 2., 3., 4., 5.]);
        }
    }
}

#[test]
fn independent_rml_section() {
    let text = include_str!("../../../../tests/data/rml/W-182-lrf7.endf");
    let data = parse_endf(text).unwrap();
    let rml = data.ranges[0].rml.as_ref().unwrap();
    let group = &rml.spin_groups[0];
    assert_eq!(group.resonances.len(), 2);
    assert_eq!(group.channels.len(), 1);
    assert!(group.channels[0].calculate_penetrability);
    assert_eq!(group.channels[0].mt, 2);
    assert_eq!(group.resonances[0].widths, [0.001566199]);
    assert_eq!(group.resonances[0].gamma_gamma, 0.04507779);
    let sr = include_str!("../../../../tests/data/rml/Sr-88-s-wave.endf");
    background_columns(sr);
    let data = parse_endf(sr).unwrap();
    let group = &data.ranges[0].rml.as_ref().unwrap().spin_groups[0];
    let b = group.channels[0].background.as_ref().unwrap();
    assert_eq!((b.ed, b.eu), (0.0, 955000.0));
    assert_eq!(
        [b.r0, b.r1, b.r2, b.s0, b.s1],
        [-0.043, 2.8e-8, 0.0, 0.01, 0.0]
    );
    for (line, field, value) in [
        (9, 2, "2"),
        (79, 2, "0"),
        (79, 2, "1"),
        (79, 2, "3"),
        (79, 3, "1"),
        (79, 3, "3"),
        (80, 0, "1"),
        (80, 1, "950000"),
        (80, 4, "4"),
    ] {
        let mut rows: Vec<_> = sr.lines().map(String::from).collect();
        rows[line].replace_range(field * 11..(field + 1) * 11, &format!("{value:>11}"));
        assert!(parse_endf(&rows.join("\n")).is_err());
    }
    for (line, field, value) in [
        (3, 3, "2"),
        (3, 5, "1"),
        (9, 2, "1"),
        (9, 3, "1"),
        (6, 1, "2"),
        (8, 1, "0.5"),
        (10, 0, "0"),
        (10, 0, "1.5"),
        (12, 5, "1"),
    ] {
        let mut rows: Vec<_> = text.lines().map(String::from).collect();
        rows[line].replace_range(field * 11..(field + 1) * 11, &format!("{value:>11}"));
        assert!(parse_endf(&rows.join("\n")).is_err());
    }
}

#[test]
fn file_three_energy_order() {
    let text = include_str!("../../../../tests/data/synthetic/mf3_mt91_decreasing.endf");
    let mut warnings = Vec::new();
    let data = super::parse_endf_with_warnings(text, |w| warnings.push(w)).unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("MF=3 MT=91"));
    assert_eq!(data.total_resonance_count(), 1);
    assert_eq!(data.smooth.len(), 1);
    assert_eq!(
        data.smooth[&4].points,
        [(1.5e6, 0.), (1.8e6, 1.), (1.8e6, 2.)]
    );
    for mt in [1, 2, 3, 18, 102] {
        let required = text.replace("7237 3 91", &format!("7237 3{mt:3}"));
        let error = parse_endf(&required).unwrap_err().to_string();
        assert!(error.contains(&format!("MF=3 MT={mt}:")));
        assert!(error.contains("1800000 eV") && error.contains("1700000 eV"));
    }
}

#[test]
fn single_material_cardinality() {
    let potassium = include_str!("../../../../tests/data/endf/sections/K-40.endf");
    let sulfur = include_str!("../../../../tests/data/endf/sections/S-36.endf");
    let nitrogen = include_str!("../../../../tests/data/endf/sections/N-14.endf");
    for (text, section, points) in [
        (
            potassium,
            "MF=2 MT=151",
            [
                (0.0155033, 47.3135),
                (0.0204016, 41.8348),
                (0.0253, 37.5407),
            ],
        ),
        (
            sulfur,
            "MF=2 MT=151",
            [
                (0.0158162, 2.36592),
                (0.0189775, 2.35312),
                (0.0253, 2.33474),
            ],
        ),
        (
            nitrogen,
            "MF=3 MT=1",
            [(0.0233722, 11.891), (0.0253, 11.814), (0.0275898, 11.733)],
        ),
    ] {
        let mut warnings = Vec::new();
        let data = super::parse_endf_with_warnings(text, |w| warnings.push(w)).unwrap();
        assert!(data.ranges.is_empty());
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains(section));
        let isotope = data.isotope;
        let label = format!("{}-{}", isotope.element_symbol().unwrap(), isotope.a());
        assert!(warnings[0].contains(&label));
        for (energy, total) in points {
            assert_eq!(data.smooth[&1].evaluate(energy).unwrap(), total);
        }
    }
    for (invalid, field) in [
        ("7.015000+3 1.000000+0", "ZAI"),
        ("7.014000+3 5.000000-1", "ABN"),
    ] {
        let text = nitrogen.replace("7.014000+3 1.000000+0", invalid);
        let error =
            super::parse_endf_with_warnings(&text, |_| panic!("invalid {field}")).unwrap_err();
        assert!(error.to_string().contains(field));
    }
    for za in ["7.013999+3", "7.014002+3", "7.015000+3"] {
        assert!(parse_endf(&nitrogen.replace("7.014001+3", za)).is_err());
    }
    assert!(parse_endf(&nitrogen.replace("725 3  1", "725 3  2")).is_err());
    assert!(parse_endf(&nitrogen.replace("725 3  1", "726 3  1")).is_err());
    assert!(parse_endf(nitrogen.split_once('\n').unwrap().1).is_err());
    for invalid in ["1.903900+4 1.000000+0", "1.904000+4 5.000000-1"] {
        assert!(parse_endf(&potassium.replace("1.904000+4 1.000000+0", invalid)).is_err());
    }
    let mut rows: Vec<_> = potassium.lines().map(String::from).collect();
    for (line, field) in [(0, 2), (2, 3), (3, 2), (3, 5), (4, 4)] {
        let offset = field * 11 + 10;
        rows[line].replace_range(offset..=offset, "1");
        assert!(parse_endf(&rows.join("\n")).is_err());
        rows[line].replace_range(offset..=offset, "0");
    }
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
        ("u233_lfw1_lrf2_urr", 7),
    ] {
        let text = fs::read_to_string(root.join(format!("{name}.endf"))).unwrap();
        let mut records: Vec<_> = text.lines().map(String::from).collect();
        let case_c = name == "u233_lfw1_lrf2_urr";
        if case_c {
            records[10].replace_range(22..66, " 2.000000+0 1.000000+0 3.000000+0 4.000000+0");
        }
        for flag in [0, 1, 2] {
            records[header].replace_range(22..33, &format!("{flag:11}"));
            let result = parse_endf(&records.join("\n"));
            if flag == 2 {
                assert!(result.unwrap_err().to_string().contains("LSSF"));
            } else {
                let data = result.unwrap();
                let urr = data.ranges.iter().find_map(|r| r.urr.as_ref()).unwrap();
                assert_eq!(urr.self_shielding_only, flag == 1, "{name}");
                let g = &urr.l_groups[0].j_groups[0];
                if case_c {
                    assert_eq!(
                        (g.amux, g.amun, g.amug, g.amuf),
                        (Some(2.), 1., Some(3.), 4.)
                    );
                } else {
                    assert_eq!([g.amux, g.amug], [None, None]);
                }
            }
        }
    }
}

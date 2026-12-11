use nereids_endf::parser::parse_endf;
use nereids_endf::resonance::ResonanceFormalism;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn indices(len: usize) -> Vec<usize> {
    let mut indices = vec![0, len / 2, len - 1];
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
                        groups.push(json!([group.l, spin.j, spin.int_code, rows]));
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
                    groups.push(json!([group.l, group.awr, n, rows]));
                }
                (1, lrf)
            };
            ranges.push(json!([lru, lrf, r.energy_low, r.energy_high, groups]));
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
    let text = include_str!("../../../tests/data/endf/parameters/Fe-56.endf");
    let mut bytes = text.as_bytes().to_vec();
    bytes[32] = b'2';
    assert!(
        parse_endf(std::str::from_utf8(&bytes).unwrap())
            .unwrap_err()
            .to_string()
            .contains("LRP=2")
    );
}

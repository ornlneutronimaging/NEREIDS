//! Precision metadata for the independent count reference. Used only by tests.
use std::collections::HashMap;

pub(crate) const TEMPERATURE_CENTRES_K: [f64; 2] = [300.0, 1100.0];
pub(crate) const PARAMETERS: [&str; 13] = [
    "alpha0",
    "alpha1",
    "beta0",
    "beta1",
    "r",
    "h2",
    "r_high",
    "f",
    "tau_d",
    "p_alpha",
    "p_beta",
    "t0",
    "flight_path",
];

/// A complete precision record is tied to the exact reference tables and
/// generator sources. Legacy fixtures remain diagnostic where it is absent.
pub(crate) struct CountsPrecision {
    pub(crate) counts: HashMap<String, f64>,
    pub(crate) derivatives: HashMap<String, f64>,
    required_window_indices_sha256: String,
}

impl CountsPrecision {
    pub(crate) fn parse(text: &str, sources: &HashMap<String, String>) -> Result<Self, String> {
        use sha2::{Digest, Sha256};
        let doc: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if doc["schema_version"].as_u64() != Some(1) {
            return Err("unsupported precision schema".into());
        }
        for (field, names) in [
            (
                "sources_sha256",
                vec![
                    "counts_reference.py",
                    "counts_kernel.py",
                    "generate_phase1.py",
                    "generate.py",
                    "Ta-181-mf2.endf",
                ],
            ),
            (
                "outputs_sha256",
                vec!["p1b_counts.txt", "p1b_counts_eps.txt", "p1b_jacobian.txt"],
            ),
        ] {
            let hashes = doc[field]
                .as_object()
                .ok_or("missing source/output hashes")?;
            if hashes.len() != names.len() {
                return Err("unexpected source/output hash entries".into());
            }
            for name in names {
                let source = sources.get(name).ok_or("missing source bytes")?;
                let hash: String = Sha256::digest(source.as_bytes())
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if hashes.get(name).and_then(serde_json::Value::as_str) != Some(hash.as_str()) {
                    return Err(format!("precision does not match {name}"));
                }
            }
        }
        let counts = doc["counts"].as_object().ok_or("missing count precision")?;
        let names: Vec<String> =
            std::iter::once("open".to_owned())
                .chain(TEMPERATURE_CENTRES_K.iter().flat_map(|k| {
                    [-1.0, -0.5, 0.0, 0.5, 1.0].map(|offset| format!("{}", k + offset))
                }))
                .collect();
        let parse = |map: &serde_json::Map<String, serde_json::Value>,
                     names: &[String]|
         -> Result<HashMap<String, f64>, String> {
            if map.len() != names.len() {
                return Err("precision columns do not match the reference".into());
            }
            names
                .iter()
                .map(|name| {
                    let record = map
                        .get(name)
                        .and_then(serde_json::Value::as_object)
                        .ok_or("missing precision column")?;
                    if record.len() != 5 {
                        return Err("missing or unexpected precision components".into());
                    }
                    let mut sum = 0.0;
                    for component in ["grid", "sammy", "step", "tail"] {
                        let value = record
                            .get(component)
                            .and_then(serde_json::Value::as_f64)
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or("unmeasured or invalid precision")?;
                        sum += value;
                    }
                    let total = record
                        .get("total")
                        .and_then(serde_json::Value::as_f64)
                        .ok_or("missing total precision")?;
                    if !sum.is_finite() || total != sum {
                        return Err("inconsistent total precision".into());
                    }
                    Ok((name.clone(), total))
                })
                .collect()
        };
        let counts = parse(counts, &names)?;
        let names: Vec<String> = ["open", "300", "1100"]
            .into_iter()
            .flat_map(|run| PARAMETERS.map(|name| format!("{run}_{name}")))
            .collect();
        let derivatives = parse(
            doc["derivatives"]
                .as_object()
                .ok_or("missing derivative precision")?,
            &names,
        )?;
        let required_window_indices_sha256 = third_level_acceptance(&doc)?;
        binary_equivalence(&doc)?;
        Ok(Self {
            counts,
            derivatives,
            required_window_indices_sha256,
        })
    }

    /// The retained third-level measurements cover these exact table rows.
    pub(crate) fn qualifies_required_window(&self, indices: &[usize]) -> bool {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for &index in indices {
            hash.update((index as u64).to_le_bytes());
        }
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        indices.len() == 11799 && digest == self.required_window_indices_sha256
    }
}

fn keys(value: &serde_json::Value, expected: &[&str]) -> Result<(), String> {
    let map = value.as_object().ok_or("missing acceptance object")?;
    if map.len() != expected.len() || expected.iter().any(|key| !map.contains_key(*key)) {
        return Err("missing or unexpected acceptance fields".into());
    }
    Ok(())
}

fn hash_value(value: &serde_json::Value) -> Result<&str, String> {
    value
        .as_str()
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| "invalid acceptance hash".into())
}

fn nonnegative(value: &serde_json::Value) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| "invalid refinement measurement".into())
}

fn third_level_acceptance(doc: &serde_json::Value) -> Result<String, String> {
    use serde_json::json;
    let record = &doc["third_level_counts"];
    keys(
        record,
        &[
            "schema_version",
            "quantity",
            "units",
            "outputs_sha256",
            "window",
            "incident_support_ev",
            "tail_lengths",
            "temperatures",
            "evidence_sha256",
            "method",
            "audit_sha256",
            "attachment_source_sha256",
        ],
    )?;
    if record["schema_version"] != 1
        || record["quantity"] != "sample_counts"
        || record["units"] != "counts_per_bin"
        || record["outputs_sha256"] != doc["outputs_sha256"]
        || record["incident_support_ev"] != json!([0.4, 1000.0])
        || record["tail_lengths"] != 36.0
    {
        return Err("third-level acceptance does not match the reference".into());
    }
    let window = &record["window"];
    keys(
        window,
        &[
            "resonance_ev",
            "energy_bounds_ev",
            "closed",
            "bin_count",
            "bin_indices_sha256",
        ],
    )?;
    if window["resonance_ev"] != 4.280412
        || window["energy_bounds_ev"] != json!([0.5, 7.313616])
        || window["closed"] != true
        || window["bin_count"] != 11799
    {
        return Err("third-level acceptance has a different scored window".into());
    }
    let identity = hash_value(&window["bin_indices_sha256"])?;
    keys(&record["temperatures"], &["300", "1100"])?;
    for t in ["300", "1100"] {
        let measured = &record["temperatures"][t];
        keys(measured, &["grid", "sammy"])?;
        for (axis, levels, fixed, value) in [
            ("grid", json!([0, 1, 2]), "fixed_nxtra", 3),
            ("sammy", json!([3, 7, 15]), "fixed_grid", 0),
        ] {
            let change = &measured[axis];
            keys(change, &["levels", fixed, "first_change", "next_change"])?;
            if change["levels"] != levels || change[fixed] != value {
                return Err("third-level acceptance has different refinement axes".into());
            }
            let component = nonnegative(&doc["counts"][t][axis])?;
            if nonnegative(&change["first_change"])? > component
                || nonnegative(&change["next_change"])? > component
            {
                return Err("third-level change exceeds the retained component estimate".into());
            }
        }
    }
    hash_value(&record["audit_sha256"])?;
    hash_value(&record["attachment_source_sha256"])?;
    let evidence = record["evidence_sha256"]
        .as_object()
        .filter(|v| !v.is_empty())
        .ok_or("missing refinement evidence identities")?;
    for value in evidence.values() {
        hash_value(value)?;
    }
    Ok(identity.to_owned())
}

fn binary_equivalence(doc: &serde_json::Value) -> Result<(), String> {
    let comparison = &doc["cache_assembly"]["coarse_equivalence"];
    if comparison["method"] != "bitwise_binary64_identity"
        || comparison["byte_order"] != "little_endian"
        || hash_value(&comparison["reader"]["sha256"])?
            != hash_value(&doc["binary_transmission"]["reader"]["sha256"])?
    {
        return Err("missing binary equivalence measurement".into());
    }
    hash_value(&comparison["audit_sha256"])?;
    keys(&comparison["cases"], &["300", "1100"])?;
    let cases = doc["binary_transmission"]["cases"]
        .as_array()
        .ok_or("missing baseline case identities")?;
    let datasets = [
        "/experimental_data_set_0/initial_calculation/theory",
        "/experimental_data_set_0/initial_calculation/experimental_data",
        "/experimental_data_set_0/initial_calculation/adjustable_objects/experimental_condition_double_data",
    ];
    for t in ["300", "1100"] {
        let pair = &comparison["cases"][t];
        if pair["all_vectors_bitwise_equal"] != true
            || nonnegative(&pair["max_abs_transmission_difference_dimensionless"])? != 0.0
            || nonnegative(&pair["count_difference_counts_per_bin"])? != 0.0
        {
            return Err("mixed-build reference lacks exact binary input identity".into());
        }
        let matches: Vec<_> = cases
            .iter()
            .filter(|c| c["case"] == pair["original"]["case"])
            .collect();
        if matches.len() != 1
            || !pair["points"].as_u64().is_some_and(|n| n > 0)
            || matches[0]["temperature_K"].as_f64() != t.parse::<f64>().ok()
            || matches[0]["points"] != pair["points"]
            || matches[0]["dataset"] != datasets[0]
        {
            return Err("binary comparison does not identify the nominal case".into());
        }
        for (side, build) in [
            ("original", "nominal_grid0_nxtra3"),
            ("patched", "refined_grid1_nxtra3_and_grid0_nxtra7"),
        ] {
            let record = &pair[side];
            if hash_value(&record["executable_sha256"])?
                != hash_value(&doc["transmission_builds"][build]["executable_sha256"])?
            {
                return Err("binary comparison identifies a different executable".into());
            }
            keys(&record["dataset_sha256"], &datasets)?;
            for dataset in datasets {
                hash_value(&record["dataset_sha256"][dataset])?;
            }
            for name in ["SAMMY.H5", "case.inp", "data.dat", "Ta-181-mf2.endf"] {
                hash_value(&record["files_sha256"][name])?;
                if side == "original"
                    && record["files_sha256"][name] != matches[0]["files_sha256"][name]
                {
                    return Err("binary comparison does not match baseline files".into());
                }
            }
            hash_value(&record["energy_grid_sha256"])?;
        }
        if pair["original"]["dataset_sha256"] != pair["patched"]["dataset_sha256"]
            || pair["original"]["energy_grid_sha256"] != pair["patched"]["energy_grid_sha256"]
            || pair["original"]["files_sha256"]["data.dat"]
                != pair["patched"]["files_sha256"]["data.dat"]
            || pair["original"]["files_sha256"]["Ta-181-mf2.endf"]
                != pair["patched"]["files_sha256"]["Ta-181-mf2.endf"]
        {
            return Err("binary input identity is not established".into());
        }
    }
    Ok(())
}

#[test]
fn counts_precision_requires_complete_columns_matching_files_bound_refinement_and_binary_identity()
{
    {
        use sha2::{Digest, Sha256};
        let source_names = [
            "counts_reference.py",
            "counts_kernel.py",
            "generate_phase1.py",
            "generate.py",
            "Ta-181-mf2.endf",
        ];
        let output_names = ["p1b_counts.txt", "p1b_counts_eps.txt", "p1b_jacobian.txt"];
        let sources: HashMap<String, String> = source_names
            .iter()
            .chain(&output_names)
            .map(|name| ((*name).to_owned(), format!("test content for {name}")))
            .collect();
        let hashes = |names: &[&str]| -> serde_json::Value {
            names
                .iter()
                .map(|name| {
                    let hash: String = Sha256::digest(sources[*name].as_bytes())
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    ((*name).to_owned(), serde_json::Value::String(hash))
                })
                .collect::<serde_json::Map<_, _>>()
                .into()
        };
        let error = serde_json::json!({"grid": 0.001, "sammy": 0.002, "step": 0.0, "tail": 0.0, "total": 0.003});
        let counts: serde_json::Map<_, _> = std::iter::once("open".to_owned())
            .chain(
                TEMPERATURE_CENTRES_K
                    .iter()
                    .flat_map(|k| [-1.0, -0.5, 0.0, 0.5, 1.0].map(|d| format!("{}", k + d))),
            )
            .map(|name| (name, error.clone()))
            .collect();
        let derivatives: serde_json::Map<_, _> = ["open", "300", "1100"]
            .into_iter()
            .flat_map(|run| PARAMETERS.map(|name| format!("{run}_{name}")))
            .map(|name| (name, error.clone()))
            .collect();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/sammy-ta181/p1b_precision.json");
        let mut doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        doc["counts"] = counts.into();
        doc["derivatives"] = derivatives.into();
        doc["sources_sha256"] = hashes(&source_names);
        doc["outputs_sha256"] = hashes(&output_names);
        doc["third_level_counts"]["outputs_sha256"] = hashes(&output_names);
        assert!(CountsPrecision::parse(&doc.to_string(), &sources).is_ok());
        for value in [
            serde_json::Value::Null,
            serde_json::json!(-1.0),
            serde_json::json!("NaN"),
        ] {
            let mut bad = doc.clone();
            bad["counts"]["300"]["grid"] = value;
            assert!(CountsPrecision::parse(&bad.to_string(), &sources).is_err());
        }
        let mut bad = doc.clone();
        bad["derivatives"].as_object_mut().unwrap().remove("300_t0");
        assert!(CountsPrecision::parse(&bad.to_string(), &sources).is_err());
        let mut bad = doc.clone();
        bad["counts"]["300"]["total"] = serde_json::json!(0.0);
        assert!(CountsPrecision::parse(&bad.to_string(), &sources).is_err());
        let mut changed = sources.clone();
        changed.insert("p1b_counts.txt".into(), "changed reference".into());
        assert!(CountsPrecision::parse(&doc.to_string(), &changed).is_err());
    }
    {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/sammy-ta181");
        let doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("p1b_precision.json")).unwrap(),
        )
        .unwrap();
        let sources: HashMap<String, String> = [
            "counts_reference.py",
            "counts_kernel.py",
            "generate_phase1.py",
            "generate.py",
            "Ta-181-mf2.endf",
            "p1b_counts.txt",
            "p1b_counts_eps.txt",
            "p1b_jacobian.txt",
        ]
        .map(|name| {
            (
                name.to_owned(),
                std::fs::read_to_string(root.join(name)).unwrap(),
            )
        })
        .into_iter()
        .collect();
        assert!(CountsPrecision::parse(&doc.to_string(), &sources).is_ok());
        let indices: Vec<usize> = sources["p1b_counts.txt"]
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .enumerate()
            .filter_map(|(i, line)| {
                let e: f64 = line.split_whitespace().next().unwrap().parse().unwrap();
                (0.5..=7.313616).contains(&e).then_some(i)
            })
            .collect();
        let precision = CountsPrecision::parse(&doc.to_string(), &sources).unwrap();
        assert!(precision.qualifies_required_window(&indices));
        let mut wrong = indices.clone();
        wrong[0] += 1;
        assert!(!precision.qualifies_required_window(&wrong));
        let mut wrong_hash = doc.clone();
        wrong_hash["third_level_counts"]["window"]["bin_indices_sha256"] =
            serde_json::json!("0".repeat(64));
        assert!(
            !CountsPrecision::parse(&wrong_hash.to_string(), &sources)
                .unwrap()
                .qualifies_required_window(&indices)
        );
        for (pointer, value) in [
            ("/third_level_counts", serde_json::Value::Null),
            (
                "/third_level_counts/temperatures/300",
                serde_json::Value::Null,
            ),
            (
                "/third_level_counts/outputs_sha256/p1b_counts.txt",
                serde_json::json!("0".repeat(64)),
            ),
            ("/third_level_counts/window/bin_count", serde_json::json!(1)),
            (
                "/third_level_counts/window/energy_bounds_ev",
                serde_json::json!([0.5, 8.0]),
            ),
            (
                "/third_level_counts/temperatures/300/grid/levels",
                serde_json::json!([0, 1, 3]),
            ),
            (
                "/third_level_counts/temperatures/1100/sammy/next_change",
                serde_json::json!(1e10),
            ),
            (
                "/third_level_counts/temperatures/300/grid/next_change",
                serde_json::json!(-1.0),
            ),
            (
                "/cache_assembly/coarse_equivalence",
                serde_json::Value::Null,
            ),
            (
                "/cache_assembly/coarse_equivalence/cases/300/patched/energy_grid_sha256",
                serde_json::json!("0".repeat(64)),
            ),
            (
                "/cache_assembly/coarse_equivalence/cases/1100/original/files_sha256/SAMMY.H5",
                serde_json::json!("0".repeat(64)),
            ),
            (
                "/cache_assembly/coarse_equivalence/cases/300/patched/executable_sha256",
                serde_json::json!("0".repeat(64)),
            ),
        ] {
            let mut bad = doc.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(
                CountsPrecision::parse(&bad.to_string(), &sources).is_err(),
                "accepted {pointer}"
            );
        }
    }
}

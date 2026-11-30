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
        Ok(Self {
            counts,
            derivatives,
        })
    }
}

#[test]
fn counts_precision_requires_complete_measured_columns_and_matching_files() {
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
    let doc = serde_json::json!({"schema_version": 1, "counts": counts, "derivatives": derivatives,
        "sources_sha256": hashes(&source_names), "outputs_sha256": hashes(&output_names)});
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

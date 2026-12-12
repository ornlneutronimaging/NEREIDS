use nereids_core::units::EnergyScale;
use nereids_counts::{CountsData, Resolution};
use nereids_endf::resonance::ResonanceData;
use nereids_physics::{doppler, xs::CrossSectionPlan};
use std::io::{BufWriter, Write};
use std::process::{Command, Stdio};

pub fn regression(
    data: &CountsData,
    resolution: &Resolution,
    material: Option<(&ResonanceData, f64)>,
    interior: usize,
    level: usize,
) -> (f64, Vec<f64>) {
    let bins = data.open.len();
    let edges = &data.bin_edges_us;
    let scale = EnergyScale::nominal(25.);
    let plan = material.map(|(m, _)| CrossSectionPlan::new(m).unwrap());
    let mut features = Vec::new();
    let mut knots: Vec<_> = (0..=interior + 1)
        .map(|k| {
            if k == 0 {
                edges[0]
            } else if k == interior + 1 {
                edges[bins]
            } else {
                edges[0] * ((edges[bins] / edges[0]).ln() * k as f64 / (interior + 1) as f64).exp()
            }
        })
        .collect();
    if let Some(p) = &plan {
        let awr = material.unwrap().0.awr;
        features.extend(
            p.features()
                .unwrap()
                .into_iter()
                .map(|(e, w)| (e, w.max(doppler::doppler_width(e, awr, 296.).unwrap()))),
        );
        knots.extend(p.integration_breaks().into_iter().map(|e| scale.tof_us(e)));
    }
    let q = resolution
        .detector_quadrature(edges, &knots, &features, level, 4)
        .unwrap();
    let nodes = q.grid.nodes();
    let transmission = match plan {
        Some(plan) => {
            let energies: Vec<_> = q
                .source_nodes()
                .iter()
                .map(|t| scale.energy_ev(*t))
                .collect();
            let sigma = doppler::broaden(&plan, &energies, 296.).unwrap().sigma;
            q.interpolate(sigma.iter().map(|xs| xs.total).collect())
                .unwrap()
                .into_iter()
                .map(|s| (-s * material.unwrap().1).exp())
                .collect()
        }
        None => vec![1.; nodes.len()],
    };
    let mut child = Command::new(std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/support/beam_reference.py"
        ))
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("VECLIB_MAXIMUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stream = BufWriter::new(child.stdin.take().unwrap());
        let weights: usize = q.response.iter().map(Vec::len).sum();
        for n in [
            bins,
            nodes.len(),
            weights,
            interior,
            usize::from(material.is_some()),
        ] {
            stream.write_all(&(n as u64).to_le_bytes()).unwrap();
        }
        for &v in edges.iter() {
            stream.write_all(&v.to_le_bytes()).unwrap();
        }
        for y in data
            .open
            .iter()
            .chain(material.iter().flat_map(|_| &data.sample))
        {
            stream.write_all(&(*y as f64).to_le_bytes()).unwrap();
        }
        for &v in nodes.iter().chain(&transmission) {
            stream.write_all(&v.to_le_bytes()).unwrap();
        }
        let mut offset = 0_u64;
        stream.write_all(&offset.to_le_bytes()).unwrap();
        for row in &q.response {
            offset += row.len() as u64;
            stream.write_all(&offset.to_le_bytes()).unwrap();
        }
        for &(bin, _) in q.response.iter().flatten() {
            stream.write_all(&(bin as u64).to_le_bytes()).unwrap();
        }
        for &(_, w) in q.response.iter().flatten() {
            stream.write_all(&w.to_le_bytes()).unwrap();
        }
        stream.flush().unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "SciPy reference failed");
    serde_json::from_slice(&output.stdout).unwrap()
}

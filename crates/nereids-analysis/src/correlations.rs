use crate::{AnalysisError, Dataset, Measurement, Selection, region_mask};
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CountCorrelations {
    pub version: String,
    pub method: String,
    pub axis: crate::Axis,
    pub detected_count: usize,
    pub cautions: String,
    pub selection: Selection,
    pub windows: Vec<(usize, usize)>,
    pub excluded: Vec<usize>,
    pub pixels: Vec<(usize, usize)>,
    pub fold_bins: [usize; 2],
    pub groups: usize,
    pub sample: Vec<Correlation>,
    pub open: Vec<Correlation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Correlation {
    pub pair: String,
    pub lag: usize,
    pub pairs: usize,
    pub value: Option<f64>,
    pub standard_error: Option<f64>,
    pub reason: Option<String>,
}

#[derive(Default, Clone, Copy)]
struct Products {
    cross: f64,
    scale: f64,
    n: usize,
}

impl Products {
    fn add(&mut self, a: f64, b: f64) {
        self.cross += a * b;
        self.scale += 0.5 * (a * a + b * b);
        self.n += 1;
    }
    fn value(self) -> Option<f64> {
        if self.scale <= 0. || !self.scale.is_finite() {
            return None;
        }
        let r = self.cross / self.scale;
        r.is_finite().then_some(r)
    }
}

struct Graph {
    edges: [Vec<(usize, usize)>; 2],
    blocks: [Vec<Vec<usize>>; 2],
}

impl Graph {
    fn new(pixels: &[(usize, usize)]) -> Self {
        let index: BTreeMap<_, _> = pixels.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let edges = [1, 4].map(|d| {
            let mut pairs = vec![];
            for (i, &(y, x)) in pixels.iter().enumerate() {
                for other in [(y + d, x), (y, x + d)] {
                    if let Some(&j) = index.get(&other) {
                        pairs.push((i, j));
                    }
                }
            }
            pairs
        });
        let blocks = [8, 16].map(|side| {
            let mut map = BTreeMap::<_, Vec<_>>::new();
            for (i, &(y, x)) in pixels.iter().enumerate() {
                map.entry((y / side, x / side)).or_default().push(i);
            }
            map.into_values()
                .filter(|v| v.len() == side * side && v.len() < pixels.len())
                .collect()
        });
        Self { edges, blocks }
    }

    fn compute(
        &self,
        arm: &Array3<f64>,
        r: &CountCorrelations,
        omit: Option<usize>,
    ) -> Result<[[Products; 3]; 5], String> {
        let mut totals = [vec![0.; r.pixels.len()], vec![0.; r.pixels.len()]];
        let included = |t: usize| Some(t / 32) != omit && r.excluded.binary_search(&t).is_err();
        for &(begin, end) in &r.windows {
            for t in (begin..end).filter(|&t| included(t)) {
                for (a, &(y, x)) in totals[t / 32 % 2].iter_mut().zip(&r.pixels) {
                    let n = arm[[t, y, x]];
                    if !n.is_finite() || n < 0. || n.fract() != 0. {
                        return Err("Invalid raw count.".into());
                    }
                    *a += n;
                }
            }
        }
        for g in &mut totals {
            let mean = g.iter().sum::<f64>() / g.len() as f64;
            if mean <= 0. || !mean.is_finite() {
                return Err("Both gain folds need positive counts.".into());
            }
            for a in g {
                if *a == 0. {
                    return Err("Zero estimated pixel gain.".into());
                }
                *a /= mean;
            }
        }
        // Positive sums in the gain fold, gain normalization and row level bound cancellation.
        let roundoff = (2. * arm.dim().0 as f64 + 4. * r.pixels.len() as f64 + 8.) * f64::EPSILON;
        let mut sums = [[Products::default(); 3]; 5];
        for &(begin, end) in &r.windows {
            let mut prior = std::collections::VecDeque::new();
            for t in begin..end {
                if !included(t) {
                    continue;
                }
                let gain = &totals[1 - t / 32 % 2];
                let level = r.pixels.iter().map(|&(y, x)| arm[[t, y, x]]).sum::<f64>()
                    / gain.iter().sum::<f64>();
                let raw: Vec<_> = r
                    .pixels
                    .iter()
                    .zip(gain)
                    .map(|(&(y, x), g)| {
                        let a = arm[[t, y, x]];
                        let b = g * level;
                        if (a - b).abs() <= roundoff * a.max(b) {
                            0.
                        } else {
                            a - b
                        }
                    })
                    .collect();
                let residual: Vec<_> = raw.iter().zip(gain).map(|(a, g)| a / g.sqrt()).collect();
                let blocks = self.blocks.each_ref().map(|parts| {
                    parts
                        .iter()
                        .map(|v| {
                            v.iter().map(|&j| raw[j]).sum::<f64>()
                                / v.iter().map(|&j| gain[j]).sum::<f64>().sqrt()
                        })
                        .collect::<Vec<_>>()
                });
                prior.push_front((t, residual, blocks));
                prior.truncate(3);
                let (_, current, sub) = &prior[0];
                for (time, earlier, past) in &prior {
                    let lag = t - time;
                    if lag > 2 {
                        break;
                    }
                    for (k, edges) in self.edges.iter().enumerate() {
                        for &(i, j) in edges {
                            sums[k][lag].add(current[i], earlier[j]);
                            if lag > 0 {
                                sums[k][lag].add(current[j], earlier[i]);
                            }
                        }
                    }
                    if lag > 0 {
                        for (&a, &b) in current.iter().zip(earlier) {
                            sums[2][lag].add(a, b);
                        }
                        for k in 0..2 {
                            for (&a, &b) in sub[k].iter().zip(&past[k]) {
                                sums[3 + k][lag].add(a, b);
                            }
                        }
                    }
                }
            }
        }
        Ok(sums)
    }

    fn arm(
        &self,
        arm: &Array3<f64>,
        r: &CountCorrelations,
        ids: &BTreeSet<usize>,
    ) -> Vec<Correlation> {
        let all = self.compute(arm, r, None);
        let omitted: Vec<_> = ids
            .iter()
            .map(|&id| self.compute(arm, r, Some(id)).ok())
            .collect();
        let mut result = vec![];
        for (k, pair) in [
            "edge",
            "distance four",
            "same pixel",
            "8 by 8 sum",
            "16 by 16 sum",
            "edge minus distance four",
        ]
        .iter()
        .enumerate()
        {
            for lag in 0..3 {
                if lag == 0 && (2..5).contains(&k) {
                    continue;
                }
                let statistic = |s: &[[Products; 3]; 5]| {
                    if k == 5 {
                        Some(s[0][lag].value()? - s[1][lag].value()?)
                    } else {
                        s[k][lag].value()
                    }
                };
                let value = all.as_ref().ok().and_then(statistic);
                let pairs = all.as_ref().map_or(0, |s| {
                    if k == 5 {
                        s[0][lag].n.min(s[1][lag].n)
                    } else {
                        s[k][lag].n
                    }
                });
                let errors: Option<Vec<_>> = omitted
                    .iter()
                    .map(|s| s.as_ref().and_then(statistic))
                    .collect();
                let standard_error = errors.filter(|e| e.len() > 1 && value.is_some()).map(|e| {
                    let n = e.len() as f64;
                    let mean = e.iter().sum::<f64>() / n;
                    ((n - 1.) / n * e.iter().map(|v| (v - mean).powi(2)).sum::<f64>()).sqrt()
                });
                let reason = match &all {
                    Err(msg) => Some(msg.clone()),
                    _ if pairs == 0 => Some("No matched pairs.".into()),
                    _ if value.is_none() => Some("No resolved residual variance.".into()),
                    _ if standard_error.is_none() => Some(
                        "Insufficient gain folds or unresolved variation in a left-out group."
                            .into(),
                    ),
                    _ => None,
                };
                result.push(Correlation {
                    pair: (*pair).into(),
                    lag,
                    pairs,
                    value,
                    standard_error,
                    reason,
                });
            }
        }
        result
    }
}

/// Estimates dependence in a locally uniform patch of registered raw count pairs.
///
/// Windows are disjoint, sorted, half-open detector-bin ranges. An empty list selects the entire acquisition.
/// A true mask entry omits that time bin from both arms.
pub fn count_correlations(
    dataset: &Dataset,
    selection: &Selection,
    windows: &[(usize, usize)],
    mask: &[bool],
) -> Result<CountCorrelations, AnalysisError> {
    let Measurement::Counts {
        sample, open_beam, ..
    } = &dataset.measurement
    else {
        return Err(AnalysisError::Input(
            "Count dependence requires raw paired counts.".into(),
        ));
    };
    let (n, h, w) = sample.dim();
    let axis = &dataset.axis;
    if axis.kind != nereids_io::spectrum::SpectrumValueKind::BinEdges
        || axis.unit != nereids_io::spectrum::SpectrumUnit::TofMicroseconds
        || axis.values.len() != n + 1
        || axis.values.iter().any(|x| !x.is_finite())
        || axis.values.windows(2).any(|v| v[1] <= v[0])
    {
        return Err(AnalysisError::Input(
            "Supply one more finite, strictly increasing detector time edge than count bins."
                .into(),
        ));
    }
    if let Selection::Region(rects) = selection
        && rects
            .iter()
            .any(|r| r.x_start >= r.x_end || r.y_start >= r.y_end || r.x_end > w || r.y_end > h)
    {
        return Err(AnalysisError::Input(
            format!("Every rectangle must select a nonempty area inside the {h} × {w} detector.")
                .into(),
        ));
    }
    let windows = if windows.is_empty() {
        vec![(0, n)]
    } else {
        windows.to_vec()
    };
    if open_beam.dim() != sample.dim()
        || mask.len() != n
        || windows.iter().any(|&(a, b)| a >= b || b > n)
        || windows.windows(2).any(|r| r[0].1 > r[1].0)
    {
        return Err(AnalysisError::Input(
            "Check count dimensions, masks and time windows.".into(),
        ));
    }
    let selected = region_mask((h, w), selection, dataset.pixel_mask.as_ref())?;
    let pixels: Vec<_> = selected
        .indexed_iter()
        .filter_map(|(p, &v)| v.then_some(p))
        .collect();
    if pixels.is_empty() {
        return Err(AnalysisError::Input("No selected detector pixels.".into()));
    }
    let mut ids = BTreeSet::new();
    let mut fold_bins = [0; 2];
    for &(a, b) in &windows {
        for t in (a..b).filter(|&i| !mask[i]) {
            ids.insert(t / 32);
            fold_bins[t / 32 % 2] += 1;
        }
    }
    let mut r = CountCorrelations {
        method: "Opposite alternating 32-bin gain folds. Horizontal and vertical pairs pooled in both time directions. The difference uses the smaller pair count as its reported support. Delete one 32-bin group and refit gains for each jackknife replicate.".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        axis: dataset.axis.clone(),
        detected_count: dataset.detected_count,
        cautions: "Dependent counts can raise the deviance of a summed spectrum. Check the fit residuals for structure at resonance lines and use a flat patch to test for dependence. Check registration, stable gains and local uniformity. Gradients, drift and centering on a finite field can affect these estimates. No resolved excess does not establish independence. Correlations do not identify a detector mechanism.".into(),
        selection: selection.clone(),
        windows,
        excluded: (0..n).filter(|&i| mask[i]).collect(),
        pixels,
        fold_bins,
        groups: ids.len(),
        sample: vec![],
        open: vec![],
    };
    let graph = Graph::new(&r.pixels);
    r.sample = graph.arm(sample, &r, &ids);
    r.open = graph.arm(open_beam, &r, &ids);
    Ok(r)
}

#[cfg(test)]
pub(crate) fn check(mut data: Dataset) {
    let full = Selection::Region(vec![]);
    let mut mask = vec![false; 128];
    assert!(count_correlations(&data, &full, &[], &mask).is_err());
    data.axis = crate::Axis {
        values: (0..=128).map(f64::from).collect(),
        unit: nereids_io::spectrum::SpectrumUnit::TofMicroseconds,
        kind: nereids_io::spectrum::SpectrumValueKind::BinEdges,
    };
    for scale in [1., 5.] {
        let flat = Array3::from_shape_fn((128, 1, 6), |(_, _, x)| scale * (10 + x) as f64);
        let mut spike = flat.clone();
        spike[[0, 0, 0]] += 1.;
        data.measurement = Measurement::Counts {
            sample: flat.into(),
            open_beam: spike.into(),
            exposure: crate::Exposure::Override(1.),
        };
        let r = count_correlations(&data, &full, &[(0, 64), (64, 128)], &mask).unwrap();
        assert!(
            r.sample
                .iter()
                .all(|p| p.value.is_none() && p.standard_error.is_none() && p.reason.is_some())
        );
        assert!(r.open[0].value.is_some() && r.open[0].standard_error.is_none());
    }
    let rect = |a, b| crate::Rect {
        x_start: a,
        x_end: b,
        y_start: 0,
        y_end: 1,
    };
    for invalid in [rect(2, 9), rect(6, 4)] {
        assert!(
            count_correlations(
                &data,
                &Selection::Region(vec![rect(0, 3), invalid]),
                &[],
                &mask
            )
            .unwrap_err()
            .to_string()
            .contains("rectangle")
        );
    }
    for invalid in [41., 40., f64::NAN] {
        data.axis.values[42] = invalid;
        assert!(
            count_correlations(&data, &full, &[], &mask)
                .unwrap_err()
                .to_string()
                .contains("time edge")
        );
    }
    data.axis.values[42] = 42.;
    data.axis.values.pop();
    assert!(count_correlations(&data, &full, &[], &mask).is_err());
    data.axis.values.push(128.);
    let field = |signal: bool| {
        std::sync::Arc::new(Array3::from_shape_fn((128, 1, 6), |(t, _, x)| {
            let line = if t % 4 < 2 { 50. } else { 10. };
            if !signal {
                return line;
            }
            if (x / 2 + t) % 2 == 0 {
                line + 2.
            } else {
                line - 1.
            }
        }))
    };
    data.measurement = Measurement::Counts {
        sample: field(true),
        open_beam: field(false),
        exposure: crate::Exposure::Override(1.),
    };
    let r = count_correlations(&data, &full, &[], &mask).unwrap();
    assert_eq!((r.groups, r.fold_bins), (4, [64; 2]));
    assert!(r.method.contains("jackknife"));
    assert_eq!(r.sample[0].pairs, 5 * 128);
    assert_eq!(r.sample[8].pairs, 0);
    assert!((r.sample[0].value.unwrap() - 2. / 11.).abs() < 1e-12);
    assert!(r.open[0].value.is_none());
    assert!(r.sample[0].standard_error.is_some());
    assert_eq!(r.sample[1].pairs, 10 * 127);
    assert_eq!(r.sample[3].pairs, 2 * 128);
    assert!((r.sample[3].value.unwrap() - 1.).abs() < 1e-12);
    assert!((r.sample[1].value.unwrap() + r.sample[0].value.unwrap()).abs() < 1e-12);
    assert!((r.sample[6].value.unwrap() + 1.).abs() < 1e-12);
    assert!((r.sample[7].value.unwrap() - 1.).abs() < 1e-12);
    mask[3] = true;
    data.pixel_mask = Some(ndarray::Array2::from_shape_fn((1, 6), |(_, x)| x == 2));
    let r = count_correlations(&data, &full, &[(0, 64), (64, 128)], &mask).unwrap();
    assert_eq!(r.sample[0].pairs, 3 * 127);
    assert_eq!(r.sample[1].pairs, 6 * 124);
    assert_eq!(r.sample[2].pairs, 6 * 122);
    let single = count_correlations(&data, &Selection::Pixel(0, 0), &[], &mask).unwrap();
    assert_eq!(single.sample[0].pairs, 0);
    assert!(single.sample[0].reason.is_some());
    data.pixel_mask = None;
    let counts = std::sync::Arc::new(Array3::from_shape_fn((128, 8, 9), |(t, _, x)| {
        if x < 8 { 10. + (t % 2) as f64 } else { 10. }
    }));
    data.measurement = Measurement::Counts {
        sample: counts.clone(),
        open_beam: counts,
        exposure: crate::Exposure::Override(1.),
    };
    let blocks = count_correlations(&data, &full, &[], &mask).unwrap();
    assert_eq!(blocks.sample[8].pairs, 125);
    assert_eq!(blocks.sample[10].pairs, 0);
    let short = count_correlations(&data, &full, &[(0, 30)], &mask).unwrap();
    assert!(short.open[0].reason.as_ref().unwrap().contains("fold"));
}

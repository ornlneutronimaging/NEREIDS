use super::{AppState, Arc, run};
use crate::file_dialog::{DialogIntent, DialogOptions};
use nereids_analysis::{CountCorrelations, Dataset, Exposure, Measurement, count_correlations};
use std::sync::{Mutex, Weak, mpsc};

type Cube = ndarray::Array3<f64>;
type ResultView = Result<CountCorrelations, String>;

#[derive(Clone, Default)]
struct View {
    windows: String,
    exclusions: String,
    source: [Weak<Cube>; 2],
    measured: Option<Arc<SelectionInputs>>,
    pending: Option<Arc<Mutex<mpsc::Receiver<ResultView>>>>,
    result: Option<Arc<ResultView>>,
}

struct SelectionInputs {
    axis: nereids_analysis::Axis,
    regions: Vec<super::RoiSelection>,
    mask: Option<ndarray::Array2<bool>>,
}

impl SelectionInputs {
    fn matches(&self, state: &AppState) -> bool {
        self.axis == state.axis && self.regions == state.rois && self.mask == state.dead_pixels
    }
}

fn indices(text: &str) -> Result<Vec<usize>, String> {
    text.split_whitespace()
        .map(|s| s.parse().map_err(|_| "Use zero-based bin indices.".into()))
        .collect()
}

fn measure(
    state: &AppState,
    sample: &Arc<Cube>,
    open: &Arc<Cube>,
    view: &mut View,
    ctx: egui::Context,
) -> Result<(), String> {
    let Some(_) = state.rois.first() else {
        return Err("Shift-drag to select a flat patch first.".into());
    };
    let edges = indices(&view.windows)?;
    if edges.len() % 2 != 0 {
        return Err("Supply both ends of each time window.".into());
    }
    let windows: Vec<_> = edges.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    let mut mask = vec![false; sample.dim().0];
    for t in indices(&view.exclusions)? {
        *mask
            .get_mut(t)
            .ok_or("Excluded bin is outside the acquisition.")? = true;
    }
    let data = Dataset {
        axis: run::measured_axis(state).map_err(|e| e.to_string())?,
        geometry: state.geometry,
        incident_flux: None,
        endf_library: None,
        pixel_mask: state.dead_pixels.clone(),
        detected_count: state.detected_count(),
        measurement: Measurement::Counts {
            sample: sample.clone(),
            open_beam: open.clone(),
            // The arm diagnostics use raw counts independently of exposure.
            exposure: Exposure::Override(1.),
        },
    };
    let region = run::selected_region(state);
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .spawn(move || {
            let value =
                count_correlations(&data, &region, &windows, &mask).map_err(|e| e.to_string());
            let _ = tx.send(value);
            ctx.request_repaint();
        })
        .map_err(|e| e.to_string())?;
    view.measured = Some(Arc::new(SelectionInputs {
        axis: state.axis.clone(),
        regions: state.rois.clone(),
        mask: state.dead_pixels.clone(),
    }));
    view.pending = Some(Arc::new(Mutex::new(rx)));
    view.result = None;
    Ok(())
}

fn rows(ui: &mut egui::Ui, r: &CountCorrelations) {
    ui.label(format!(
        "Last selection · {} pixels · windows {:?} · {} omitted bins",
        r.pixels.len(),
        r.windows,
        r.excluded.len()
    ));
    ui.label(format!(
        "{} groups · {} and {} bins in gain folds",
        r.groups, r.fold_bins[0], r.fold_bins[1]
    ));
    ui.label(format!(
        "Automatic detection excluded {} pixels before time masking.",
        r.detected_count
    ));
    ui.label(&r.method);
    ui.label(&r.cautions);
    ui.label("Compare edge minus distance four with its grouped uncertainty. A coherent excess across controls is evidence against independent counts.");
    for (label, arm) in [("Sample", &r.sample), ("Open beam", &r.open)] {
        ui.collapsing(label, |ui| {
            for row in arm {
                let value = |v: Option<f64>| {
                    v.map(|x| format!("{x:.5}"))
                        .unwrap_or_else(|| "unavailable".into())
                };
                ui.label(format!(
                    "{} · lag {} · {} pairs{} · {} (SE {})",
                    row.pair,
                    row.lag,
                    row.pairs,
                    if row.pair == "edge minus distance four" {
                        " (minimum)"
                    } else {
                        ""
                    },
                    value(row.value),
                    value(row.standard_error)
                ));
                if let Some(reason) = &row.reason {
                    ui.label(reason);
                }
            }
        });
    }
}

pub(super) fn panel(ui: &mut egui::Ui, state: &mut AppState) {
    let (Some(sample), Some(open)) = (&state.sample_data, &state.open_beam_data) else {
        ui.label("Load both raw count arms.");
        return;
    };
    if sample.dim().1 * sample.dim().2 == 1 {
        ui.label("Spatial checks unavailable for a summed spectrum or one pixel.");
        if let Some(s) = state
            .counts_pixel
            .as_ref()
            .and_then(|c| c.sensitivity.as_ref())
        {
            for (i, t) in s.targets.iter().enumerate() {
                if let Some([a, b]) = t.lag_products {
                    ui.label(format!(
                        "Term {} · fitted score products at lags one and two · {a:.4e} · {b:.4e}",
                        i + 1
                    ));
                }
            }
        }
        return;
    }
    let id = ui.id().with("count_dependence");
    let mut view = ui.data_mut(|d| d.get_temp::<View>(id)).unwrap_or_default();
    let source = [Arc::downgrade(sample), Arc::downgrade(open)];
    if !source.iter().zip(&view.source).all(|(x, y)| x.ptr_eq(y)) {
        view = View {
            source,
            ..Default::default()
        };
    }
    if view.measured.as_ref().is_some_and(|v| !v.matches(state)) {
        view.pending = None;
        view.measured = None;
        view.result = None;
    }
    if let Some(rx) = &view.pending {
        let outcome = rx.lock().unwrap().try_recv();
        match outcome {
            Err(mpsc::TryRecvError::Empty) => {
                ui.spinner();
            }
            result => {
                view.pending = None;
                view.result =
                    Some(Arc::new(result.unwrap_or_else(|_| {
                        Err("Count diagnostic interrupted.".into())
                    })));
            }
        }
    }
    ui.label("Select a flat patch. Enter bin windows as start and exclusive end pairs separated by spaces. Leave blank for all bins.");
    let changed = ui.text_edit_singleline(&mut view.windows).changed();
    ui.label("Excluded bins, separated by spaces");
    if ui.text_edit_singleline(&mut view.exclusions).changed() || changed {
        view.pending = None;
        view.result = None;
    }
    if ui
        .add_enabled(
            view.pending.is_none(),
            egui::Button::new("Measure count dependence"),
        )
        .clicked()
        && let Err(e) = measure(state, sample, open, &mut view, ui.ctx().clone())
    {
        view.result = Some(Arc::new(Err(e)));
    }
    match view.result.as_deref() {
        Some(Ok(r)) => {
            rows(ui, r);
            if ui.button("Save count dependence").clicked()
                && let Ok(json) = serde_json::to_vec_pretty(r)
            {
                state.file_dialogs.save_file(
                    DialogIntent::SaveDependence(json),
                    DialogOptions {
                        file_name: Some("count-dependence.json".into()),
                        filters: vec![("JSON", &["json"])],
                        ..Default::default()
                    },
                );
            }
        }
        Some(Err(e)) => {
            ui.label(e);
        }
        _ => {}
    }
    ui.data_mut(|d| d.insert_temp(id, view));
}

#[cfg(test)]
pub(super) fn check() {
    let mut state = AppState::default();
    state.axis.values = (1..130).map(f64::from).collect();
    state.axis.kind = nereids_analysis::SpectrumValueKind::BinEdges;
    state.rois.push(super::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 6,
    });
    let raw = Arc::new(Cube::from_shape_fn((128, 1, 6), |(i, _, x)| {
        10. + [1., 1., -2., -2., 1., 1.][x] * if i % 2 == 0 { 1. } else { -1. }
    }));
    let mut view = View {
        windows: "0 64 64 128".into(),
        ..Default::default()
    };
    measure(&state, &raw, &raw, &mut view, egui::Context::default()).unwrap();
    let selected = view.measured.as_ref().unwrap();
    assert!(selected.matches(&state));
    state.rois[0].x_start = 1;
    assert!(!selected.matches(&state));
    state.rois[0].x_start = 0;
    state.dead_pixels = Some(ndarray::Array2::from_elem((1, 6), true));
    assert!(!selected.matches(&state));
    let r = view
        .pending
        .unwrap()
        .lock()
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    let bytes = serde_json::to_vec(&r).unwrap();
    let saved: CountCorrelations = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(saved.windows, [(0, 64), (64, 128)]);
    assert_eq!((saved.sample[0].pairs, saved.open[1].pairs), (640, 1260));
    assert_eq!(saved.open[1].lag, 1);
    assert!((saved.sample[0].value.unwrap() - 2. / 11.).abs() < 1e-12);
}

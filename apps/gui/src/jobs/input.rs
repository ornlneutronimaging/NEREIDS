use super::{AppState, Operation};
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct PendingInput(Arc<dyn Fn(&mut AppState) + Send + Sync>);

impl PendingInput {
    pub(crate) fn install(&self, state: &mut AppState) {
        (self.0)(state)
    }

    pub(crate) fn capture(w: &AppState) -> Self {
        // Only the input is suspended. Edits to other panels remain live.
        macro_rules! keep {
            ($($field:ident),+ $(,)?) => {{
                $(let $field = w.$field.clone();)+
                Self(Arc::new(move |next| {$(next.$field = $field.clone();)+}))
            }};
        }
        keep!(
            input_mode,
            kind_override,
            tiff,
            angles,
            units,
            sources,
            sample_path,
            open_beam_path,
            hdf5_path,
            hdf5_ob_path,
            spectrum_path,
            sample_data,
            open_beam_data,
            open_beam_tof_axis,
            axis,
            preview_image,
            nexus_metadata,
            nexus_probe_error,
            hdf5_tree,
            geometry,
            file_geometry,
            offset_subtracted,
            event_height,
            event_width,
            event_tof_min_us,
            event_tof_max_us,
            event_n_bins,
            applied_event_params,
            applied_window_entered,
            file_dead_pixels,
            beam_dead_pixels,
            dead_pixels,
            detected_dead_pixels,
            detected_total,
            proton_charge_sample,
            proton_charge_ob,
            counts_charge_ratio_override,
            provenance_log,
            load_error,
        )
    }
}

pub(crate) fn resume_input(
    state: &mut AppState,
    op: Operation,
    run: impl FnOnce(&mut AppState) + Send + 'static,
) {
    let pending = state.pending_input.clone();
    let axis = state.tiff.axis.clone();
    super::start(state, op, move |next| {
        if let Some(input) = pending {
            input.install(next);
            next.tiff.axis = axis;
        }
        run(next);
    });
}

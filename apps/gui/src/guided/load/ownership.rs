use super::*;
use nereids_io::nexus::{MultiAngleMode, NexusMetadata};
use std::path::Path;

struct Arm {
    path: Option<PathBuf>,
    source: Option<Arc<Source>>,
    angle: MultiAngleMode,
}

impl Arm {
    fn same(&self, other: &Self) -> bool {
        self.path == other.path
            && self.angle == other.angle
            && match (&self.source, &other.source) {
                (Some(a), Some(b)) => a.same_files(b),
                (None, None) => true,
                _ => false,
            }
    }
}

pub(crate) struct Previous {
    sample: Arm,
    beam: Arm,
    mode: InputMode,
    spectrum: Option<Arc<Source>>,
}

impl Previous {
    pub(crate) fn read(s: &AppState) -> Self {
        Self {
            mode: s.input_mode,
            spectrum: s.sources.spectrum.clone(),
            sample: Arm {
                path: s.hdf5_path.as_ref().or(s.sample_path.as_ref()).cloned(),
                source: s.sources.sample.clone(),
                angle: s.angles.sample,
            },
            beam: Arm {
                path: s
                    .hdf5_ob_path
                    .as_ref()
                    .or(s.open_beam_path.as_ref())
                    .cloned(),
                source: s.sources.beam.clone(),
                angle: s.angles.beam,
            },
        }
    }

    pub(super) fn same_transmission(&self, s: &AppState) -> bool {
        self.mode == s.input_mode
            && self.sample.same(&Self::read(s).sample)
            && match (&self.spectrum, &s.sources.spectrum) {
                (Some(a), Some(b)) => a.same_files(b),
                (None, None) => true,
                _ => false,
            }
    }

    pub(crate) fn check_exposure(&self, s: &mut AppState) {
        let next = Self::read(s);
        let sample = self.mode != next.mode || !self.sample.same(&next.sample);
        let beam = self.mode != next.mode || !self.beam.same(&next.beam);
        if s.input_mode == InputMode::TransmissionTiff && !self.same_transmission(s) {
            s.unweighted = false;
        }
        if sample {
            s.proton_charge_sample = None;
        }
        if beam {
            s.proton_charge_ob = None;
        }
        if sample || beam {
            s.counts_charge_ratio_override = None;
        }
    }
}

fn changed(source: &Option<Arc<Source>>, path: Option<&Path>) -> bool {
    source.as_ref().is_some_and(|prior| {
        path.and_then(Source::baseline)
            .is_none_or(|next| !prior.same_files(&next))
    })
}

impl AppState {
    pub(super) fn detector_for(&mut self, meta: &NexusMetadata) {
        let side = crate::state::DEFAULT_DETECTOR_SIZE;
        (self.event_height, self.event_width) = meta
            .histogram_shape
            .map(|[_, h, w, _]| (h, w))
            .unwrap_or((side, side));
    }

    pub(super) fn check_choices(&mut self) {
        if self.angles.sample != MultiAngleMode::Error
            && changed(&self.sources.sample, self.hdf5_path.as_deref())
        {
            self.angles.sample = MultiAngleMode::Error;
        }
        if self.angles.beam != MultiAngleMode::Error
            && changed(&self.sources.beam, self.hdf5_ob_path.as_deref())
        {
            self.angles.beam = MultiAngleMode::Error;
        }
        if let Some(path) = self.spectrum_path.clone()
            && (changed(&self.sources.spectrum, Some(&path))
                || self.input_mode == InputMode::TransmissionTiff
                    && changed(&self.sources.sample, self.sample_path.as_deref()))
        {
            self.select_spectrum(path);
            self.tiff.format = None;
        }
    }

    pub(super) fn keep_settings(&mut self, old: &Self) {
        self.proton_charge_sample = old.proton_charge_sample;
        self.proton_charge_ob = old.proton_charge_ob;
        self.counts_charge_ratio_override = old.counts_charge_ratio_override;
        let previous = Previous::read(old);
        previous.check_exposure(self);
        if old.calibration.is_some() {
            self.geometry = old.geometry;
        } else if previous.sample.same(&Previous::read(self).sample) {
            if old.geometry.flight_path_m != old.file_geometry.flight_path_m {
                self.geometry.flight_path_m = old.geometry.flight_path_m;
                self.file_geometry.flight_path_m = None;
            }
            if old.geometry.time_zero_us != old.file_geometry.time_zero_us {
                self.geometry.time_zero_us = old.geometry.time_zero_us;
                self.file_geometry.time_zero_us = None;
                self.offset_subtracted = Some(false);
            }
        }
    }
}

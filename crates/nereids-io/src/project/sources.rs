use super::fingerprint::{digest, hex};
use super::{IoError, ProjectSnapshot};
use ring::digest::SHA256;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sources {
    pub sample: Option<Arc<Source>>,
    pub beam: Option<Arc<Source>>,
    pub spectrum: Option<Arc<Source>>,
    pub uncertainty: Option<Arc<Source>>,
    pub pulse: Option<Arc<Source>>,
    #[serde(default)]
    pub fit_pulse: Option<Arc<Source>>,
    #[serde(default)]
    pub map_pulse: Option<Arc<Source>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Arc<ReferenceSources>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReferenceSources {
    sample: Option<Arc<Source>>,
    beam: Option<Arc<Source>>,
    spectrum: Option<Arc<Source>>,
    uncertainty: Option<Arc<Source>>,
    pub pulse: Option<Arc<Source>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Source {
    path: PathBuf,
    at_load: bool,
    sha256: BTreeMap<PathBuf, String>,
}

impl Source {
    fn read(path: &Path, at_load: bool) -> Result<Self, IoError> {
        let paths = if path.is_dir() {
            crate::tiff::folder_paths(path, None)?
        } else {
            vec![path.to_owned()]
        };
        let mut sha256 = BTreeMap::new();
        for file in paths {
            let error = |e| IoError::FileNotFound(file.display().to_string(), e);
            if !file.metadata().map_err(error)?.is_file() {
                return Err(IoError::InvalidParameter(format!(
                    "Expected a regular file at {}",
                    file.display()
                )));
            }
            let hash = std::fs::File::open(&file).and_then(digest).map_err(error)?;
            sha256.insert(file, hash);
        }
        Ok(Self {
            path: path.to_owned(),
            at_load,
            sha256,
        })
    }

    pub fn record<T>(
        slot: &mut Option<Arc<Self>>,
        path: &Path,
        result: Result<T, IoError>,
    ) -> Result<T, IoError> {
        let loaded = result?;
        *slot = Some(Arc::new(Self::read(path, true)?));
        Ok(loaded)
    }

    pub fn from_bytes(path: &Path, bytes: &[u8]) -> Arc<Self> {
        let hash = hex(ring::digest::digest(&SHA256, bytes));
        Arc::new(Self {
            path: path.to_owned(),
            at_load: true,
            sha256: BTreeMap::from([(path.to_owned(), hash)]),
        })
    }

    fn at_link(self: &Arc<Self>, path: &Path) -> Arc<Self> {
        if self.path == path {
            return self.clone();
        }
        let sha256 = self
            .sha256
            .iter()
            .map(|(file, hash)| {
                let dest = if file == &self.path {
                    path.to_owned()
                } else {
                    path.join(file.strip_prefix(&self.path).unwrap_or(file))
                };
                (dest, hash.clone())
            })
            .collect();
        Arc::new(Self {
            path: path.to_owned(),
            sha256,
            at_load: self.at_load,
        })
    }

    pub fn same_files(&self, other: &Self) -> bool {
        fn files(source: &Source) -> impl Iterator<Item = (&Path, &String)> {
            source
                .sha256
                .iter()
                .map(|(path, hash)| (path.strip_prefix(&source.path).unwrap_or(path), hash))
        }
        files(self).eq(files(other))
    }

    pub fn baseline(path: &Path) -> Option<Arc<Self>> {
        Self::read(path, false).ok().map(Arc::new)
    }
}

impl From<&Sources> for ReferenceSources {
    fn from(s: &Sources) -> Self {
        Self {
            sample: s.sample.clone(),
            beam: s.beam.clone(),
            spectrum: s.spectrum.clone(),
            uncertainty: s.uncertainty.clone(),
            pulse: s.pulse.clone(),
        }
    }
}

impl Sources {
    pub(super) fn with_baselines(s: &ProjectSnapshot) -> Self {
        let mut sources = s.sources.clone();
        let nexus = matches!(s.input_mode.as_str(), "hdf5_histogram" | "hdf5_event")
            || (s.input_mode.is_empty() && s.hdf5_path.is_some());
        for (slot, link) in [
            (
                &mut sources.sample,
                if nexus {
                    s.hdf5_path.as_ref().or(s.sample_path.as_ref())
                } else {
                    s.sample_path.as_ref().or(s.hdf5_path.as_ref())
                },
            ),
            (
                &mut sources.beam,
                if nexus {
                    s.hdf5_ob_path.as_ref().or(s.open_beam_path.as_ref())
                } else {
                    s.open_beam_path.as_ref().or(s.hdf5_ob_path.as_ref())
                },
            ),
            (&mut sources.spectrum, s.spectrum_path.as_ref()),
            (&mut sources.pulse, s.tabulated_path.as_ref()),
        ] {
            if let Some(path) = link.map(Path::new) {
                *slot = match slot {
                    Some(saved) => Some(saved.at_link(path)),
                    None => Source::baseline(path),
                };
            }
        }
        if let Some(path) = s.tabulated_path.as_deref().map(Path::new) {
            for entry in [&mut sources.fit_pulse, &mut sources.map_pulse]
                .into_iter()
                .flatten()
            {
                *entry = entry.at_link(path);
            }
        }
        sources
    }

    pub fn warning(&self, linked: bool) -> Option<String> {
        let mut changes = BTreeSet::new();
        let data = [&self.sample, &self.beam, &self.spectrum, &self.uncertainty];
        for source in data
            .into_iter()
            .filter(|_| linked)
            .chain([&self.pulse, &self.fit_pulse, &self.map_pulse])
            .chain(self.reference.iter().map(|r| &r.pulse))
            .chain(
                self.reference
                    .iter()
                    .filter(|_| linked)
                    .flat_map(|r| [&r.sample, &r.beam, &r.spectrum, &r.uncertainty]),
            )
            .flatten()
        {
            match Source::read(&source.path, false) {
                Ok(current) => {
                    for file in source.sha256.keys().chain(current.sha256.keys()) {
                        if source.sha256.get(file) != current.sha256.get(file) {
                            changes.insert(format!("Source changed: {}", file.display()));
                        }
                    }
                }
                Err(e) => {
                    changes.insert(format!("Could not verify {}: {e}", source.path.display()));
                }
            }
        }
        (!changes.is_empty()).then(|| {
            format!(
                "{}\nSaved inputs and results retained. Check the source files before reloading.",
                changes.into_iter().collect::<Vec<_>>().join("\n")
            )
        })
    }
}

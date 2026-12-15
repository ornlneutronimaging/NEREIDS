use super::{IoError, ProjectSnapshot};
use ring::digest::{Context, Digest, SHA256};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sources {
    pub sample: Option<Arc<Source>>,
    pub beam: Option<Arc<Source>>,
    pub spectrum: Option<Arc<Source>>,
    pub uncertainty: Option<Arc<Source>>,
    pub pulse: Option<Arc<Source>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Source {
    path: PathBuf,
    at_load: bool,
    sha256: BTreeMap<PathBuf, String>,
}

fn hex(hash: Digest) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in hash.as_ref() {
        write!(out, "{byte:02x}").unwrap();
    }
    out
}

fn digest(mut input: impl Read) -> std::io::Result<String> {
    let mut hash = Context::new(&SHA256);
    let mut bytes = vec![0; 128 * 1024];
    loop {
        let n = input.read(&mut bytes)?;
        if n == 0 {
            return Ok(hex(hash.finish()));
        }
        hash.update(&bytes[..n]);
    }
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

impl Sources {
    pub(super) fn with_baselines(s: &ProjectSnapshot) -> Self {
        let mut sources = s.sources.clone();
        for (slot, link) in [
            (
                &mut sources.sample,
                s.sample_path.as_ref().or(s.hdf5_path.as_ref()),
            ),
            (
                &mut sources.beam,
                s.open_beam_path.as_ref().or(s.hdf5_ob_path.as_ref()),
            ),
            (&mut sources.spectrum, s.spectrum_path.as_ref()),
            (&mut sources.pulse, s.tabulated_path.as_ref()),
        ] {
            if slot.is_none()
                && let Some(path) = link
            {
                *slot = Source::baseline(Path::new(path));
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
            .chain([&self.pulse])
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

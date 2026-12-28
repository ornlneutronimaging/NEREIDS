use super::*;
use flate2::{Compression, write::ZlibEncoder};
use hdf5::filters::Filter;
use hdf5_metno_sys::h5d::{H5Dread_chunk2, H5Dwrite_chunk};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Weak;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stamp {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

impl Stamp {
    pub(super) fn read(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let meta = path.metadata().ok()?;
        Some(Self {
            len: meta.len(),
            modified: meta.modified().ok()?,
            #[cfg(unix)]
            device: meta.dev(),
            #[cfg(unix)]
            inode: meta.ino(),
        })
    }
}

/// Weak identities for the arrays stored in one version of a project.
#[derive(Clone, Debug)]
pub struct SavedCubes {
    path: PathBuf,
    stamp: Stamp,
    arrays: HashMap<&'static str, Weak<Array3<f64>>>,
}

impl SavedCubes {
    pub(super) fn capture(
        path: &Path,
        stamp: Option<Stamp>,
        snap: &ProjectSnapshot,
        embedded: Option<&EmbeddedData<'_>>,
    ) -> Option<Self> {
        let shared = |array: &Option<Arc<Array3<f64>>>, actual: Option<&Array3<f64>>| {
            array
                .as_ref()
                .filter(|a| actual.is_some_and(|v| std::ptr::eq(v, a.as_ref())))
                .map(Arc::downgrade)
        };
        let arrays = [
            (
                "sample",
                shared(&snap.sample_data, embedded.and_then(|e| e.sample)),
            ),
            (
                "open_beam",
                shared(&snap.open_beam_data, embedded.and_then(|e| e.open_beam)),
            ),
            ("normalized", snap.normalized.as_ref().map(Arc::downgrade)),
            (
                "normalized_uncertainty",
                snap.normalized_uncertainty.as_ref().map(Arc::downgrade),
            ),
        ]
        .into_iter()
        .filter_map(|(name, array)| Some((name, array?)))
        .collect();
        Some(Self {
            path: path.to_owned(),
            stamp: stamp?,
            arrays,
        })
    }

    /// Follow an atomic rename while retaining the identity of the staged file.
    pub fn relocated(mut self, path: &Path) -> Self {
        self.path = path.to_owned();
        self
    }

    fn unchanged(&self) -> bool {
        Stamp::read(&self.path).as_ref() == Some(&self.stamp)
    }

    fn open(&self, target: &Path) -> Option<hdf5::File> {
        #[cfg(unix)]
        let same_device = self.stamp.device == Stamp::read(target)?.device;
        #[cfg(not(unix))]
        let same_device = self.path.canonicalize().ok()?.components().next()
            == target.canonicalize().ok()?.components().next();
        if self.arrays.is_empty() || !same_device || !self.unchanged() {
            return None;
        }
        let file = hdf5::File::open(&self.path).ok()?;
        self.unchanged().then_some(file)
    }
}

pub(super) struct CubeWriter<'a> {
    progress: Option<&'a dyn SaveProgress>,
    total: usize,
    done: usize,
    source: Option<(&'a SavedCubes, hdf5::File)>,
}

impl<'a> CubeWriter<'a> {
    pub(super) fn new(
        snap: &'a ProjectSnapshot,
        embedded: Option<&EmbeddedData<'_>>,
        target: &Path,
    ) -> Result<Self, IoError> {
        let total = [
            embedded.and_then(|d| d.sample),
            embedded.and_then(|d| d.open_beam),
            snap.normalized.as_deref(),
            snap.normalized_uncertainty.as_deref(),
        ]
        .into_iter()
        .flatten()
        .map(|a| a.len() * size_of::<f64>())
        .sum();

        let source = snap
            .saved_cubes
            .as_ref()
            .and_then(|s| Some((s, s.open(target)?)));
        let mut writer = Self {
            source,
            total,
            done: 0,
            progress: snap.save_progress.as_deref(),
        };
        writer.advance(0)?;
        Ok(writer)
    }

    fn advance(&mut self, bytes: usize) -> Result<(), IoError> {
        self.done += bytes;
        if self
            .progress
            .is_some_and(|p| p.update(self.done, self.total))
        {
            return Err(IoError::WriteError("Cancelled".into()));
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(), IoError> {
        if let Some((saved, _)) = self.source
            && !saved.unchanged()
        {
            return Err(hdf5_err(
                "save project",
                "source changed while copying data",
            ));
        }
        Ok(())
    }

    fn reusable(
        &self,
        path: &str,
        name: &str,
        array: &Array3<f64>,
    ) -> Option<(hdf5::Dataset, usize, u8)> {
        let (saved, file) = self.source.as_ref()?;
        if !std::ptr::eq(saved.arrays.get(name)?.upgrade()?.as_ref(), array) {
            return None;
        }
        let ds = file.dataset(path).ok()?;
        let [Filter::Deflate(level)] = ds.filters()[..] else {
            return None;
        };
        let [frames, rows, cols] = ds.chunk()?[..] else {
            return None;
        };
        if ds.loc_info().ok()?.fileno != file.loc_info().ok()?.fileno
            || !ds.dtype().ok()?.is::<f64>()
            || ds.shape() != array.shape()
            || (rows, cols) != (array.dim().1, array.dim().2)
            || frames.checked_mul(rows)?.checked_mul(cols)? > (128 << 20) / size_of::<f64>()
            || ds.num_chunks()? != array.dim().0.div_ceil(frames)
        {
            return None;
        }
        Some((ds, frames, level))
    }

    pub(super) fn write(
        &mut self,
        group: &hdf5::Group,
        name: &str,
        array: &Array3<f64>,
    ) -> Result<(), IoError> {
        if array.is_empty() {
            return Ok(());
        }
        let path = format!("{}/{name}", group.name());
        let (n, rows, cols) = array.dim();
        let reuse = self.reusable(&path, name, array);
        let frame_bytes = rows * cols * size_of::<f64>();
        let batch = ((2 << 20) / frame_bytes).clamp(1, n.min(256));
        let (frames, level) = reuse.as_ref().map_or((batch, 3), |(_, f, l)| (*f, *l));
        let ds = group
            .new_dataset::<f64>()
            .shape(array.dim())
            .chunk((frames, rows, cols))
            .deflate(level)
            .create(name)
            .map_err(|e| hdf5_err(&path, e))?;
        if let Some((source, _, _)) = reuse {
            let mut bytes = Vec::new();
            for i in 0..n.div_ceil(frames) {
                let info = source
                    .chunk_info(i)
                    .ok_or_else(|| hdf5_err(&path, "missing chunk"))?;
                let offset = [(i * frames) as u64, 0, 0];
                if info.offset != offset || info.size > 256 << 20 {
                    return Err(hdf5_err(&path, "invalid chunk"));
                }
                bytes.resize(info.size as usize, 0);
                let mut mask = 0;
                let mut size = bytes.len();
                // SAFETY: the source has rank three and the in/out size bounds the writable buffer.
                let status = hdf5::sync::sync(|| unsafe {
                    H5Dread_chunk2(
                        source.id(),
                        0,
                        offset.as_ptr(),
                        &mut mask,
                        bytes.as_mut_ptr().cast(),
                        &mut size,
                    )
                });
                if status < 0 || size != bytes.len() {
                    return Err(hdf5_err(&path, "read chunk"));
                }
                write_chunk(&ds, offset, mask, &bytes)?;
                self.advance(frames.min(n - i * frames) * frame_bytes)?;
            }
        } else {
            let workers = std::thread::available_parallelism()
                .map_or(1, |n| n.get().saturating_sub(1).clamp(1, 8));
            let count = n.div_ceil(frames);
            for start in (0..count).step_by(workers) {
                let chunks = (start..count.min(start + workers))
                    .into_par_iter()
                    .map(|i| {
                        let first = i * frames;
                        let end = (first + frames).min(n);
                        let view = array.slice_axis(ndarray::Axis(0), (first..end).into());
                        let data = view.as_standard_layout();
                        let mut encoder =
                            ZlibEncoder::new(Vec::new(), Compression::new(level.into()));
                        encoder.write_all(bytemuck::cast_slice(data.as_slice().unwrap()))?;
                        let padding = (frames - (end - first)) * frame_bytes;
                        if padding > 0 {
                            encoder.write_all(&vec![0; padding])?;
                        }
                        encoder.finish()
                    })
                    .collect::<std::io::Result<Vec<_>>>()
                    .map_err(|e| hdf5_err(&path, e))?;
                for (i, bytes) in chunks.iter().enumerate() {
                    let first = (start + i) * frames;
                    write_chunk(&ds, [first as u64, 0, 0], 0, bytes)?;
                    self.advance(frames.min(n - first) * frame_bytes)?;
                }
            }
        }
        Ok(())
    }
}

fn write_chunk(
    ds: &hdf5::Dataset,
    offset: [u64; 3],
    mask: u32,
    data: &[u8],
) -> Result<(), IoError> {
    // SAFETY: the dataset has rank three and the compressed slice is live for the entire call.
    let status = hdf5::sync::sync(|| unsafe {
        H5Dwrite_chunk(
            ds.id(),
            0,
            mask,
            offset.as_ptr(),
            data.len(),
            data.as_ptr().cast(),
        )
    });
    if status < 0 {
        return Err(hdf5_err(&ds.name(), "write chunk"));
    }
    Ok(())
}

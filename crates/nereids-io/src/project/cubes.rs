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
    device: u64,
    inode: u64,
    changed: (i64, i64),
}

impl Stamp {
    pub(super) fn read(path: &Path) -> Option<Self> {
        Self::from_metadata(&path.metadata().ok()?)
    }

    #[cfg(not(unix))]
    pub(super) fn from_metadata(_: &std::fs::Metadata) -> Option<Self> {
        None
    }

    #[cfg(unix)]
    pub(super) fn from_metadata(meta: &std::fs::Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        Some(Self {
            len: meta.len(),
            modified: meta.modified().ok()?,
            device: meta.dev(),
            inode: meta.ino(),
            changed: (meta.ctime(), meta.ctime_nsec()),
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

    fn unchanged(&self) -> bool {
        Stamp::read(&self.path).as_ref() == Some(&self.stamp)
    }

    fn open(&self, target: &Path) -> Option<hdf5::File> {
        if self.stamp.device != Stamp::read(target)?.device || !self.unchanged() {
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
    source: Option<&'a SavedCubes>,
    target: &'a Path,
}

impl<'a> CubeWriter<'a> {
    pub(super) fn new(
        snap: &'a ProjectSnapshot,
        embedded: Option<&EmbeddedData<'_>>,
        target: &'a Path,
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

        let mut writer = Self {
            source: snap.saved_cubes.as_ref(),
            target,
            total,
            done: 0,
            progress: snap.save_progress.as_deref(),
        };
        writer.report(0)?;
        Ok(writer)
    }

    fn report(&mut self, bytes: usize) -> Result<(), IoError> {
        self.done = self.done.max(bytes);
        if self
            .progress
            .is_some_and(|p| p.update(self.done, self.total))
        {
            return Err(IoError::WriteError("Cancelled".into()));
        }
        Ok(())
    }

    fn reusable(
        &self,
        path: &str,
        name: &str,
        array: &Array3<f64>,
    ) -> Option<(hdf5::Dataset, usize, u8)> {
        let saved = self.source?;
        if !std::ptr::eq(saved.arrays.get(name)?.upgrade()?.as_ref(), array) {
            return None;
        }
        let file = saved.open(self.target)?;
        let ds = file.dataset(path).ok()?;
        let [Filter::Deflate(level)] = ds.filters()[..] else {
            return None;
        };
        let [frames, rows, cols] = ds.chunk()?[..] else {
            return None;
        };
        let (n, height, width) = array.dim();
        let count = n.div_ceil(frames);
        if ds.loc_info().ok()?.fileno != file.loc_info().ok()?.fileno
            || !ds.dtype().ok()?.is::<f64>()
            || ds.shape() != array.shape()
            || (rows, cols) != (height, width)
            || ds.space().ok()?.maxdims() != [Some(n), Some(rows), Some(cols)]
            || !ds.dcpl().ok()?.chunk_opts()?.is_empty()
            || !((level == 3 && frames == batch_size(array))
                || (level == 4 && frames == n.min(256)))
            || frames.checked_mul(rows)?.checked_mul(cols)? > (128 << 20) / size_of::<f64>()
            || count > 4096
            || ds.num_chunks()? != count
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
        let frame_bytes = rows * cols * size_of::<f64>();
        let start_bytes = self.done;
        let create = |frames, level| {
            group
                .new_dataset::<f64>()
                .shape(array.dim())
                .chunk((frames, rows, cols))
                .deflate(level)
                .create(name)
                .map_err(|e| hdf5_err(&path, e))
        };
        if let Some((source, frames, level)) = self.reusable(&path, name, array) {
            let ds = create(frames, level)?;
            let mut bytes = Vec::new();
            let mut copied = true;
            for i in 0..n.div_ceil(frames) {
                let offset = [(i * frames) as u64, 0, 0];
                if read_chunk(&source, i, offset, &mut bytes).is_none() {
                    copied = false;
                    break;
                }
                write_chunk(&ds, offset, &bytes)?;
                self.report(start_bytes + ((i + 1) * frames).min(n) * frame_bytes)?;
            }
            if copied && self.source.is_some_and(SavedCubes::unchanged) {
                return Ok(());
            }
            drop(ds);
            group.unlink(name).map_err(|e| hdf5_err(&path, e))?;
        }
        let frames = batch_size(array);
        let level = 3;
        let ds = create(frames, level)?;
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
                    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(level.into()));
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
                write_chunk(&ds, [first as u64, 0, 0], bytes)?;
                self.report(start_bytes + (first + frames).min(n) * frame_bytes)?;
            }
        }
        Ok(())
    }
}

fn batch_size(array: &Array3<f64>) -> usize {
    let (n, rows, cols) = array.dim();
    ((2 << 20) / (rows * cols * size_of::<f64>())).clamp(1, n.min(256))
}

fn read_chunk(
    source: &hdf5::Dataset,
    i: usize,
    offset: [u64; 3],
    bytes: &mut Vec<u8>,
) -> Option<()> {
    let info = source.chunk_info(i)?;
    if info.offset != offset || info.filter_mask != 0 || info.size == 0 || info.size > 256 << 20 {
        return None;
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
    (status >= 0 && mask == 0 && size == bytes.len()).then_some(())
}

fn write_chunk(ds: &hdf5::Dataset, offset: [u64; 3], data: &[u8]) -> Result<(), IoError> {
    // SAFETY: the dataset has rank three and the compressed slice is live for the entire call.
    hdf5::sync::sync(|| unsafe {
        hdf5::h5check(H5Dwrite_chunk(
            ds.id(),
            0,
            0,
            offset.as_ptr(),
            data.len(),
            data.as_ptr().cast(),
        ))
    })
    .map_err(|e| IoError::WriteError(format!("{}: {e}", ds.name())))?;
    Ok(())
}

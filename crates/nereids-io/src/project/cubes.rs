use super::*;
use flate2::{Compression, Decompress, FlushDecompress, Status, write::ZlibEncoder};
use hdf5::filters::Filter;
use hdf5_metno_sys::h5d::{H5Dread_chunk2, H5Dwrite_chunk};
use rayon::prelude::*;
use std::io::{Read, Write};

const BLOCK: usize = 2 << 20;

pub(super) struct CubeWriter<'a> {
    progress: Option<&'a dyn SaveProgress>,
    total: usize,
    done: usize,
    source: Option<&'a Path>,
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

        let mut writer = Self {
            // Compare paths before touching a possibly disconnected source volume.
            source: snap.project_path.as_deref().filter(|source| {
                source.parent() == target.parent()
                    && source.symlink_metadata().is_ok_and(|m| m.is_file())
            }),
            total,
            done: 0,
            progress: snap.save_progress.as_deref(),
        };
        writer.report(0)?;
        Ok(writer)
    }

    fn report(&mut self, bytes: usize) -> Result<(), IoError> {
        self.done += bytes;
        if self
            .progress
            .is_some_and(|p| p.update(self.done, self.total))
        {
            return Err(IoError::WriteError("Cancelled".into()));
        }
        Ok(())
    }

    fn reusable(&self, path: &str, array: &Array3<f64>) -> Option<(hdf5::Dataset, usize)> {
        let file = hdf5::File::open(self.source?).ok()?;
        let ds = file.dataset(path).ok()?;
        if !ds.dtype().ok()?.is::<f64>() || ds.shape() != array.shape() {
            return None;
        }
        let [Filter::Deflate(level)] = ds.filters()[..] else {
            return None;
        };
        let [frames, rows, cols] = ds.chunk()?[..] else {
            return None;
        };
        let (n, height, width) = array.dim();
        if (rows, cols) != (height, width)
            || ds.space().ok()?.maxdims() != [Some(n), Some(rows), Some(cols)]
            || !ds.dcpl().ok()?.chunk_opts()?.is_empty()
            || !((level == 3 && frames == batch_size(array))
                || (matches!(level, 3 | 4) && frames == n.min(256)))
            || frames.checked_mul(rows)?.checked_mul(cols)? > (128 << 20) / size_of::<f64>()
        {
            return None;
        }
        Some((ds, frames))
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
        let source = self.reusable(&path, array);
        let frames = source
            .as_ref()
            .map_or_else(|| batch_size(array), |(_, frames)| *frames);
        let ds = group
            .new_dataset::<f64>()
            .shape(array.dim())
            .chunk((frames, rows, cols))
            .deflate(3)
            .create(name)
            .map_err(|e| hdf5_err(&path, e))?;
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
                    let raw = bytemuck::cast_slice(data.as_slice().unwrap());
                    let size = frames * frame_bytes;
                    if let Some((source, _)) = &source
                        && let Some(bytes) = read_chunk(source, [first as u64, 0, 0], size)
                        && matches_chunk(&bytes, raw, size)
                    {
                        return Ok(bytes);
                    }
                    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
                    for block in raw.chunks(BLOCK) {
                        if self.progress.is_some_and(SaveProgress::cancelled) {
                            return Err(std::io::Error::other("Cancelled"));
                        }
                        encoder.write_all(block)?;
                    }
                    if raw.len() < size {
                        std::io::copy(
                            &mut std::io::repeat(0).take((size - raw.len()) as u64),
                            &mut encoder,
                        )?;
                    }
                    encoder.finish()
                })
                .collect::<std::io::Result<Vec<_>>>()
                .map_err(|e| IoError::WriteError(format!("{path}: {e}")))?;
            for (i, bytes) in chunks.iter().enumerate() {
                let first = (start + i) * frames;
                write_chunk(&ds, [first as u64, 0, 0], bytes)?;
                self.report(frames.min(n - first) * frame_bytes)?;
            }
        }
        Ok(())
    }
}

fn batch_size(array: &Array3<f64>) -> usize {
    let (n, rows, cols) = array.dim();
    (BLOCK / (rows * cols * size_of::<f64>())).clamp(1, n.min(256))
}

fn read_chunk(source: &hdf5::Dataset, offset: [u64; 3], expected: usize) -> Option<Vec<u8>> {
    let read = |buf: &mut [u8]| {
        let mut mask = 0;
        let mut size = buf.len();
        // SAFETY: rank three, with a zero-length size query or a bounded output slice.
        let status = hdf5::sync::sync(|| unsafe {
            H5Dread_chunk2(
                source.id(),
                0,
                offset.as_ptr(),
                &mut mask,
                buf.as_mut_ptr().cast(),
                &mut size,
            )
        });
        (status >= 0 && mask == 0).then_some(size)
    };
    let size = read(&mut [])?;
    if size == 0 || size > expected + expected / 32 + 64 {
        return None;
    }
    let mut bytes = vec![0; size];
    (read(&mut bytes)? == size).then_some(bytes)
}

fn matches_chunk(bytes: &[u8], mut raw: &[u8], size: usize) -> bool {
    let mut scratch = vec![0; size.min(BLOCK)];
    let mut z = Decompress::new(true);
    for start in (0..size).step_by(BLOCK) {
        let end = (start + BLOCK).min(size);
        let decoded = &mut scratch[..end - start];
        let input = &bytes[z.total_in() as usize..];
        let (flush, expected) = if end == size {
            (FlushDecompress::Finish, Status::StreamEnd)
        } else {
            (FlushDecompress::None, Status::Ok)
        };
        let count = raw.len().min(decoded.len());
        if z.decompress(input, decoded, flush).ok() != Some(expected)
            || z.total_out() != end as u64
            || decoded[..count] != raw[..count]
            || decoded[count..].iter().any(|&b| b != 0)
        {
            return false;
        }
        raw = &raw[count..];
    }
    raw.is_empty() && z.total_in() == bytes.len() as u64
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

use crate::error::IoError;
use ndarray::{Array2, Array3, ArrayView3, Zip};
use nereids_core::records::Axis;

pub use nereids_core::records::Exposure;

pub fn resolve_exposure(
    charges: Option<(f64, f64)>,
    override_ratio: Option<f64>,
) -> Result<Exposure, IoError> {
    let positive = |name, value: f64| {
        if value.is_finite() && value > 0. {
            Ok(())
        } else {
            Err(IoError::InvalidParameter(format!(
                "Supply a positive finite {name}, got {value}."
            )))
        }
    };
    if let Some(ratio) = override_ratio {
        positive("exposure ratio", ratio)?;
        return Ok(Exposure::Override(ratio));
    }
    if let Some((sample, open)) = charges {
        positive("sample proton charge", sample)?;
        positive("open-beam proton charge", open)?;
        positive("proton charge ratio", sample / open)?;
        return Ok(Exposure::ProtonCharges { sample, open });
    }
    Err(IoError::InvalidParameter(
        "Supply both sample and open-beam proton charges or a sample-to-open-beam exposure ratio."
            .into(),
    ))
}

pub fn combine_masks(
    declared: Option<&Array2<bool>>,
    detected: Option<&Array2<bool>>,
) -> Result<Option<Array2<bool>>, IoError> {
    match (declared, detected) {
        (Some(a), Some(b)) if a.dim() == b.dim() => {
            Ok(Some(Zip::from(a).and(b).map_collect(|a, b| *a || *b)))
        }
        (Some(_), Some(_)) => Err(IoError::ShapeMismatch(
            "Check the declared and detected pixel mask dimensions".into(),
        )),
        (a, b) => Ok(a.or(b).cloned()),
    }
}

fn is_count(v: f64) -> bool {
    v as u32 as f64 == v || (v > u32::MAX as f64 && v < u64::MAX as f64 && v == v.trunc())
}

/// Classify both stacks before selecting pixels or excluding time bins.
pub fn counts_pair(axis: &Axis, sample: &Array3<f64>, beam: &Array3<f64>) -> bool {
    axis.increasing_time_edges() && whole_counts(sample) && whole_counts(beam)
}

fn whole_counts(cube: &Array3<f64>) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::thread;
    let Some(data) = cube.as_slice_memory_order().filter(|d| d.len() >= 1 << 20) else {
        return cube.iter().copied().all(is_count);
    };
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    let whole = AtomicBool::new(true);
    thread::scope(|scope| {
        for part in data.chunks(data.len().div_ceil(workers)) {
            scope.spawn(|| {
                for chunk in part.chunks(16384) {
                    if !whole.load(Relaxed) || !chunk.iter().copied().all(is_count) {
                        whole.store(false, Relaxed);
                        return;
                    }
                }
            });
        }
    });
    whole.into_inner()
}

pub fn pool_counts_masked(
    cube: ArrayView3<'_, f64>,
    pixels: &[(usize, usize)],
    excluded: &[bool],
) -> Result<Vec<u64>, IoError> {
    let (bins, h, w) = cube.dim();
    if pixels.is_empty() || pixels.iter().any(|&(y, x)| y >= h || x >= w) {
        return Err(IoError::InvalidParameter(
            "Select a usable detector region".into(),
        ));
    }
    (0..bins)
        .map(|k| {
            if excluded.get(k) == Some(&true) {
                return Ok(0);
            }
            pixels.iter().try_fold(0u64, |sum, &(y, x)| {
                let v = cube[[k, y, x]];
                if !is_count(v) {
                    return Err(IoError::InvalidParameter(
                        "Supply nonnegative integer counts within the uint64 range".into(),
                    ));
                }
                sum.checked_add(v as u64).ok_or_else(|| {
                    IoError::InvalidParameter(
                        "Reduce the region size to avoid count overflow".into(),
                    )
                })
            })
        })
        .collect()
}

pub fn check_signal(value: f64) -> Result<(), IoError> {
    if value >= 0. && value.is_finite() {
        Ok(())
    } else {
        Err(IoError::InvalidParameter(
            "Supply finite nonnegative sample and open-beam intensities".into(),
        ))
    }
}

pub fn pool_signal_masked(
    cube: ArrayView3<'_, f64>,
    pixels: &[(usize, usize)],
    excluded: &[bool],
) -> Result<Vec<f64>, IoError> {
    let (bins, rows, columns) = cube.dim();
    if pixels.is_empty() || pixels.iter().any(|&(y, x)| y >= rows || x >= columns) {
        return Err(IoError::InvalidParameter(
            "Select a usable detector region".into(),
        ));
    }
    (0..bins)
        .map(|k| {
            if excluded.get(k) == Some(&true) {
                return Ok(0.);
            }
            pixels.iter().try_fold(0., |sum, &(y, x)| {
                let value = cube[[k, y, x]];
                check_signal(value)?;
                check_signal(sum + value)?;
                Ok(sum + value)
            })
        })
        .collect()
}

type PooledTransmission = (Vec<f64>, Vec<f64>, Vec<bool>);

pub fn normalize_pooled(
    arms: &[Vec<f64>; 2],
    exposure_ratio: f64,
) -> Result<PooledTransmission, IoError> {
    let cube = |v: &Vec<f64>| ndarray::Array3::from_shape_fn((v.len(), 1, 1), |(i, _, _)| v[i]);
    let result = super::normalize(
        &cube(&arms[0]),
        &cube(&arms[1]),
        &super::NormalizationParams {
            proton_charge_sample: exposure_ratio,
            proton_charge_ob: 1.,
        },
        None,
    )?;
    let errors: Vec<_> = result.uncertainty.into_iter().collect();
    let missing = errors.iter().map(|v| *v == f64::INFINITY).collect();
    Ok((result.transmission.into_iter().collect(), errors, missing))
}

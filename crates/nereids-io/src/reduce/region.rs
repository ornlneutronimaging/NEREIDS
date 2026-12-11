use crate::error::IoError;
use ndarray::{Array2, ArrayView3, Zip};

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Exposure {
    Override(f64),
    ProtonCharges { sample: f64, open: f64 },
    Equal,
}

impl Exposure {
    pub fn resolve(charges: Option<(f64, f64)>, override_ratio: Option<f64>) -> Self {
        if let Some(ratio) = override_ratio {
            return Self::Override(ratio);
        }
        if let Some((sample, open)) = charges {
            let ratio = sample / open;
            if sample > 0. && open > 0. && ratio.is_finite() && ratio > 0. {
                return Self::ProtonCharges { sample, open };
            }
        }
        Self::Equal
    }

    pub fn ratio(self) -> f64 {
        match self {
            Self::Override(ratio) => ratio,
            Self::ProtonCharges { sample, open } => sample / open,
            Self::Equal => 1.,
        }
    }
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

pub fn pool_counts(
    cube: ArrayView3<'_, f64>,
    pixels: &[(usize, usize)],
) -> Result<Vec<u64>, IoError> {
    let (bins, h, w) = cube.dim();
    if pixels.is_empty() || pixels.iter().any(|&(y, x)| y >= h || x >= w) {
        return Err(IoError::InvalidParameter(
            "Select a usable detector region".into(),
        ));
    }
    (0..bins)
        .map(|k| {
            pixels.iter().try_fold(0u64, |sum, &(y, x)| {
                let v = cube[[k, y, x]];
                if !v.is_finite() || v < 0. || v.fract() != 0. || v >= u64::MAX as f64 {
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

pub fn pool_signal(
    cube: ArrayView3<'_, f64>,
    pixels: &[(usize, usize)],
) -> Result<Vec<f64>, IoError> {
    let (bins, rows, columns) = cube.dim();
    if pixels.is_empty() || pixels.iter().any(|&(y, x)| y >= rows || x >= columns) {
        return Err(IoError::InvalidParameter(
            "Select a usable detector region".into(),
        ));
    }
    (0..bins)
        .map(|k| {
            pixels.iter().try_fold(0., |sum, &(y, x)| {
                let value = cube[[k, y, x]];
                if value >= 0. && (sum + value).is_finite() {
                    Ok(sum + value)
                } else {
                    Err(IoError::InvalidParameter(
                        "Supply finite nonnegative sample and open-beam intensities".into(),
                    ))
                }
            })
        })
        .collect()
}

pub fn normalize_pooled(
    arms: &[Vec<f64>; 2],
    exposure_ratio: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<bool>), IoError> {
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

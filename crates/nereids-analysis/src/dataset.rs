use crate::{AnalysisError, Axis, Geometry};
use ndarray::{Array2, Array3};
use nereids_io::reduce;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Uncertainty {
    Supplied(Arc<Array3<f64>>),
    Unweighted,
}

impl Uncertainty {
    pub fn from_input(
        supplied: Option<Arc<Array3<f64>>>,
        unweighted: bool,
    ) -> Result<Self, AnalysisError> {
        match supplied {
            Some(cube) => Ok(Self::Supplied(cube)),
            None if unweighted => Ok(Self::Unweighted),
            None => Err(AnalysisError::Input(
                "Supply transmission uncertainties or choose an unweighted fit.".into(),
            )),
        }
    }
    pub fn prepare(&self, values: &Array3<f64>) -> Result<reduce::NormalizedData, AnalysisError> {
        let uncertainty = match self {
            Self::Supplied(cube) if cube.dim() == values.dim() => cube.as_ref().clone(),
            Self::Supplied(_) => {
                return Err(AnalysisError::Input(
                    "Supply one uncertainty for each transmission observation.".into(),
                ));
            }
            Self::Unweighted => Array3::ones(values.raw_dim()),
        };
        Ok(reduce::NormalizedData {
            transmission: values.clone(),
            uncertainty,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Measurement {
    Counts {
        sample: Arc<Array3<f64>>,
        open_beam: Arc<Array3<f64>>,
        exposure_ratio: f64,
        backgrounds: [Option<Vec<f64>>; 2],
    },
    Transmission {
        values: Arc<Array3<f64>>,
        uncertainty: Uncertainty,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dataset {
    pub axis: Axis,
    pub geometry: Geometry,
    pub measurement: Measurement,
    pub pixel_mask: Option<Array2<bool>>,
    pub proton_charges: Option<(f64, f64)>,
}

pub use nereids_io::records::{Rect, Selection};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectrumData {
    pub selection: Selection,
    pub axis: Axis,
    pub values: Vec<f64>,
    pub uncertainty: Vec<f64>,
    pub missing: Vec<bool>,
    pub counts: Option<[Vec<u64>; 2]>,
    pub pixels: usize,
}

impl Dataset {
    pub fn shape(&self) -> (usize, usize, usize) {
        match &self.measurement {
            Measurement::Transmission { values, .. } => values.dim(),
            Measurement::Counts { sample, .. } => sample.dim(),
        }
    }

    pub(crate) fn selected(
        &self,
        selection: &Selection,
    ) -> Result<Vec<(usize, usize)>, AnalysisError> {
        selected(
            &self.axis,
            self.shape(),
            self.pixel_mask.as_ref(),
            selection,
        )
    }
}

fn selected(
    axis: &Axis,
    (bins, h, w): (usize, usize, usize),
    mask: Option<&Array2<bool>>,
    selection: &Selection,
) -> Result<Vec<(usize, usize)>, AnalysisError> {
    if axis.values.len()
        != bins + usize::from(axis.kind == nereids_io::spectrum::SpectrumValueKind::BinEdges)
    {
        return Err(AnalysisError::Input(
            "Supply an axis matching the number of measured bins.".into(),
        ));
    }
    if mask.is_some_and(|mask| mask.dim() != (h, w))
        || matches!(selection, Selection::Map(mask) if mask.dim() != (h,w))
    {
        return Err(AnalysisError::Input(
            "Check the detector mask dimensions.".into(),
        ));
    }
    let usable = |p| mask.is_none_or(|m| !m[p]);
    if let Selection::Pixel(y, x) = *selection {
        return if y < h && x < w && usable((y, x)) {
            Ok(vec![(y, x)])
        } else {
            Err(AnalysisError::Input(
                "Select a usable detector pixel.".into(),
            ))
        };
    }
    if matches!(selection,Selection::Region(rects) if rects.is_empty()) {
        return Err(AnalysisError::Input("Select a detector region.".into()));
    }
    let pixels = region_mask((h, w), selection, mask)?
        .indexed_iter()
        .filter_map(|(p, &m)| (!m).then_some(p))
        .collect::<Vec<_>>();
    if pixels.is_empty() && !matches!(selection, Selection::Map(_)) {
        return Err(AnalysisError::Input(
            "Select a region containing usable detector pixels.".into(),
        ));
    }
    Ok(pixels)
}

pub fn spectrum(dataset: &Dataset, selection: &Selection) -> Result<SpectrumData, AnalysisError> {
    match &dataset.measurement {
        Measurement::Transmission {
            values,
            uncertainty,
        } => {
            let supplied = match uncertainty {
                Uncertainty::Supplied(c) => Some(c.as_ref()),
                Uncertainty::Unweighted => None,
            };
            transmission_spectrum(
                &dataset.axis,
                dataset.pixel_mask.as_ref(),
                selection,
                values,
                supplied,
            )
        }
        Measurement::Counts {
            sample,
            open_beam,
            exposure_ratio,
            ..
        } => {
            let pixels = dataset.selected(selection)?;
            if sample.dim() != open_beam.dim() {
                return Err(AnalysisError::Input(
                    "Supply paired sample and open-beam cubes with the same dimensions.".into(),
                ));
            }
            let arms = [
                reduce::pool_counts(sample.view(), &pixels)?,
                reduce::pool_counts(open_beam.view(), &pixels)?,
            ];
            let (values, uncertainty, missing) = reduce::normalize_pooled(&arms, *exposure_ratio)?;
            Ok(SpectrumData {
                selection: selection.clone(),
                axis: dataset.axis.clone(),
                values,
                uncertainty,
                missing,
                counts: Some(arms),
                pixels: pixels.len(),
            })
        }
    }
}

pub fn normalized_spectrum(
    axis: &Axis,
    mask: Option<&Array2<bool>>,
    selection: &Selection,
    normalized: &reduce::NormalizedData,
    unweighted: bool,
) -> Result<SpectrumData, AnalysisError> {
    transmission_spectrum(
        axis,
        mask,
        selection,
        &normalized.transmission,
        (!unweighted).then_some(&normalized.uncertainty),
    )
}

fn transmission_spectrum(
    axis: &Axis,
    mask: Option<&Array2<bool>>,
    selection: &Selection,
    values: &Array3<f64>,
    supplied: Option<&Array3<f64>>,
) -> Result<SpectrumData, AnalysisError> {
    let pixels = selected(axis, values.dim(), mask, selection)?;
    let unit = ndarray::arr0(1.);
    let weights = match supplied {
        Some(cube) if cube.dim() == values.dim() => cube.view(),
        None => unit.broadcast(values.raw_dim()).unwrap(),
        Some(_) => {
            return Err(AnalysisError::Input(
                "Supply one uncertainty for each transmission observation.".into(),
            ));
        }
    };
    let (mut means, mut errors, missing) = if let Selection::Pixel(y, x) = *selection {
        let v = values.slice(ndarray::s![.., y, x]).to_vec();
        let sigma = weights.slice(ndarray::s![.., y, x]).to_vec();
        let missing = sigma.iter().map(|v| *v == f64::INFINITY).collect();
        (v, sigma, missing)
    } else {
        reduce::region_spectrum(values.view(), weights, pixels.iter().copied())?
    };
    for ((v, e), &absent) in means.iter_mut().zip(&mut errors).zip(&missing) {
        if absent {
            *v = 0.;
            *e = f64::INFINITY;
        } else if supplied.is_none() {
            *e = 1.;
        }
    }
    Ok(SpectrumData {
        selection: selection.clone(),
        axis: axis.clone(),
        values: means,
        uncertainty: errors,
        missing,
        counts: None,
        pixels: pixels.len(),
    })
}

pub fn region_mask(
    shape: (usize, usize),
    selection: &Selection,
    dead: Option<&Array2<bool>>,
) -> Result<Array2<bool>, AnalysisError> {
    if dead.is_some_and(|m| m.dim() != shape)
        || matches!(selection,Selection::Map(m) if m.dim()!=shape)
    {
        return Err(AnalysisError::Input(
            "Check the detector mask dimensions.".into(),
        ));
    }
    Ok(Array2::from_shape_fn(shape, |(y, x)| {
        dead.is_some_and(|m| m[[y, x]])
            || match selection {
                Selection::Pixel(r, c) => (*r, *c) != (y, x),
                Selection::Map(m) => m[[y, x]],
                Selection::Region(rects) => {
                    !rects.is_empty()
                        && !rects.iter().any(|r| {
                            (r.y_start..r.y_end).contains(&y) && (r.x_start..r.x_end).contains(&x)
                        })
                }
            }
    }))
}

impl SpectrumData {
    pub fn plot_values(&self) -> Vec<f64> {
        self.values
            .iter()
            .zip(&self.missing)
            .map(|(&v, &missing)| if missing { f64::NAN } else { v })
            .collect()
    }
}
pub fn scaled_open(open: &[u64], exposure: f64) -> Vec<f64> {
    open.iter().map(|&v| exposure * v as f64).collect()
}

pub fn member_density(group_density: f64, fraction: f64) -> f64 {
    group_density * fraction
}

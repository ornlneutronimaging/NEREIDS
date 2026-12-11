use super::ResolutionError;
use nereids_core::units::EnergyScale;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct TabulatedResolution {
    ref_energies: Arc<[f64]>,
    kernels: Arc<[(Vec<f64>, Vec<f64>)]>,
    integrals: Arc<[Integral]>,
    pub(super) flight_path_m: f64,
}

#[derive(Clone, Debug)]
struct Integral {
    area: Vec<f64>,
    centroid: f64,
    sigma: f64,
    last_rise_us: f64,
}

impl Integral {
    fn new(x: &[f64], y: &[f64]) -> Result<Self, ResolutionError> {
        let mut area = vec![0.0];
        let mut moments = [0.0; 3];
        for (t, w) in x.windows(2).zip(y.windows(2)) {
            let h = t[1] - t[0];
            let m0 = h * (w[0] + w[1]) / 2.0;
            let m1 = h * h * (w[0] + 2.0 * w[1]) / 6.0;
            let m2 = h.powi(3) * (w[0] + 3.0 * w[1]) / 12.0;
            let a = t[0] - x[0];
            moments[0] += m0;
            moments[1] += a * m0 + m1;
            moments[2] += a * a * m0 + 2.0 * a * m1 + m2;
            area.push(moments[0]);
        }
        if x.len() == 1 && y[0] > 0.0 {
            return Ok(Self {
                area,
                centroid: x[0],
                sigma: 0.0,
                last_rise_us: x[0],
            });
        }
        if !moments.iter().all(|x| x.is_finite()) || moments[0] <= 0.0 {
            return Err(ResolutionError::InvalidFormat(
                "kernel must have finite positive area".into(),
            ));
        }
        let mean = moments[1] / moments[0];
        Ok(Self {
            area,
            centroid: x[0] + mean,
            last_rise_us: y
                .windows(2)
                .rposition(|w| w[1] > w[0])
                .map_or(x[0], |j| x[j + 1]),
            sigma: (moments[2] / moments[0] - mean * mean).max(0.0).sqrt(),
        })
    }
}

pub(super) struct TableKernel<'a> {
    table: &'a TabulatedResolution,
    components: [(usize, f64, f64); 2],
    shifts: [f64; 2],
}

impl TableKernel<'_> {
    pub(super) fn set_moments(&mut self, mean: f64, sigma: f64) {
        for ((i, _, scale), shift) in self.components.iter_mut().zip(self.shifts.iter_mut()) {
            let moments = &self.table.integrals[*i];
            *scale = sigma / moments.sigma;
            *shift = mean - *scale * moments.centroid;
        }
    }

    pub(super) fn support(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for ((i, weight, scale), shift) in self.components.into_iter().zip(self.shifts) {
            if weight > 0.0 {
                let x = &self.table.kernels[i].0;
                lo = lo.min(shift + scale * x[0]);
                hi = hi.max(shift + scale * x[x.len() - 1]);
            }
        }
        (lo, hi)
    }

    pub(super) fn cdf(&self, t: f64) -> f64 {
        self.components
            .iter()
            .zip(self.shifts)
            .filter(|((_, w, _), _)| *w > 0.0)
            .map(|(&(i, w, s), shift)| w * self.table.cdf(i, (t - shift) / s))
            .sum()
    }
}

impl TabulatedResolution {
    pub fn ref_energies(&self) -> &[f64] {
        &self.ref_energies
    }
    pub fn kernels(&self) -> &[(Vec<f64>, Vec<f64>)] {
        &self.kernels
    }
    pub fn flight_path_m(&self) -> f64 {
        self.flight_path_m
    }

    /// Read blank-line-separated energy blocks with emission delays in microseconds and nonnegative weights.
    pub fn from_text(text: &str, flight_path_m: f64) -> Result<Self, ResolutionError> {
        let mut lines = text.lines();

        let _header = lines
            .next()
            .ok_or(ResolutionError::InvalidFormat("Empty file".into()))?;
        let _sep = lines
            .next()
            .ok_or(ResolutionError::InvalidFormat("Missing separator".into()))?;

        let mut ref_energies = Vec::new();
        let mut kernels = Vec::new();
        let mut current_energy: Option<f64> = None;
        let mut current_offsets: Vec<f64> = Vec::new();
        let mut current_weights: Vec<f64> = Vec::new();

        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if let Some(e) = current_energy.take() {
                    ref_energies.push(e);
                    kernels.push((
                        std::mem::take(&mut current_offsets),
                        std::mem::take(&mut current_weights),
                    ));
                }
                continue;
            }

            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() != 2 {
                if current_energy.is_some() {
                    return Err(ResolutionError::InvalidFormat(format!(
                        "Expected 2 columns inside energy block, got {}: '{}'",
                        parts.len(),
                        trimmed
                    )));
                }
                continue;
            }

            let x: f64 = parts[0].parse().map_err(|_| {
                ResolutionError::InvalidFormat(format!("Cannot parse float: '{}'", parts[0]))
            })?;
            let y: f64 = parts[1].parse().map_err(|_| {
                ResolutionError::InvalidFormat(format!("Cannot parse float: '{}'", parts[1]))
            })?;

            if current_energy.is_none() {
                current_energy = Some(x);
            } else {
                current_offsets.push(x);
                current_weights.push(y);
            }
        }

        if let Some(e) = current_energy.take() {
            ref_energies.push(e);
            kernels.push((current_offsets, current_weights));
        }

        Self::from_kernels(ref_energies, kernels, flight_path_m)
    }

    pub fn from_kernels(
        ref_energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
        flight_path_m: f64,
    ) -> Result<Self, ResolutionError> {
        if !flight_path_m.is_finite() || flight_path_m <= 0.0 {
            return Err(ResolutionError::InvalidFlightPath);
        }
        if ref_energies.is_empty()
            || ref_energies.len() != kernels.len()
            || ref_energies.iter().any(|e| !e.is_finite() || *e <= 0.0)
            || ref_energies.windows(2).any(|e| e[0] >= e[1])
        {
            return Err(ResolutionError::InvalidFormat(
                "expected a kernel for each strictly ascending positive reference energy".into(),
            ));
        }
        let integrals: Vec<_> = kernels
            .iter()
            .map(|(x, y)| {
                if x.is_empty()
                    || x.len() != y.len()
                    || x.iter().any(|v| !v.is_finite())
                    || x.windows(2).any(|t| t[1] <= t[0])
                    || y.iter().any(|v| !v.is_finite() || *v < 0.0)
                {
                    return Err(ResolutionError::InvalidFormat(
                        "invalid tabulated offsets or weights".into(),
                    ));
                }
                Integral::new(x, y)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            ref_energies: ref_energies.into(),
            kernels: kernels.into(),
            integrals: integrals.into(),
            flight_path_m,
        })
    }

    pub fn width_corrected(&self, s0: f64, p: f64, e_ref: f64) -> Result<Self, ResolutionError> {
        if !s0.is_finite() || s0 <= 0.0 || !e_ref.is_finite() || e_ref <= 0.0 || !p.is_finite() {
            return Err(ResolutionError::InvalidWidth(
                "scale, exponent or reference energy",
            ));
        }
        let kernels = self
            .kernels
            .iter()
            .enumerate()
            .map(|(i, (x, y))| {
                let scale = s0 * (self.ref_energies[i] / e_ref).powf(p);
                let center = self.integrals[i].centroid;
                (
                    x.iter().map(|t| center + scale * (t - center)).collect(),
                    y.clone(),
                )
            })
            .collect();
        Self::from_kernels(self.ref_energies.to_vec(), kernels, self.flight_path_m)
    }

    pub(super) fn kernel(&self, energy: f64) -> TableKernel<'_> {
        let upper = self
            .ref_energies
            .partition_point(|&e| e < energy)
            .min(self.ref_energies.len() - 1);
        if upper == 0 || energy >= self.ref_energies[upper] {
            return TableKernel {
                table: self,
                shifts: [0.0; 2],
                components: [(upper, 1.0, 1.0), (upper, 0.0, 1.0)],
            };
        }
        let lower = upper - 1;
        let fraction = (energy / self.ref_energies[lower]).ln()
            / (self.ref_energies[upper] / self.ref_energies[lower]).ln();
        let a = self.integrals[lower].sigma;
        let b = self.integrals[upper].sigma;
        let (sa, sb) = if a > 0.0 && b > 0.0 {
            let width = a * (b / a).powf(fraction);
            (width / a, width / b)
        } else {
            (1.0, 1.0)
        };
        let ma = self.integrals[lower].centroid;
        let mb = self.integrals[upper].centroid;
        let mean = ma + fraction * (mb - ma);
        TableKernel {
            table: self,
            shifts: [mean - sa * ma, mean - sb * mb],
            components: [(lower, 1.0 - fraction, sa), (upper, fraction, sb)],
        }
    }

    fn cdf(&self, i: usize, t: f64) -> f64 {
        let (x, y) = &self.kernels[i];
        if t <= x[0] {
            return 0.0;
        }
        if t >= x[x.len() - 1] {
            return 1.0;
        }
        let j = x.partition_point(|&v| v < t) - 1;
        let h = t - x[j];
        let weight = y[j] + (y[j + 1] - y[j]) * h / (x[j + 1] - x[j]);
        let area = &self.integrals[i].area;
        (area[j] + h * (y[j] + weight) * 0.5) / area[area.len() - 1]
    }

    pub(super) fn decreasing_after(&self, moment_bounds: Option<(f64, f64)>) -> f64 {
        let (mean, width) = moment_bounds.unwrap_or_else(|| {
            self.integrals
                .iter()
                .fold((f64::NEG_INFINITY, 0_f64), |(m, w), v| {
                    (m.max(v.centroid), w.max(v.sigma))
                })
        });
        self.integrals
            .iter()
            .map(|v| {
                let scale = if v.sigma > 0. {
                    (width / v.sigma).max(1.)
                } else {
                    1.
                };
                mean + scale * (v.last_rise_us - v.centroid).max(0.)
            })
            .fold(mean, f64::max)
    }

    pub(super) fn standardized_support(&self, i: usize) -> (f64, f64) {
        let moments = &self.integrals[i];
        let (x, y) = &self.kernels[i];
        let tolerance = moments.area.last().unwrap() * f64::EPSILON;
        let mut tail = 0.0;
        let mut last = x.len() - 1;
        while last > 0 {
            let next = tail + (x[last] - x[last - 1]) * (y[last] + y[last - 1]) * 0.5;
            if next > tolerance {
                break;
            }
            tail = next;
            last -= 1;
        }
        (
            (x[0] - moments.centroid) / moments.sigma,
            (x[last] - moments.centroid) / moments.sigma,
        )
    }

    pub(super) fn flight_bounds(&self, early: f64, late: f64) -> (f64, f64) {
        let scale = EnergyScale::nominal(self.flight_path_m);
        let mut minimum = early;
        let mut maximum = late;
        for j in 0..=self.kernels.len() {
            let lower = j.saturating_sub(1);
            let upper = j.min(self.kernels.len() - 1);
            let earliest = if j == self.kernels.len() {
                0.0
            } else {
                scale.tof_us(self.ref_energies[upper])
            };
            let latest = if j == 0 {
                f64::INFINITY
            } else {
                scale.tof_us(self.ref_energies[lower])
            };
            let widest = self.integrals[lower].sigma.max(self.integrals[upper].sigma);
            let mut a = 0.0_f64;
            let mut b = 0.0_f64;
            for i in [lower, upper] {
                let stretch =
                    if self.integrals[lower].sigma > 0.0 && self.integrals[upper].sigma > 0.0 {
                        widest / self.integrals[i].sigma
                    } else {
                        1.0
                    };
                let x = &self.kernels[i].0;
                let mean = self.integrals[i].centroid;
                let left = self.integrals[lower].centroid;
                let right = self.integrals[upper].centroid;
                a = a.min(left.min(right) + (x[0] - mean) * stretch);
                b = b.max(left.max(right) + (x[x.len() - 1] - mean) * stretch);
            }
            let lo = (early - b).max(earliest);
            let hi = (late - a).min(latest);
            if hi >= lo {
                minimum = minimum.min(lo);
                maximum = maximum.max(hi);
            }
        }
        (minimum, maximum)
    }
}

use super::{Components, CrossSectionError, Unresolved};
use nereids_endf::resonance::{ResonanceData, ResonanceRange, Tab1, TableRangeError, UrrData};

pub(super) struct Averages {
    channels: Box<[Tab1; 4]>,
}

impl Averages {
    pub(super) fn new(
        urr: &UrrData,
        range: &ResonanceRange,
        data: &ResonanceData,
    ) -> Result<Self, CrossSectionError> {
        let model = Unresolved::new(urr)?;
        let mut groups = urr.l_groups.iter().flat_map(|l| &l.j_groups);
        let constant = urr.lrf == 1 && groups.clone().all(|g| g.gf.len() == 1);
        let (knots, law) = groups.next().map_or((&[][..], 2), |g| {
            (
                g.energies.as_slice(),
                if urr.lrf == 1 { 2 } else { g.int_code },
            )
        });
        if groups.any(|g| g.energies != knots || (urr.lrf == 2 && g.int_code != law)) {
            return Err(CrossSectionError::InvalidData(
                "inconsistent unresolved grids or interpolation laws",
            ));
        }
        let mut energies = grid(range.energy_low, range.energy_high, knots, constant)?;
        let mut jumps = Vec::new();
        if let Some(ap) = &range.ap_table {
            let first = ap.points[0].0;
            let last = ap.points.last().unwrap().0;
            energies.retain(|e| (first..=last).contains(e));
            if (range.energy_low..=range.energy_high).contains(&first) {
                energies.push(first);
            }
            for (i, &(e, radius)) in ap.points.iter().enumerate().skip(1) {
                if e <= first || e <= range.energy_low || e > range.energy_high {
                    continue;
                }
                energies.push(e);
                let region = ap.boundaries.partition_point(|&end| end <= i);
                let (previous, left) = ap.points[i - 1];
                if left != radius && (previous == e || ap.interp_codes.get(region) == Some(&1)) {
                    jumps.push(e);
                }
            }
            energies.sort_unstable_by(f64::total_cmp);
            energies.dedup();
        }
        let context = super::table_error(data, range);
        let sample = |energy| {
            let ((_, el, cap, fis), other) = model.evaluate(energy, range).map_err(&context)?;
            Ok([el, cap, fis, other])
        };
        let mut tables = Self {
            channels: Box::new(std::array::from_fn(|_| Tab1 {
                boundaries: vec![0],
                interp_codes: vec![law],
                points: Vec::with_capacity(energies.len()),
            })),
        };
        for energy in energies {
            // ENDF-102 §0.5. Equal abscissae store the two limits.
            if jumps.binary_search_by(|e| e.total_cmp(&energy)).is_ok() {
                tables.append(energy, sample(energy.next_down())?, &sample, 0)?;
            }
            tables.append(energy, sample(energy)?, &sample, 0)?;
        }
        Ok(tables)
    }

    // ENDF-102 §2.4.2.
    fn append(
        &mut self,
        right: f64,
        values: [f64; 4],
        sample: &impl Fn(f64) -> Result<[f64; 4], CrossSectionError>,
        depth: u32,
    ) -> Result<(), CrossSectionError> {
        let previous = self.channels[0].points.last().copied();
        for (table, value) in self.channels.iter_mut().zip(values) {
            table.points.push((right, value));
            table.boundaries[0] = table.points.len();
        }
        let Some((left, _)) = previous else {
            return Ok(());
        };
        let mid = left.midpoint(right);
        if mid == left || mid == right {
            return Ok(());
        }
        let exact = sample(mid)?;
        let estimate = self.partials(mid).map_err(|_| {
            CrossSectionError::InvalidData("unresolved midpoint outside its interval")
        })?;
        let close = |a: f64, b: f64| (a - b).abs() <= 0.0025 * a.abs() + 1e-12;
        if close(exact.iter().sum(), estimate.iter().sum())
            && exact.into_iter().zip(estimate).all(|(a, b)| close(a, b))
        {
            return Ok(());
        }
        if depth == 48 {
            return Err(CrossSectionError::InvalidData(
                "unresolved cross-section interpolation did not converge",
            ));
        }
        for table in self.channels.iter_mut() {
            table.points.pop();
        }
        self.append(mid, exact, sample, depth + 1)?;
        self.append(right, values, sample, depth + 1)
    }

    pub(super) fn energies(&self) -> impl Iterator<Item = f64> + '_ {
        self.channels[0].points.iter().map(|p| p.0)
    }

    fn partials(&self, energy: f64) -> Result<[f64; 4], TableRangeError> {
        let [el, cap, fis, other] = self
            .channels
            .each_ref()
            .map(|t| t.evaluate_named(energy, "unresolved cross sections"));
        Ok([el?, cap?, fis?, other?])
    }

    pub(super) fn evaluate(&self, energy: f64) -> Result<(Components, f64), TableRangeError> {
        let [el, cap, fis, other] = self.partials(energy)?;
        Ok(((el + cap + fis + other, el, cap, fis), other))
    }
}

fn grid(low: f64, high: f64, knots: &[f64], constant: bool) -> Result<Vec<f64>, CrossSectionError> {
    if low <= 0.0 || high <= low {
        return Err(CrossSectionError::InvalidData(
            "invalid unresolved energy bounds",
        ));
    }
    let mut energies = vec![low];
    let mut left = low;
    for right in knots
        .iter()
        .copied()
        .filter(|&e| e > low && e < high)
        .chain([high])
    {
        if constant || right > 3.0 * left {
            let decades = right.log10() - left.log10();
            let n = (10.0 * decades).ceil() as usize;
            for i in 1..n {
                energies.push(10.0_f64.powf(left.log10() + decades * i as f64 / n as f64));
            }
        }
        energies.push(right);
        left = right;
    }
    Ok(energies)
}

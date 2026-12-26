use super::{
    EnergyScale, FlightTimeGrid, IkedaCarpenter, ResolutionError,
    detector::MAX_RESPONSE_BYTES,
    ikeda_carpenter::{EnergyLaw, ic_pulse},
};
use std::{collections::HashMap, f64::consts::PI};

const ORDER: usize = 8;

// Storage populated over dt from one, two or three remaining prompt phases.
fn transfer(a: f64, b: f64, dt: f64) -> [f64; 3] {
    let x = a * dt;
    let u = (a - b) * dt;
    if u.abs() > 1. {
        let k = a / (a - b);
        let e = (-x).exp();
        let one = k * ((-b * dt).exp() - e);
        let xe = if x > 745. { 0. } else { x * e };
        let two = k * (one - xe);
        return [
            one,
            two,
            k * (two - if x > 745. { 0. } else { 0.5 * x * xe }),
        ];
    }
    if x > 745. {
        return [0.; 3];
    }
    // Integrate exp(-u s) times each phase polynomial on [0, 1].
    let factor = x * (-b * dt).exp();
    let mut sums = [1., 0.5, 1. / 3.];
    let mut term = 1.;
    for n in 1..=18 {
        term *= -u / f64::from(n);
        for (j, value) in sums.iter_mut().enumerate() {
            *value += term / (f64::from(n) + j as f64 + 1.);
        }
        if term.abs() < f64::EPSILON {
            break;
        }
    }
    [
        factor * sums[0],
        factor * x * sums[1],
        0.5 * factor * x * x * sums[2],
    ]
}

struct Storage {
    fraction: f64,
    transfer: HashMap<u64, Vec<[f64; 3]>>,
}

struct Event {
    group: usize,
    weight: f64,
    prompt: [[f64; 3]; ORDER],
    storage: f64,
}

pub(super) struct PulseResponse {
    rates: Vec<f64>,
    attenuation: HashMap<u64, Vec<f64>>,
    coupled: Option<Storage>,
    beta: f64,
    events: Vec<Event>,
    onset: Vec<f64>,
    onset_rows: Vec<(usize, usize)>,
    first_bins: Vec<Option<usize>>,
    ends: Vec<usize>,
    edges: Vec<f64>,
}

impl PulseResponse {
    pub(super) fn new(
        pulse: &IkedaCarpenter,
        edges: &[f64],
        grid: &FlightTimeGrid,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Self>, ResolutionError> {
        let scale = EnergyScale::nominal(pulse.flight_path_m());
        let params = pulse.params();
        let energies: Vec<_> = grid
            .nodes()
            .iter()
            .map(|&t| pulse.energy(scale.energy_ev(t)))
            .collect();
        let rates: Vec<_> = energies.iter().map(|&e| params.alpha.eval(e)).collect();
        let low = rates.iter().copied().fold(f64::INFINITY, f64::min);
        let high = rates.iter().copied().fold(0., f64::max);
        let groups = ((high / low).ln() / 1.0625_f64.ln()).ceil().max(1.) as usize;
        if groups > 128 {
            return Ok(None);
        }
        let step = ((high / low).ln() / groups as f64).max(f64::EPSILON);
        let storage = energies.iter().any(|&e| params.r.eval(e) > 0.);
        let beta = params.beta;
        // The separated exponential coefficients are singular when a prompt rate meets beta.
        let mut coupled = if storage && beta >= 0.75 * low && beta <= 1.25 * high {
            match params.r {
                EnergyLaw::Const(fraction) if pulse.analytic() => Some(Storage {
                    fraction,
                    transfer: HashMap::new(),
                }),
                _ => return Ok(None),
            }
        } else {
            None
        };
        let sigma = params.burst_sigma_us.unwrap_or(0.);
        let channel = params.channel_fwhm_us.unwrap_or(0.);
        let margin = 10. * sigma + channel;
        let fastest = high.max(if storage { beta } else { 0. });
        if (channel > 0. && fastest * sigma > 2.)
            || (storage && beta * sigma > 2.)
            || fastest * channel > 16.
        {
            return Ok(None);
        }
        let nodes: [f64; ORDER] =
            std::array::from_fn(|j| (PI * (j as f64 + 0.5) / ORDER as f64).cos());
        let denominators: [f64; ORDER] = std::array::from_fn(|j| {
            (0..ORDER)
                .filter(|&k| k != j)
                .map(|k| nodes[j] - nodes[k])
                .product()
        });
        let mut basis_rates = Vec::with_capacity(groups * ORDER);
        let mut bands = Vec::with_capacity(groups);
        for i in 0..groups {
            let a = low * (step * i as f64).exp();
            let half = a * step.exp_m1() / 2.;
            bands.push((a, half));
            basis_rates.extend(nodes.map(|x| half.mul_add(1. + x, a)));
        }
        let moments: Vec<_> = basis_rates
            .iter()
            .map(|&a| {
                // Beyond 10σ the Gaussian-folded prompt tail is below 6e-18 for ασ ≥ 7.
                if a * sigma >= 7. {
                    [0.; 3]
                } else {
                    super::folded_pulse::tilted_moments(a, sigma, channel)
                }
            })
            .collect();
        let slow_moment = if storage {
            super::folded_pulse::tilted_moments(beta, sigma, channel)[0]
        } else {
            0.
        };
        let mut onset = Vec::new();
        let mut onset_rows = Vec::new();
        if margin > 0. {
            let mut entries = 0usize;
            for &time in grid.nodes() {
                let first = edges.partition_point(|&t| t <= time - margin);
                let end = edges.partition_point(|&t| t < time + margin);
                entries = entries.saturating_add(end.saturating_sub(first));
            }
            let needed = entries
                .saturating_mul(size_of::<f64>())
                .saturating_add(rates.len().saturating_mul(size_of::<(usize, usize)>()));
            if needed > MAX_RESPONSE_BYTES {
                return Err(ResolutionError::ResponseSize {
                    needed,
                    limit: MAX_RESPONSE_BYTES,
                });
            }
            onset_rows
                .try_reserve_exact(rates.len())
                .map_err(|_| ResolutionError::GridRange)?;
            onset
                .try_reserve_exact(entries)
                .map_err(|_| ResolutionError::GridRange)?;
        }
        let mut first_bins = Vec::with_capacity(rates.len());
        for (node, &time) in grid.nodes().iter().enumerate() {
            if node % 128 == 0 && stop() {
                return Err(ResolutionError::Cancelled);
            }
            let first = edges.partition_point(|&t| t <= time - margin);
            let folded = super::folded_pulse::FoldedPulse {
                pulse: super::ikeda_carpenter::Pulse {
                    alpha: rates[node],
                    beta,
                    r: params.r.eval(energies[node]),
                },
                sigma,
                channel,
            };
            first_bins.push(
                (first < edges.len() && time + folded.support().1 >= edges[0])
                    .then(|| first.saturating_sub(1)),
            );
            // Before the recurrence starts, each edge needs its exact folded CDF.
            if margin > 0. {
                for &edge in edges[first..].iter().take_while(|&&e| e < time + margin) {
                    onset.push(grid.weights()[node] * (1. - folded.survival(edge - time)));
                }
                onset_rows.push((first, onset.len()));
            }
        }
        let mut events = Vec::with_capacity(rates.len());
        let mut ends = Vec::with_capacity(edges.len());
        for &edge in edges {
            while let Some(&time) = grid.nodes().get(events.len()) {
                if time + margin > edge {
                    break;
                }
                let i = events.len();
                let rate = rates[i];
                let group = (((rate / low).ln() / step) as usize).min(groups - 1);
                let (a, half) = bands[group];
                let x = ((rate - a) / half - 1.).clamp(-1., 1.);
                let delay = edge - time;
                let r = params.r.eval(energies[i]);

                if first_bins[i].is_none() {
                    events.push(Event {
                        group,
                        weight: 0.,
                        prompt: [[0.; 3]; ORDER],
                        storage: 0.,
                    });
                    continue;
                }
                let mut storage_weight = 0.;
                let weight = grid.weights()[i];
                let mut prompt = [[0.; 3]; ORDER];
                // Reuse factors before j without dividing by x − nodes[j], which can be zero.
                let mut prefix = 1.;
                for j in 0..ORDER {
                    let alpha = basis_rates[group * ORDER + j];
                    let mut product = prefix;
                    prefix *= x - nodes[j];
                    for &node in &nodes[j + 1..] {
                        product *= x - node;
                    }
                    let w = weight * product / denominators[j];
                    let (c0, c1, c2) = if coupled.is_some() {
                        storage_weight += w * r * ic_pulse(alpha, beta, 1., delay) / beta;
                        (1., 1., 1.)
                    } else if r == 0. {
                        (1., 1., 1.)
                    } else {
                        let k = alpha / (alpha - beta);
                        let slow = r * k.powi(3);
                        storage_weight += w * slow;
                        (1. - slow, 1. - r * k * k, 1. - r * k)
                    };
                    let d = alpha * delay;
                    if d > 745. {
                        continue;
                    }
                    let attenuation = w * (-d).exp();
                    let [m0, m1, m2] = moments[group * ORDER + j];
                    prompt[j] = [
                        attenuation
                            * (m0 * (c0 + d * (c1 + 0.5 * d * c2)) - m1 * (c1 + d * c2)
                                + 0.5 * m2 * c2),
                        attenuation * (m0 * (c1 + d * c2) - m1 * c2),
                        attenuation * m0 * c2,
                    ];
                }
                events.push(Event {
                    group,
                    weight,
                    prompt,
                    storage: if coupled.is_some() {
                        storage_weight
                    } else if r == 0. {
                        0.
                    } else {
                        storage_weight * slow_moment * (-beta * delay).exp()
                    },
                });
            }
            ends.push(events.len());
        }
        let mut attenuation = HashMap::new();
        for edge in edges.windows(2) {
            let width = edge[1] - edge[0];
            attenuation.entry(width.to_bits()).or_insert_with(|| {
                basis_rates
                    .iter()
                    .map(|rate| (-width * rate).exp())
                    .collect()
            });
            if let Some(c) = &mut coupled {
                c.transfer.entry(width.to_bits()).or_insert_with(|| {
                    basis_rates
                        .iter()
                        .map(|&a| transfer(a, beta, width))
                        .collect()
                });
            }
            if attenuation.len() == 16 {
                break;
            }
        }
        Ok(Some(Self {
            rates: basis_rates,
            attenuation,
            coupled,
            beta: if storage { beta } else { 0. },
            events,
            first_bins,
            onset,
            onset_rows,
            ends,
            edges: edges.to_vec(),
        }))
    }

    pub(super) fn first_bin(&self, node: usize) -> Option<usize> {
        *self.first_bins.get(node)?
    }

    pub(super) fn apply(&self, values: &[f64]) -> Vec<f64> {
        let mut cdf = vec![0.; self.edges.len()];
        let mut offset = 0;
        for (&(first, end), &v) in self.onset_rows.iter().zip(values) {
            if v != 0. {
                for (sum, mass) in cdf[first..].iter_mut().zip(&self.onset[offset..end]) {
                    *sum += mass * v;
                }
            }
            offset = end;
        }
        let mut states = vec![[0.; 3]; self.rates.len()];
        let nonnegative = values.iter().all(|&v| v >= 0.);
        let mut last = vec![f64::NEG_INFINITY; self.rates.len() / ORDER];
        let mut last_slow = f64::NEG_INFINITY;
        let mut slow = 0.;
        let mut previous = 0.;
        let mut start = 0;
        let mut bins = Vec::with_capacity(self.edges.len() - 1);
        for (i, &end) in self.ends.iter().enumerate() {
            if i > 0 {
                let dt = self.edges[i] - self.edges[i - 1];
                if self.beta > 0. {
                    slow = if self.coupled.is_none()
                        && self.beta * (self.edges[i] - last_slow) > 700.
                    {
                        0.
                    } else {
                        slow * (-self.beta * dt).exp()
                    };
                }
                let cached = self.attenuation.get(&dt.to_bits());
                if let Some(c) = &self.coupled {
                    let cached = c.transfer.get(&dt.to_bits());
                    for (j, &[s0, s1, s2]) in states.iter().enumerate() {
                        if s0 == 0. && s1 == 0. && s2 == 0. {
                            continue;
                        }
                        let [one, two, three] =
                            cached.map_or_else(|| transfer(self.rates[j], self.beta, dt), |v| v[j]);
                        slow += c.fraction * ((s0 - s1) * one + (s1 - s2) * two + s2 * three);
                    }
                }
                for (j, (&rate, [s0, s1, s2])) in self.rates.iter().zip(&mut states).enumerate() {
                    let d = rate * dt;
                    if rate * (self.edges[i] - last[j / ORDER]) > 700. {
                        *s0 = 0.;
                        *s1 = 0.;
                        *s2 = 0.;
                        continue;
                    }
                    let attenuation = cached.map_or_else(|| (-d).exp(), |v| v[j]);
                    *s0 = attenuation * (*s0 + d * (*s1 + 0.5 * d * *s2));
                    *s1 = attenuation * (*s1 + d * *s2);
                    *s2 *= attenuation;
                }
            }
            if self.beta > 0. {
                slow += self.events[start..end]
                    .iter()
                    .zip(&values[start..end])
                    .map(|(e, v)| e.storage * v)
                    .sum::<f64>();
            }
            let mut incident = 0.;
            for (event, &v) in self.events[start..end].iter().zip(&values[start..end]) {
                if v == 0. || event.weight == 0. {
                    continue;
                }
                last[event.group] = self.edges[i];
                if event.storage != 0. || self.coupled.is_some() {
                    last_slow = self.edges[i];
                }
                incident += v * event.weight;
                for (state, p) in states[event.group * ORDER..].iter_mut().zip(&event.prompt) {
                    for j in 0..3 {
                        state[j] += v * p[j];
                    }
                }
            }
            let survival = slow + states.iter().map(|s| s[0]).sum::<f64>();
            if i > 0 {
                let bin = incident + (previous - survival) + (cdf[i] - cdf[i - 1]);
                bins.push(if nonnegative { bin.max(0.) } else { bin });
            }
            previous = survival;
            start = end;
        }
        bins
    }
}

use super::{EnergyScale, FlightTimeGrid, IkedaCarpenter};
use std::{collections::HashMap, f64::consts::PI};

const ORDER: usize = 8;

struct Event {
    group: usize,
    first_bin: Option<usize>,
    weight: f64,
    prompt: [[f64; 3]; ORDER],
    storage: f64,
}

pub(super) struct PulseResponse {
    rates: Vec<f64>,
    attenuation: HashMap<u64, Vec<f64>>,
    beta: f64,
    events: Vec<Event>,
    ends: Vec<usize>,
    edges: Vec<f64>,
}

impl PulseResponse {
    pub(super) fn new(
        pulse: &IkedaCarpenter,
        edges: &[f64],
        grid: &FlightTimeGrid,
    ) -> Option<Self> {
        if !pulse.analytic() {
            return None;
        }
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
            return None;
        }
        let step = ((high / low).ln() / groups as f64).max(f64::EPSILON);
        let storage = energies.iter().any(|&e| params.r.eval(e) > 0.);
        let beta = params.beta;
        if storage && beta >= 0.75 * low && beta <= 1.25 * high {
            return None;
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
        let mut events = Vec::with_capacity(rates.len());
        let mut ends = Vec::with_capacity(edges.len());
        for (i_edge, &edge) in edges.iter().enumerate() {
            while let Some(&time) = grid.nodes().get(events.len()) {
                if time > edge {
                    break;
                }
                let i = events.len();
                let rate = rates[i];
                let group = (((rate / low).ln() / step) as usize).min(groups - 1);
                let (a, half) = bands[group];
                let x = ((rate - a) / half - 1.).clamp(-1., 1.);
                let delay = edge - time;
                let r = params.r.eval(energies[i]);
                let first_bin = if time == edge {
                    i_edge
                } else {
                    i_edge.saturating_sub(1)
                };
                let horizon = super::ikeda_carpenter::Pulse {
                    alpha: rate,
                    beta,
                    r,
                }
                .horizon();
                if first_bin >= edges.len() - 1 || (i_edge == 0 && delay > horizon) {
                    events.push(Event {
                        group,
                        first_bin: None,
                        weight: 0.,
                        prompt: [[0.; 3]; ORDER],
                        storage: 0.,
                    });
                    continue;
                }
                let mut storage_weight = 0.;
                let weight = grid.weights()[i];
                let prompt = std::array::from_fn(|j| {
                    let alpha = basis_rates[group * ORDER + j];
                    let w = weight
                        * (0..ORDER)
                            .filter(|&k| k != j)
                            .map(|k| x - nodes[k])
                            .product::<f64>()
                        / denominators[j];
                    let (c0, c1, c2) = if r == 0. {
                        (1., 1., 1.)
                    } else {
                        let k = alpha / (alpha - beta);
                        let slow = r * k.powi(3);
                        storage_weight += w * slow;
                        (1. - slow, 1. - r * k * k, 1. - r * k)
                    };
                    let d = alpha * delay;
                    if d > 745. {
                        return [0.; 3];
                    }
                    let attenuation = w * (-d).exp();
                    [
                        attenuation * (c0 + d * (c1 + 0.5 * d * c2)),
                        attenuation * (c1 + d * c2),
                        attenuation * c2,
                    ]
                });
                events.push(Event {
                    group,
                    first_bin: Some(first_bin),
                    weight,
                    prompt,
                    storage: if r == 0. {
                        0.
                    } else {
                        storage_weight * (-beta * delay).exp()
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
            if attenuation.len() == 16 {
                break;
            }
        }
        Some(Self {
            rates: basis_rates,
            attenuation,
            beta: if storage { beta } else { 0. },
            events,
            ends,
            edges: edges.to_vec(),
        })
    }

    pub(super) fn first_bin(&self, node: usize) -> Option<usize> {
        self.events.get(node)?.first_bin
    }

    pub(super) fn apply(&self, values: &[f64]) -> Vec<f64> {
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
                    slow = if self.beta * (self.edges[i] - last_slow) > 700. {
                        0.
                    } else {
                        slow * (-self.beta * dt).exp()
                    };
                }
                let cached = self.attenuation.get(&dt.to_bits());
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
                if v == 0. || event.first_bin.is_none() {
                    continue;
                }
                last[event.group] = self.edges[i];
                if event.storage != 0. {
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
                let bin = incident + (previous - survival);
                bins.push(if nonnegative { bin.max(0.) } else { bin });
            }
            previous = survival;
            start = end;
        }
        bins
    }
}

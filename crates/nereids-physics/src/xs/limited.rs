use super::{CrossSectionError, CrossSections, channel, charged, penetrability};
use nereids_core::constants::{HBAR_EV_S, NEUTRON_MASS_MEV, SPEED_OF_LIGHT};
use nereids_endf::rml::{ChannelGroup, LogarithmicBackground, ReactionChannel, RmlRange};
use num_complex::Complex64;

type Error = CrossSectionError;

/// Inverse fine-structure constant (CODATA 2018).
const INVERSE_FINE_STRUCTURE: f64 = 137.035_999_084;

struct Pole {
    energy: f64,
    capture: f64,
    amplitudes: Vec<f64>,
}

struct Group<'a> {
    channels: &'a [ReactionChannel],
    weight: f64,
    poles: Vec<Pole>,
}

pub(super) struct Limited<'a> {
    awr: f64,
    groups: Vec<Group<'a>>,
}

fn validate(group: &ChannelGroup, [low, high]: [f64; 2]) -> Result<(), Error> {
    if !group.j.is_finite() || group.j < 0.0 || !matches!(group.parity, -1 | 1) {
        return Err(Error::InvalidData("invalid LRF=7 spin group"));
    }
    for c in &group.channels {
        if let Some(b) = &c.background
            && (b.ed >= low
                || b.eu <= high
                || [b.ed, b.eu, b.r0, b.r1, b.r2, b.s0, b.s1]
                    .iter()
                    .any(|x| !x.is_finite()))
        {
            return Err(Error::InvalidData("invalid LRF=7 logarithmic background"));
        }
        if [
            c.reduced_mass,
            c.charge_product,
            c.channel_spin,
            c.true_radius,
            c.effective_radius,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
            || !c.q.is_finite()
            || !c.boundary.is_finite()
            || c.mt == 102
            || ((c.calculate_penetrability || c.calculate_shift) && c.reduced_mass <= 0.0)
            || (c.mt == 2 && (c.charge_product != 0.0 || c.q != 0.0 || c.reduced_mass <= 0.0))
        {
            return Err(Error::InvalidData("invalid LRF=7 reaction channel"));
        }
    }
    Ok(())
}

impl<'a> Limited<'a> {
    pub(super) fn new(range: &'a RmlRange, spin: f64, bounds: [f64; 2]) -> Result<Self, Error> {
        if !range.awr.is_finite()
            || range.awr <= 0.0
            || range.spin_groups.is_empty()
            || !spin.is_finite()
            || spin < 0.0
        {
            return Err(Error::InvalidData("invalid LRF=7 entrance parameters"));
        }
        let mut groups = Vec::new();
        for group in &range.spin_groups {
            validate(group, bounds)?;
            let mut poles = Vec::new();
            for level in &group.resonances {
                if !level.energy.is_finite()
                    || !level.gamma_gamma.is_finite()
                    || level.gamma_gamma < 0.0
                    || level.widths.len() != group.channels.len()
                    || level.widths.iter().any(|x| !x.is_finite())
                {
                    return Err(Error::InvalidData("invalid LRF=7 level widths"));
                }
                let mut amplitudes = level.widths.clone();
                if !range.reduced_widths {
                    let cm = channel::lab_to_cm_energy(level.energy, range.awr);
                    for (a, c) in amplitudes.iter_mut().zip(&group.channels) {
                        if *a != 0.0 {
                            let p = factors(c, (cm + c.q).abs())?.im;
                            if p <= 0.0 {
                                return Err(Error::InvalidData(
                                    "nonzero partial width at zero penetrability",
                                ));
                            }
                            *a = (a.abs() / 2.0 / p).sqrt().copysign(*a);
                            if !a.is_finite() {
                                return Err(Error::InvalidData("unrepresentable reduced width"));
                            }
                        }
                    }
                }
                if amplitudes.iter().any(|&x| x != 0.0) {
                    poles.push(Pole {
                        energy: level.energy,
                        capture: level.gamma_gamma,
                        amplitudes,
                    });
                }
            }
            groups.push(Group {
                channels: &group.channels,
                weight: channel::statistical_weight(group.j, spin),
                poles,
            });
        }
        Ok(Self {
            awr: range.awr,
            groups,
        })
    }

    pub(super) fn features(&self, lines: &mut Vec<(f64, f64)>) -> Result<(), Error> {
        for group in &self.groups {
            for pole in &group.poles {
                let cm = channel::lab_to_cm_energy(pole.energy, self.awr);
                let mut width = pole.capture;
                for (c, &a) in group.channels.iter().zip(&pole.amplitudes) {
                    if a != 0.0 {
                        width += 2.0 * a * a * factors(c, cm + c.q)?.im;
                    }
                }
                lines.push((pole.energy, width));
            }
        }
        Ok(())
    }

    pub(super) fn evaluate(&self, energy: f64) -> Result<CrossSections, Error> {
        let cm = channel::lab_to_cm_energy(energy, self.awr);
        let scale = channel::pi_over_k_squared_barns(energy, self.awr);
        let mut xs = CrossSections::default();
        for group in &self.groups {
            group.accumulate(energy, cm, scale * group.weight, &mut xs)?;
        }
        xs.total = xs.elastic + xs.reaction;
        if !xs.total.is_finite() {
            return Err(Error::InvalidData("nonfinite LRF=7 cross section"));
        }
        Ok(xs)
    }
}

fn factors(c: &ReactionChannel, kinetic: f64) -> Result<Complex64, Error> {
    let k = channel::wave_number_from_cm(kinetic.abs(), c.reduced_mass);
    let rho = k * c.true_radius;
    let coulomb_scale =
        c.charge_product / INVERSE_FINE_STRUCTURE * NEUTRON_MASS_MEV * 1e6 * c.reduced_mass
            / (HBAR_EV_S * SPEED_OF_LIGHT * 1e15);
    let (p, s) = if kinetic <= 0.0 {
        let shift = if !c.calculate_shift {
            0.0
        } else if c.charge_product == 0.0 {
            penetrability::shift_factor_closed(c.l, rho)
        } else {
            charged::closed(c.l, rho, coulomb_scale * c.true_radius)?
        };
        (0.0, shift)
    } else if !c.calculate_penetrability && !c.calculate_shift {
        (1.0, 0.0)
    } else if rho == 0.0 || c.charge_product == 0.0 {
        (
            penetrability::penetrability(c.l, rho),
            penetrability::shift_factor(c.l, rho),
        )
    } else {
        charged::open(c.l, coulomb_scale / k, rho)?
    };
    let shift = if c.calculate_shift {
        s - c.boundary
    } else {
        0.0
    };
    let penetration = if kinetic > 0.0 && !c.calculate_penetrability {
        1.0
    } else {
        p
    };
    if !shift.is_finite() || !penetration.is_finite() {
        return Err(Error::InvalidData("invalid channel logarithmic derivative"));
    }
    Ok(Complex64::new(shift, penetration))
}

// ENDF-102 D.77.
pub(super) fn background(b: &LogarithmicBackground, energy: f64) -> Result<f64, Error> {
    if !(b.ed < energy && energy < b.eu) {
        return Err(Error::InvalidData("energy outside LRF=7 background limits"));
    }
    let log = (b.eu - energy).ln() - (energy - b.ed).ln();
    let value = b.r0 + energy * (b.r1 + energy * b.r2)
        - b.s1 * (b.eu - b.ed)
        - (b.s0 + b.s1 * energy) * log;
    if !value.is_finite() {
        return Err(Error::InvalidData("nonfinite LRF=7 background"));
    }
    Ok(value)
}

fn pole_direction(amplitudes: &[f64], waves: &[Complex64], basis: &mut Vec<Vec<f64>>) {
    let mut direction: Vec<_> = amplitudes
        .iter()
        .zip(waves)
        .map(|(&g, &l)| if l == Complex64::default() { 0.0 } else { g })
        .collect();
    let norm = |v: &[f64]| v.iter().fold(0.0_f64, |sum, &x| sum.hypot(x));
    let initial = norm(&direction);
    if initial == 0.0 {
        return;
    }
    for value in &mut direction {
        *value /= initial;
    }
    for _ in 0..2 {
        for q in basis.iter() {
            let projection: f64 = direction.iter().zip(q).map(|(x, y)| x * y).sum();
            for (x, y) in direction.iter_mut().zip(q) {
                *x -= projection * y;
            }
        }
    }
    let residual = norm(&direction);
    if residual > f64::EPSILON * amplitudes.len() as f64 {
        for x in &mut direction {
            *x /= residual;
        }
        basis.push(direction);
    }
}

struct Term<'a> {
    gamma: &'a [f64],
    denominator: Complex64,
    capture: f64,
    border: Option<usize>,
}

// ENDF-102 Eqs. D.47–D.54, with diagonal radiative loss in level space.
impl Group<'_> {
    fn accumulate(
        &self,
        energy: f64,
        cm: f64,
        scale: f64,
        xs: &mut CrossSections,
    ) -> Result<(), Error> {
        let channels = self.channels;
        let n = channels.len();
        let waves = channels
            .iter()
            .map(|c| factors(c, cm + c.q))
            .collect::<Result<Vec<_>, _>>()?;
        let mut basis = Vec::new();
        let mut terms = Vec::new();
        let mut size = n;
        for pole in &self.poles {
            let d = Complex64::new(pole.energy - energy, -0.5 * pole.capture);
            if d == Complex64::default() {
                // At an undamped pole, only the span of its active channel amplitudes enters the collision matrix.
                pole_direction(&pole.amplitudes, &waves, &mut basis);
                continue;
            }
            let width: f64 = pole
                .amplitudes
                .iter()
                .zip(&waves)
                .map(|(g, l)| g * g * l.norm())
                .sum();
            let border = (d.norm() <= width).then(|| {
                size += 1;
                size - 1
            });
            terms.push(Term {
                gamma: &pole.amplitudes,
                denominator: d,
                capture: pole.capture,
                border,
            });
        }
        for gamma in &basis {
            terms.push(Term {
                gamma,
                denominator: Complex64::default(),
                capture: 0.0,
                border: Some(size),
            });
            size += 1;
        }
        let mut matrix = vec![vec![Complex64::default(); size]; size];
        // ENDF-102 D.42, D.76.
        let mut diagonal = vec![0.0; n];
        for (i, row) in matrix.iter_mut().take(n).enumerate() {
            row[i] = 1.0.into();
            if let Some(b) = &channels[i].background {
                diagonal[i] = background(b, energy)?;
                row[i] -= diagonal[i] * waves[i];
            }
        }
        for &Term {
            gamma,
            denominator: d,
            border,
            ..
        } in &terms
        {
            if let Some(b) = border {
                matrix[b][b] = d;
                for (i, g) in gamma.iter().enumerate() {
                    matrix[i][b] = (-g).into();
                    matrix[b][i] = -g * waves[i];
                }
            } else {
                for (i, &g) in gamma.iter().enumerate() {
                    for (j, &other) in gamma.iter().enumerate() {
                        matrix[i][j] -= g * other / d * waves[j];
                    }
                }
            }
        }
        for (entrance, c) in channels.iter().enumerate().filter(|(_, c)| c.mt == 2) {
            let p = waves[entrance].im;
            let phi = penetrability::phase_shift(
                c.l,
                channel::wave_number_from_cm(cm, c.reduced_mass) * c.effective_radius,
            );
            let mut rhs = vec![Complex64::default(); size];
            rhs[entrance] = diagonal[entrance].into();
            for &Term {
                gamma,
                denominator: d,
                border,
                ..
            } in &terms
            {
                let g = gamma[entrance];
                if let Some(b) = border {
                    rhs[b] = g.into();
                } else {
                    for (r, &a) in rhs.iter_mut().zip(gamma) {
                        *r += a * g / d;
                    }
                }
            }
            let x = solve(matrix.clone(), rhs)?;
            for (out, exit) in channels.iter().enumerate() {
                let probability = if out == entrance {
                    4.0 * (phi.sin() - Complex64::from_polar(p, -phi) * x[out]).norm_sqr()
                } else {
                    4.0 * p * waves[out].im * x[out].norm_sqr()
                };
                let value = scale * probability;
                if exit.mt == 2 {
                    xs.elastic += value;
                } else {
                    xs.reaction += value;
                    if matches!(exit.mt, 18..=21 | 38) {
                        xs.fission += value;
                    } else {
                        xs.other_reactions += value;
                    }
                }
            }
            for &Term {
                gamma,
                denominator: d,
                border,
                capture,
            } in &terms
            {
                if capture == 0.0 {
                    continue;
                }
                let y = border.map_or_else(
                    || {
                        let feedback: Complex64 = gamma
                            .iter()
                            .zip(&waves)
                            .zip(&x)
                            .map(|((g, l), a)| g * l * a)
                            .sum();
                        (gamma[entrance] + feedback) / d
                    },
                    |b| x[b],
                );
                let capture = scale * 2.0 * p * capture * y.norm_sqr();
                xs.capture += capture;
                xs.reaction += capture;
            }
        }
        Ok(())
    }
}

fn solve(mut a: Vec<Vec<Complex64>>, mut b: Vec<Complex64>) -> Result<Vec<Complex64>, Error> {
    for col in 0..b.len() {
        let pivot = (col..b.len())
            .max_by(|&i, &j| a[i][col].norm().total_cmp(&a[j][col].norm()))
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        let (top, bottom) = a.split_at_mut(col + 1);
        let row = &top[col];
        if row[col] == Complex64::default() {
            return Err(Error::InvalidData("singular Reich-Moore system"));
        }
        let source = b[col];
        for (r, right) in bottom.iter_mut().zip(&mut b[col + 1..]) {
            let ratio = r[col] / row[col];
            for j in col + 1..r.len() {
                r[j] -= ratio * row[j];
            }
            *right -= ratio * source;
        }
    }
    for i in (0..b.len()).rev() {
        let sum: Complex64 = a[i][i + 1..]
            .iter()
            .zip(&b[i + 1..])
            .map(|(a, x)| a * x)
            .sum();
        b[i] = (b[i] - sum) / a[i][i];
    }
    Ok(b)
}

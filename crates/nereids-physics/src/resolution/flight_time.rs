use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridError {
    TooFewEdges,
    NonFiniteEdge,
    NonIncreasingEdges,
    InvalidMargin,
    NonPositiveTime,
    ZeroNodes,
    UnrepresentableGrid,
}

impl std::fmt::Display for GridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewEdges => "at least two detector edges are required",
            Self::NonFiniteEdge => "detector edges must be finite",
            Self::NonIncreasingEdges => "detector edges must increase strictly",
            Self::InvalidMargin => "time margins must be finite and nonnegative",
            Self::NonPositiveTime => "the grid must start at a positive flight time",
            Self::ZeroNodes => "each cell requires at least one quadrature node",
            Self::UnrepresentableGrid => "the requested quadrature grid cannot be represented",
        })
    }
}

impl std::error::Error for GridError {}

#[derive(Debug)]
pub struct FlightTimeGrid {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    boundaries: Vec<f64>,
}

impl FlightTimeGrid {
    /// Constructs a composite Gauss–Legendre grid in microseconds.
    pub fn new(
        bin_edges_us: &[f64],
        nodes_per_bin: usize,
        margin_below_us: f64,
        margin_above_us: f64,
    ) -> Result<Self, GridError> {
        if bin_edges_us.len() < 2 {
            return Err(GridError::TooFewEdges);
        }
        if bin_edges_us.iter().any(|x| !x.is_finite()) {
            return Err(GridError::NonFiniteEdge);
        }
        if bin_edges_us.windows(2).any(|e| e[0] >= e[1]) {
            return Err(GridError::NonIncreasingEdges);
        }
        if [margin_below_us, margin_above_us]
            .iter()
            .any(|&m| !m.is_finite() || m < 0.0)
        {
            return Err(GridError::InvalidMargin);
        }
        if nodes_per_bin == 0 {
            return Err(GridError::ZeroNodes);
        }
        let first = bin_edges_us[0];
        let last_index = bin_edges_us.len() - 1;
        let last = bin_edges_us[last_index];
        let lower = first - margin_below_us;
        let upper = last + margin_above_us;
        if lower <= 0.0 {
            return Err(GridError::NonPositiveTime);
        }
        if !upper.is_finite()
            || (margin_below_us > 0.0 && lower == first)
            || (margin_above_us > 0.0 && upper == last)
        {
            return Err(GridError::UnrepresentableGrid);
        }

        let mut boundaries = Vec::new();
        extend_margin(&mut boundaries, first, first - bin_edges_us[1], lower)?;
        boundaries.reverse();
        boundaries.extend_from_slice(bin_edges_us);
        extend_margin(
            &mut boundaries,
            last,
            last - bin_edges_us[last_index - 1],
            upper,
        )?;
        Self::on_boundaries(boundaries, nodes_per_bin)
    }

    pub(crate) fn on_boundaries(
        boundaries: Vec<f64>,
        nodes_per_bin: usize,
    ) -> Result<Self, GridError> {
        if nodes_per_bin == 0 {
            return Err(GridError::ZeroNodes);
        }
        let size = (boundaries.len() - 1)
            .checked_mul(nodes_per_bin)
            .ok_or(GridError::UnrepresentableGrid)?;
        let mut nodes = Vec::new();
        let mut weights = Vec::new();
        nodes
            .try_reserve_exact(size)
            .map_err(|_| GridError::UnrepresentableGrid)?;
        weights
            .try_reserve_exact(size)
            .map_err(|_| GridError::UnrepresentableGrid)?;
        let rule = gauss_legendre(nodes_per_bin)?;
        for cell in boundaries.windows(2) {
            let width = cell[1] - cell[0];
            for &(x, w) in &rule {
                let node = if x <= 0.0 {
                    ((1.0 + x) * 0.5).mul_add(width, cell[0])
                } else {
                    ((x - 1.0) * 0.5).mul_add(width, cell[1])
                };
                let weight = (0.5 * w) * width;
                if node <= cell[0]
                    || node >= cell[1]
                    || nodes.last().is_some_and(|&prev| node <= prev)
                    || weight <= 0.0
                {
                    return Err(GridError::UnrepresentableGrid);
                }
                nodes.push(node);
                weights.push(weight);
            }
        }
        Ok(Self {
            nodes,
            weights,
            boundaries,
        })
    }

    pub(super) fn reanchored(&self, first: f64, shift: f64, old_light: f64, light: f64) -> Self {
        // Without an early margin, move the lower endpoint of the first cell instead.
        let first = if first == old_light {
            self.boundaries[1]
        } else {
            first
        };
        let stretch = (first + shift - light) / (first - old_light);
        let map = |&t: &f64| {
            if t < first {
                (t - old_light).mul_add(stretch, light)
            } else {
                t + shift
            }
        };
        Self {
            nodes: self.nodes.iter().map(map).collect(),
            weights: self
                .weights
                .iter()
                .zip(&self.nodes)
                .map(|(&w, &t)| if t < first { w * stretch } else { w })
                .collect(),
            boundaries: self.boundaries.iter().map(map).collect(),
        }
    }

    pub(super) fn translated(&self, shift: f64) -> Result<Self, GridError> {
        if self.boundaries[0] + shift <= 0. || !shift.is_finite() {
            return Err(GridError::NonPositiveTime);
        }
        Ok(Self {
            nodes: self.nodes.iter().map(|t| t + shift).collect(),
            weights: self.weights.clone(),
            boundaries: self.boundaries.iter().map(|t| t + shift).collect(),
        })
    }

    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn cell_boundaries(&self) -> &[f64] {
        &self.boundaries
    }
}

fn extend_margin(edges: &mut Vec<f64>, origin: f64, step: f64, end: f64) -> Result<(), GridError> {
    if origin == end {
        return Ok(());
    }
    let count = ((end - origin) / step).ceil() as usize;
    edges
        .try_reserve(count)
        .map_err(|_| GridError::UnrepresentableGrid)?;
    let mut previous = origin;
    for i in 1..count {
        let edge = (i as f64).mul_add(step, origin);
        if edge.to_bits().abs_diff(end.to_bits()) <= 64
            || (step > 0.0 && edge >= end)
            || (step < 0.0 && edge <= end)
        {
            break;
        }
        if edge == previous {
            return Err(GridError::UnrepresentableGrid);
        }
        edges.push(edge);
        previous = edge;
    }
    edges.push(end);
    Ok(())
}

fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut prior, mut value) = (1.0, x);
    for k in 2..=n {
        let k = k as f64;
        (prior, value) = (value, ((2.0 * k - 1.0) * x * value - (k - 1.0) * prior) / k);
    }
    let derivative = n as f64 * (prior - x * value) / ((1.0 - x) * (1.0 + x));
    (value, derivative)
}

pub(crate) fn gauss_legendre(n: usize) -> Result<Vec<(f64, f64)>, GridError> {
    let mut rule = Vec::new();
    rule.try_reserve_exact(n)
        .map_err(|_| GridError::UnrepresentableGrid)?;
    rule.resize(n, (0.0, 0.0));
    for i in 0..n.div_ceil(2) {
        let mut x = if i == n - 1 - i {
            0.0
        } else {
            (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos()
        };
        let mut converged = false;
        for _ in 0..32 {
            let (value, slope) = legendre(n, x);
            let next = x - value / slope;
            converged = (next - x).abs() <= f64::EPSILON;
            x = next;
            if converged {
                break;
            }
        }
        let slope = legendre(n, x).1;
        let w = 2.0 / ((1.0 - x) * (1.0 + x) * slope * slope);
        if !converged || !w.is_finite() || w <= 0.0 {
            return Err(GridError::UnrepresentableGrid);
        }
        rule[i] = (-x, w);
        rule[n - 1 - i] = (x, w);
    }
    Ok(rule)
}

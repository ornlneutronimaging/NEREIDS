use super::CHANNELS;
use crate::xs::CrossSectionError;

const NODES: [f64; 8] = [
    0.0,
    0.20778495500789847,
    0.4058451513773972,
    0.5860872354676911,
    0.7415311855993945,
    0.8648644233597691,
    0.9491079123427585,
    0.9914553711208126,
];
const KRONROD: [f64; 8] = [
    0.20948214108472783,
    0.20443294007529889,
    0.19035057806478542,
    0.1690047266392679,
    0.14065325971552592,
    0.10479001032225018,
    0.06309209262997855,
    0.022935322010529225,
];
const GAUSS: [f64; 4] = [
    0.4179591836734694,
    0.3818300505051189,
    0.27970539148927667,
    0.1294849661688697,
];

pub(super) struct Panel {
    pub moments: [f64; 3 * CHANNELS],
    pub error: [f64; CHANNELS],
}

pub(super) fn integrate(
    f: &impl Fn(f64) -> Result<[f64; 3 * CHANNELS], CrossSectionError>,
    a: f64,
    b: f64,
    depth: u32,
    tolerance: Option<&[f64; CHANNELS]>,
) -> Result<Panel, CrossSectionError> {
    let mid = (a + b) * 0.5;
    let half = (b - a) * 0.5;
    let center = f(mid)?;
    let mut fine = center.map(|v| v * KRONROD[0]);
    let mut coarse = center.map(|v| v * GAUSS[0]);
    for n in 1..8 {
        let left = f(mid - half * NODES[n])?;
        let right = f(mid + half * NODES[n])?;
        for i in 0..3 * CHANNELS {
            let sum = left[i] + right[i];
            fine[i] += KRONROD[n] * sum;
            if n % 2 == 0 {
                coarse[i] += GAUSS[n / 2] * sum;
            }
        }
    }
    let error = std::array::from_fn(|i| {
        let j = i + 2 * CHANNELS;
        (fine[j] - coarse[j]).abs() * half
    });
    let resolved = if let Some(limit) = tolerance {
        (0..CHANNELS).all(|i| error[i] <= limit[i] * (b - a))
    } else {
        (0..2 * CHANNELS).all(|i| {
            (fine[i] - coarse[i]).abs() * half
                <= 1e-11 + 2e-8 * half * (fine[i].abs() + fine[i % CHANNELS].abs())
        })
    };
    if resolved {
        return Ok(Panel {
            moments: fine.map(|v| v * half),
            error,
        });
    }
    if tolerance.is_some() && (depth == 16 || mid == a || mid == b) {
        return Err(CrossSectionError::Derivative(
            "unresolved Doppler derivative: residual quadrature exceeds tolerance".into(),
        ));
    }
    if depth == 40 || mid == a || mid == b {
        return Err(CrossSectionError::InvalidData(
            "Doppler quadrature did not converge",
        ));
    }
    let left = integrate(f, a, mid, depth + 1, tolerance)?;
    let right = integrate(f, mid, b, depth + 1, tolerance)?;
    Ok(Panel {
        moments: std::array::from_fn(|i| left.moments[i] + right.moments[i]),
        error: std::array::from_fn(|i| left.error[i] + right.error[i]),
    })
}

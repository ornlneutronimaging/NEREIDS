use crate::poisson::invert_information;
use crate::{Calibration, CountsConfig, CountsData, CountsError, Parameter};

type Matrix = Vec<Vec<f64>>;

use nereids_core::records::JointRole as Role;

struct Layout {
    parameters: Vec<Parameter>,
    local: Vec<usize>,
    shared: Vec<usize>,
}

impl Layout {
    fn new(parameters: &[Parameter], groups: usize, roles: &[Role]) -> Result<Self, CountsError> {
        if groups > parameters.len() || parameters.len() != roles.len() {
            return Err(CountsError::InvalidInput(
                "Declare a role for every map parameter.",
            ));
        }
        let mut local = Vec::new();
        let mut shared = Vec::new();
        for (i, (&p, &role)) in parameters.iter().zip(roles).enumerate() {
            p.validate()?;
            if p.free() == (role == Role::Fixed) {
                return Err(CountsError::InvalidInput(
                    "Fixed roles require a stated constant and fitted roles require a range.",
                ));
            }
            match role {
                Role::Shared if i < groups => {
                    return Err(CountsError::InvalidInput(
                        "Free densities must vary per pixel.",
                    ));
                }
                Role::Shared => shared.push(i),
                Role::Pixel => local.push(i),
                Role::Fixed => (),
            }
        }
        if local.is_empty() && shared.is_empty() {
            return Err(CountsError::InvalidInput("The map has no fitted terms."));
        }
        Ok(Self {
            parameters: parameters.to_vec(),
            local,
            shared,
        })
    }
}

struct Roster {
    included: Vec<usize>,
    excluded: Vec<(usize, CountsError)>,
}

impl Roster {
    fn new(
        pixels: &[Option<CountsData>],
        config: &CountsConfig,
        layout: &Layout,
    ) -> Result<Self, CountsError> {
        let mut included = Vec::new();
        let mut excluded = Vec::new();
        let first = pixels
            .iter()
            .flatten()
            .next()
            .ok_or(CountsError::NoCounts)?;
        let mut remaining = 0;
        for (index, pixel) in pixels.iter().enumerate() {
            let Some(data) = pixel else { continue };
            data.validate()?;
            if data.bin_edges_us != first.bin_edges_us
                || data.exposure_ratio != first.exposure_ratio
                || data.background.each_ref().map(Option::is_some)
                    != first.background.each_ref().map(Option::is_some)
            {
                return Err(CountsError::InvalidInput(
                    "Map pixels need common edges, exposures and detector template roles.",
                ));
            }
            let bins = data.informative_bins();
            let populated = |arm: &[u64]| {
                arm.iter()
                    .enumerate()
                    .any(|(i, &v)| data.included(i) && v > 0)
            };
            let open = populated(&data.open);
            let sample = populated(&data.sample);
            let problem = if !open && !sample {
                Some(CountsError::NoCounts)
            } else if config.groups.iter().any(|g| g.density.free()) && (!open || !sample) {
                Some(CountsError::EmptyDensityArm(if open {
                    "sample"
                } else {
                    "open-beam"
                }))
            } else if bins < layout.local.len() {
                Some(CountsError::Unidentifiable(
                    "pixel terms from the included bins",
                ))
            } else {
                None
            };
            if let Some(error) = problem {
                excluded.push((index, error));
            } else {
                included.push(index);
                remaining += bins - layout.local.len();
            }
        }
        if included.is_empty() {
            return Err(CountsError::NoCounts);
        }
        if remaining < layout.shared.len() {
            return Err(CountsError::Unidentifiable(
                "shared terms from the included bins",
            ));
        }
        Ok(Self { included, excluded })
    }
}

fn inverse(info: &Matrix, columns: &[usize]) -> Result<Matrix, CountsError> {
    let block: Matrix = columns
        .iter()
        .map(|&i| columns.iter().map(|&j| info[i][j]).collect())
        .collect();
    invert_information(&block, columns)
}

pub(super) fn check_layout(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    use Role::*;
    let free = cfg.groups[0].density;
    let fixed = Parameter::fixed(0.);
    let parameters = [fixed, free, free, free];
    let layout = Layout::new(&parameters, 2, &[Fixed, Pixel, Shared, Pixel]).unwrap();
    assert_eq!(layout.local, [1, 3]);
    assert_eq!(layout.shared, [2]);
    assert_eq!(layout.parameters[1].initial, free.initial);
    assert!(Layout::new(&parameters, 2, &[Fixed, Pixel, Shared]).is_err());
    assert!(Layout::new(&parameters, 2, &[Fixed, Shared, Shared, Pixel]).is_err());
    assert!(Layout::new(&parameters, 2, &[Fixed, Pixel, Fixed, Pixel]).is_err());
    let mut permuted = parameters;
    permuted.swap(0, 1);
    assert_eq!(
        Layout::new(&permuted, 2, &[Pixel, Fixed, Pixel, Shared])
            .unwrap()
            .local,
        [0, 2]
    );

    let collinear = vec![vec![1., 2.], vec![2., 4.]];
    assert!(
        matches!(inverse(&collinear,&[0,1]),Err(CountsError::UnidentifiableParameters(s)) if s.contains("[0, 1]"))
    );
    assert_eq!(inverse(&collinear, &[1]).unwrap(), [vec![0.25]]);

    cfg.normalization[0] = Parameter {
        initial: 1.,
        lower: 0.1,
        upper: 2.,
    };
    let model = crate::model::CountsModel::new(&data, &cal, &cfg).unwrap();
    let mut roles = vec![Fixed; model.parameters.len()];
    roles[0] = Pixel;
    roles[2] = Shared;
    let layout = Layout::new(&model.parameters, 1, &roles).unwrap();
    data.open[0] = 0;
    data.sample[1] = 0;
    data.excluded = Some([false, false, true].into());
    let mut empty = data.clone();
    empty.open[1] = 0;
    let mut masked = data.clone();
    masked.excluded = Some([true; 3].into());
    let pixels = [None, Some(empty), Some(data.clone()), Some(masked)];
    let roster = Roster::new(&pixels, &cfg, &layout).unwrap();
    assert_eq!(roster.included, [2]);
    assert!(matches!(
        roster.excluded.as_slice(),
        [
            (1, CountsError::EmptyDensityArm("open-beam")),
            (3, CountsError::NoCounts)
        ]
    ));
    cfg.groups[0].density.lower = 0.;
    let mut no_open = data.clone();
    no_open.open.fill(0);
    let mut blank = no_open.clone();
    blank.sample.fill(0);
    blank.background[0] = Some([1.; 3].into());
    assert!(matches!(
        Roster::new(&[Some(blank)], &cfg, &layout),
        Err(CountsError::NoCounts)
    ));
    let roster = Roster::new(&[Some(no_open), Some(data.clone())], &cfg, &layout).unwrap();
    assert_eq!(roster.included, [1]);
    assert!(matches!(
        roster.excluded[0].1,
        CountsError::EmptyDensityArm("open-beam")
    ));
    data.excluded = Some([true, true, false].into());
    assert!(matches!(
        Roster::new(&[Some(data)], &cfg, &layout),
        Err(CountsError::Unidentifiable(_))
    ));
}

mod score;
pub(super) use score::check_score;

mod local;
pub(super) use local::check_local;

mod step;
pub(super) use step::check_step;

mod solve;
pub(super) use solve::check_solve;

mod covariance;
pub(super) use covariance::check_covariance;

mod support;
pub(super) use support::check_support;

mod grid;
pub(super) use grid::check_grid;

pub(super) use grid::check_reference;

pub(super) use grid::report::check_report;

mod coverage;
pub(super) use coverage::check_coverage;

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
    let roster = Roster::new(&pixels, &cfg).unwrap();
    assert_eq!(roster.included, [1, 2]);
    assert_eq!(roster.excluded[0].0, 0);
    assert_eq!(roster.excluded[1].0, 3);
    assert_eq!(layout.shared, [2]);
    let mut bad = data;
    bad.exposure_ratio = 0.;
    let stop = Roster::new(&[None, Some(bad)], &cfg).err().unwrap();
    assert_eq!(stop.excluded[0].0, 0);
    assert_eq!(stop.pixel, Some(1));
    assert_eq!(
        Roster::new(&[None, None], &cfg)
            .err()
            .unwrap()
            .excluded
            .len(),
        2
    );
}

mod support;
use support::Roster;

mod endpoint;

mod score;
pub(super) use score::check_score;

mod qr;
pub(super) use qr::check_qr;

mod projection;
pub(super) use projection::check_projection;

mod curvature;
mod domain;
mod linear;
mod step;
mod verify;

mod covariance;
pub(super) use covariance::check_covariance;

mod faces;
pub(super) use faces::check_faces;

mod solve;
pub(super) use solve::check_solve;

pub(super) use support::check_support;

mod grid;
pub(super) use grid::check_grid;

pub(super) use grid::{boundary, check_reference, masked, strip};

pub(super) use grid::report::check_report;

mod coverage;
pub(super) use coverage::{check_coverage, study};
mod rank_tests;

mod influence;

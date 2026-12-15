use super::solve::Stop;
use super::*;

pub(super) struct Roster {
    pub(super) included: Vec<usize>,
    pub(super) excluded: Vec<(usize, String)>,
}

impl Roster {
    pub(super) fn new(pixels: &[Option<CountsData>], cfg: &CountsConfig) -> Result<Self, Stop> {
        let mut included = Vec::new();
        let mut excluded = Vec::new();
        let mut first: Option<&CountsData> = None;
        for (i, pixel) in pixels.iter().enumerate() {
            let Some(data) = pixel else {
                excluded.push((i, "Masked pixel".into()));
                continue;
            };
            let fail = |error: CountsError| Stop {
                pixel: Some(i),
                excluded: excluded.clone(),
                ..error.into()
            };
            data.validate().map_err(fail)?;
            let present = |values: &[u64]| {
                values
                    .iter()
                    .enumerate()
                    .any(|(j, &v)| data.included(j) && v > 0)
            };
            let template = data
                .background
                .iter()
                .zip(cfg.background_scales)
                .any(|(arm, p)| {
                    p.free()
                        && arm.as_ref().is_some_and(|a| {
                            a.iter()
                                .enumerate()
                                .any(|(j, &v)| data.included(j) && v > 0.)
                        })
                });
            if !(present(&data.open) || present(&data.sample) || template) {
                excluded.push((i, CountsError::NoCounts.to_string()));
                continue;
            }
            let base = *first.get_or_insert(data);
            if data.bin_edges_us != base.bin_edges_us
                || data.exposure_ratio != base.exposure_ratio
                || data.background.each_ref().map(Option::is_some)
                    != base.background.each_ref().map(Option::is_some)
            {
                return Err(fail(CountsError::InvalidInput(
                    "Map pixels need common edges, exposures and detector template roles.",
                )));
            }
            included.push(i);
        }
        if included.is_empty() {
            return Err(Stop {
                excluded,
                ..CountsError::NoCounts.into()
            });
        }
        Ok(Self { included, excluded })
    }

    pub(super) fn pool(
        &self,
        pixels: &[Option<CountsData>],
        cfg: &CountsConfig,
    ) -> Result<(CountsData, CountsConfig), CountsError> {
        let mut union = pixels[self.included[0]].as_ref().unwrap().clone();
        let n = union.open.len();
        let mut open = vec![0.; n];
        let mut count = vec![0_usize; n];
        for &p in &self.included {
            let d = pixels[p].as_ref().unwrap();
            for i in 0..n {
                if d.included(i) {
                    open[i] += d.open[i] as f64;
                    count[i] += 1;
                }
            }
        }
        for (v, &k) in open.iter_mut().zip(&count) {
            if k > 0 {
                *v /= k as f64;
            }
        }
        union.excluded = Some(count.iter().map(|&k| k == 0).collect());
        for s in union.background.iter_mut().flatten() {
            *s = vec![0.; n].into();
        }
        let mut c = cfg.with_rates(&union)?;
        if !cfg.uniform_flux && cfg.incident_flux.is_none() {
            c.incident_flux = Some(crate::profile::rates(&union.bin_edges_us, &open, |i| {
                union.included(i)
            }));
        }
        Ok((union, c))
    }
}

pub(crate) fn check_support(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    let mut other = data.clone();
    data.excluded = Some([false, true, false].into());
    other.excluded = Some([true, false, false].into());
    data.open[1] = 900;
    let pixels = [Some(data), Some(other.clone())];
    let r = Roster::new(&pixels, &cfg).unwrap();
    let (_, pooled) = r.pool(&pixels, &cfg).unwrap();
    assert_eq!(
        &*pooled.incident_flux.unwrap(),
        &[(100.5, 100.), (101.5, 100.), (102.5, 100.)]
    );
    cfg.groups[0].density = Parameter::fixed(0.1);
    cfg.normalization[0] = Parameter {
        initial: 1.,
        lower: 0.5,
        upper: 1.5,
    };
    other.open.fill(0);
    let r = Roster::new(&[Some(other.clone())], &cfg).unwrap();
    assert_eq!(r.included, [0]);
    other.sample.fill(0);
    other.background[0] = Some([3.; 3].into());
    assert!(Roster::new(&[Some(other.clone())], &cfg).is_err());
    cfg.background_scales[0] = Parameter {
        initial: 1.,
        lower: 0.1,
        upper: 2.,
    };
    let r = Roster::new(&[Some(other.clone())], &cfg).unwrap();
    assert_eq!(r.included, [0]);
    cfg.uniform_flux = true;
    let model = crate::model::CountsModel::new(&other, &cal, &cfg).unwrap();
    let t = super::score::Terms::counts(&model, &model.fit_start()).unwrap();
    assert_eq!(t.score[model.detector_start()], -6.);
}

use super::*;

pub(crate) fn moderator_columns(
    data: &CountsData,
    config: &CountsConfig,
    reference: &Reference,
    level: usize,
    columns: bool,
) -> (Vec<Vec<f64>>, [[Vec<f64>; 2]; 3]) {
    let plans = group_plans(config).unwrap();
    let sources = Prepared::sources_at(&plans, reference.temperature_k, level).unwrap();
    let mut geometry = reference.geometry();
    geometry[6].upper = geometry[6].upper.powi(2);
    let mut point: Vec<_> = geometry.iter().map(|x| x.initial).collect();
    point[6] = point[6].powi(2);
    let model = CalibrationModel {
        level,
        workers: 3,
        data,
        config,
        reference,
        geometry,
        plans,
        sources,
        cache: Default::default(),
        layout: Default::default(),
        parameter_names: &[],
    };
    let base = model.prepare(&point).unwrap();
    point.extend(base.fit_start());
    assert!(Arc::ptr_eq(
        model.layout.get().unwrap(),
        model.clone().layout.get().unwrap()
    ));
    let jac = if columns {
        model.derivatives(&point).unwrap()
    } else {
        vec![]
    };
    let pairs = [3, 2, 4].map(|j| {
        [-1e-5, 1e-5].map(|h| {
            let mut probe = point.clone();
            if j == 4 {
                probe[6] = (point[6].sqrt() + h).powi(2);
            } else {
                probe[j + 2] += h;
            }
            let cal = reference.calibration(&probe).unwrap();
            let prepared = Prepared::with_stencil(
                data,
                &cal,
                config,
                level,
                Some(&model.plans),
                Some(&model.sources),
                Some(&base.prepared),
            )
            .unwrap();
            let rebuilt = CountsModel::for_region(data, config, Arc::new(prepared)).unwrap();
            rebuilt.expected(&probe[8..]).unwrap()
        })
    });
    (jac, pairs)
}

use egui::{Color32, Pos2, Rect, Shape, Stroke, Ui};
use egui_plot::{
    ClosestElem, LineStyle, PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotTransform,
};
use std::ops::RangeInclusive;

/// Clip strokes at draw time while keeping the whole item for bounds and hover.
pub(crate) struct Pattern<T>(pub T, pub LineStyle);

impl<T: PlotItem> PlotItem for Pattern<T> {
    fn shapes(&self, ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        if self.1 == LineStyle::Solid {
            return self.0.shapes(ui, transform, shapes);
        }
        let frame = transform.frame().intersect(ui.clip_rect()).expand(4.);
        if !frame.is_positive() {
            return;
        }
        let mut solid = Vec::new();
        self.0.shapes(ui, transform, &mut solid);
        for shape in solid {
            let Shape::Path(path) = shape else {
                shapes.push(shape);
                continue;
            };
            let stroke = Stroke::new(path.stroke.width, self.color());
            visible(&path.points, frame, |points| match self.1 {
                LineStyle::Dashed { length } => Shape::dashed_line_many(
                    points,
                    stroke,
                    length,
                    length * ((5_f32.sqrt() - 1.) / 2.),
                    shapes,
                ),
                LineStyle::Dotted { spacing } => {
                    let radius = if self.highlighted() {
                        stroke.width / 2_f32.sqrt()
                    } else {
                        stroke.width
                    };
                    shapes.extend(Shape::dotted_line(points, stroke.color, spacing, radius));
                }
                LineStyle::Solid => unreachable!(),
            });
        }
    }

    fn initialize(&mut self, range: RangeInclusive<f64>) {
        self.0.initialize(range)
    }
    fn color(&self) -> Color32 {
        self.0.color()
    }
    fn geometry(&self) -> PlotGeometry<'_> {
        self.0.geometry()
    }
    fn bounds(&self) -> PlotBounds {
        self.0.bounds()
    }
    fn base(&self) -> &PlotItemBase {
        self.0.base()
    }
    fn base_mut(&mut self) -> &mut PlotItemBase {
        self.0.base_mut()
    }
    fn find_closest(&self, point: Pos2, transform: &PlotTransform) -> Option<ClosestElem> {
        self.0.find_closest(point, transform)
    }
}

/// Split visible runs before a dash increment can round back to the same f32 position.
fn visible(points: &[Pos2], frame: Rect, mut draw: impl FnMut(&[Pos2])) {
    let mut run = Vec::new();
    for pair in points.windows(2) {
        if let Some([a, b]) = clip(pair[0], pair[1], frame) {
            if run.is_empty() {
                run.push(a);
            }
            run.push(b);
        }
        if !frame.contains(pair[1]) && !run.is_empty() {
            draw(&run);
            run.clear();
        }
    }
    if !run.is_empty() {
        draw(&run);
    }
}

// Interpolate in double precision: the two endpoints can lie billions of points apart.
fn clip(mut a: Pos2, mut b: Pos2, frame: Rect) -> Option<[Pos2; 2]> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    for i in 0..2 {
        let j = 1 - i;
        let opposite = [b, a];
        for (p, q) in [&mut a, &mut b].into_iter().zip(opposite) {
            let edge = p[i].clamp(frame.min[i], frame.max[i]);
            if p[i] != edge {
                if (p[i] < edge && q[i] < edge) || (p[i] > edge && q[i] > edge) {
                    return None;
                }
                let t = (edge as f64 - q[i] as f64) / (p[i] as f64 - q[i] as f64);
                p[j] = (q[j] as f64 + t * (p[j] as f64 - q[j] as f64)) as f32;
                p[i] = edge;
            }
        }
    }
    Some([a, b])
}

#[cfg(test)]
pub(crate) fn check_patterns() {
    use egui::pos2;
    let frame = Rect::from_min_max(Pos2::ZERO, pos2(1030., 400.));
    // A modest overshoot also checks the complete drawing path without risking a runaway loop.
    let _ = egui::Context::default().run_ui(Default::default(), |ui| {
        let t = PlotTransform::new(frame, PlotBounds::new_symmetrical(1.), false);
        for series in [super::q::Series::Beam, super::q::Series::Unknown("test")] {
            let lines = super::build_fit_lines(Color32::WHITE, &[-10., 10.], &[0.; 2], 1., series);
            let mut shapes = vec![];
            lines[0].shapes(ui, &t, &mut shapes);
            assert!((70..360).contains(&shapes.len()), "{}", shapes.len());
        }
    });
    // Intercept the runs before tessellation. Even an unclipped path must fail safely.
    for (lo, hi) in [
        (7_f64, 200_f64),
        (7., 1.),
        (7., 10.),
        (7., 100.),
        (7., 2.),
        (7., 20.),
        (120., 600.), // time in microseconds
        (8., 8.000001),
    ] {
        let bounds = PlotBounds::from_min_max([lo.min(hi), 0.], [lo.max(hi), 1.]);
        let t = PlotTransform::new(frame, bounds, false);
        let points = [31_500_000., 13_900_000., 0.]
            .map(|x| t.position_from_point(&egui_plot::PlotPoint::new(x, 0.5)));
        let mut runs = vec![];
        visible(&points, frame, |run| runs.push(run.to_vec()));
        assert_eq!(runs, [vec![frame.right_center(), frame.left_center()]]);
    }
    assert_eq!(
        clip(pos2(-10., 0.), pos2(10., 20.), frame),
        Some([pos2(0., 10.), pos2(10., 20.)])
    );
    let mut runs = vec![];
    visible(
        &[
            pos2(10., 200.),
            pos2(10., -1e10),
            pos2(50., -1e10),
            pos2(50., 1e10),
        ],
        frame,
        |run| runs.push(run.to_vec()),
    );
    assert_eq!(
        runs,
        [
            vec![pos2(10., 200.), pos2(10., 0.)],
            vec![pos2(50., 0.), pos2(50., 400.)]
        ]
    );
}

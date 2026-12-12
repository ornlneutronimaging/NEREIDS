use super::*;
fn linear(v: u8) -> f64 {
    let s = f64::from(v) / 255.;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}
pub(crate) fn contrast() {
    use crate::quantity::Series::*;
    let patterns = [
        Beam,
        Threshold,
        Bin,
        Zero,
        Minimum,
        Maximum,
        Fit,
        Unknown(""),
    ]
    .map(|s| s.style());
    for i in 0..7 {
        let style = Isotope("", i).style();
        assert!(!patterns.contains(&style));
        assert!((0..i).all(|j| style != Isotope("", j).style()));
    }
    fn luminance(c: Color32) -> f64 {
        0.2126 * linear(c.r()) + 0.7152 * linear(c.g()) + 0.0722 * linear(c.b())
    }
    fn ratio(a: Color32, b: Color32) -> f64 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }
    for dark in [false, true] {
        for contrast in [false, true] {
            let c = ThemeColors::palette(dark, contrast);
            let surfaces = [c.bg, c.bg2, c.bg3];
            let check = |name: &str, ink: Color32, on: &[Color32], floor: f64| {
                let min = on
                    .iter()
                    .map(|b| ratio(ink, *b))
                    .fold(f64::INFINITY, f64::min);
                eprintln!("contrast dark={dark} increased={contrast} {name} {min:.3}");
                assert!(min >= floor, "{name} {min}");
            };
            for (name, ink) in [
                ("Primary", c.fg),
                ("Secondary", c.fg2),
                ("Accent", c.accent),
                ("Success", c.success),
                ("Warning", c.warning),
                ("Error", c.error),
                ("Fit", c.fit),
                ("Measured", c.measured),
                ("Beam", c.beam),
                ("Bin", c.time_bin),
            ] {
                check(name, ink, &surfaces, 4.5);
            }
            for ink in c.series {
                check("Series", ink, &surfaces, 3.);
            }
            check("Border", c.border, &surfaces, 3.);
            check("Focus", c.accent, &surfaces, 3.);
            check("Action", c.on_accent, &[c.accent], 4.5);
            use crate::state::Colormap::*;
            let mut weakest = f64::INFINITY;
            let scales = [Viridis, Inferno, Plasma, Grayscale]
                .into_iter()
                .flat_map(|map| {
                    (0..=255).map(move |i| colormap::apply_colormap(map, i as f64 / 255.))
                });
            use colormap::{FAILED, FITTED, MASKED, UNFITTED};
            for rgb in scales.chain([FITTED, FAILED, MASKED, UNFITTED]) {
                let best = OVERLAY
                    .map(|ink| ratio(ink, map_color(rgb)))
                    .into_iter()
                    .fold(0., f64::max);
                weakest = weakest.min(best);
                assert!(best >= 3.);
            }
            eprintln!("overlay min {weakest:.3}");
            separation(c);
        }
    }
}

// Machado et al. (2009), full severity, linear sRGB.
fn separation(c: ThemeColors) {
    assert!((delta_e([50., 2.6772, -79.7751], [50., 0., -82.7485]) - 2.0425).abs() < 0.00005);
    let matrices = [
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.01182, 0.04294, 0.968881],
        ],
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.3039],
        ],
    ];
    let mut inks = c.series.to_vec();
    inks.extend([c.fit, c.measured, c.beam, c.time_bin]);
    for matrix in matrices {
        let mut minimum = f64::INFINITY;
        let mut isotope_min = f64::INFINITY;
        for (i, &a) in inks.iter().enumerate() {
            for &b in &inks[..i] {
                let difference = lab(a, matrix)
                    .into_iter()
                    .zip(lab(b, matrix))
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(difference >= 9., "{a:?} vs {b:?}: {difference}");
                minimum = minimum.min(difference);
                if i < c.series.len() {
                    let de = delta_e(lab(a, matrix), lab(b, matrix));
                    assert!(de >= 8., "{a:?} vs {b:?}: {de}");
                    isotope_min = isotope_min.min(de);
                }
            }
        }
        eprintln!("minimum delta E76 {minimum:.3}, isotope delta E00 {isotope_min:.3}");
    }
}

fn lab(c: Color32, matrix: [[f64; 3]; 3]) -> [f64; 3] {
    let [r, g, b] = matrix
        .map(|[x, y, z]| (x * linear(c.r()) + y * linear(c.g()) + z * linear(c.b())).clamp(0., 1.));
    let [x, y, z] = [
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.072175 * b,
        (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883,
    ]
    .map(|n| {
        let d = 6_f64 / 29.;
        if n > d.powi(3) {
            n.cbrt()
        } else {
            n / (3. * d * d) + 4. / 29.
        }
    });
    [116. * y - 16., 500. * (x - y), 200. * (y - z)]
}

// Sharma, Wu and Dalal (2005), CIEDE2000 equations 2–22 with unit parametric factors.
fn delta_e([l1, a1, b1]: [f64; 3], [l2, a2, b2]: [f64; 3]) -> f64 {
    let weight = |c: f64| (c.powi(7) / (c.powi(7) + 25_f64.powi(7))).sqrt();
    let scale = 1.5 - 0.5 * weight((a1.hypot(b1) + a2.hypot(b2)) / 2.);
    let polar = |a: f64, b: f64| {
        (
            (a * scale).hypot(b),
            b.atan2(a * scale).to_degrees().rem_euclid(360.),
        )
    };
    let (c1, h1) = polar(a1, b1);
    let (c2, h2) = polar(a2, b2);
    let diff = h2 - h1;
    let sum = h1 + h2;
    let (dh, h) = if c1 * c2 == 0. {
        (0., sum)
    } else if diff.abs() <= 180. {
        (diff, sum / 2.)
    } else {
        (
            diff - 360. * diff.signum(),
            (sum / 2. + 180.).rem_euclid(360.),
        )
    };
    let c = (c1 + c2) / 2.;
    let l = ((l1 + l2) / 2. - 50.).powi(2);
    let cos = |d: f64| d.to_radians().cos();
    let t = 1. - 0.17 * cos(h - 30.) + 0.24 * cos(2. * h) + 0.32 * cos(3. * h + 6.)
        - 0.20 * cos(4. * h - 63.);
    let rotation = 60. * (-((h - 275.) / 25.).powi(2)).exp();
    let rt = -2. * weight(c) * rotation.to_radians().sin();
    let dl = (l2 - l1) / (1. + 0.015 * l / (20. + l).sqrt());
    let dc = (c2 - c1) / (1. + 0.045 * c);
    let hue = 2. * (c1 * c2).sqrt() * (dh / 2.).to_radians().sin() / (1. + 0.015 * c * t);
    (dl * dl + dc * dc + hue * hue + rt * dc * hue).sqrt()
}

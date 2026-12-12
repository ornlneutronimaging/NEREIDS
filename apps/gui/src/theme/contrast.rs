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
                check("Series", ink, &surfaces, 4.5);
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
    let matrices = [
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
            }
        }
        eprintln!("minimum delta E76 {minimum:.3}");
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

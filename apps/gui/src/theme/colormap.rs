use crate::state::Colormap;

/// Dispatch to the appropriate colormap function.
pub(crate) fn apply_colormap(colormap: Colormap, t: f64) -> (u8, u8, u8) {
    match colormap {
        Colormap::Viridis => viridis(t),
        Colormap::Inferno => inferno(t),
        Colormap::Plasma => plasma(t),
        Colormap::Grayscale => grayscale(t),
    }
}

fn interpolate(t: f64, colors: [[u8; 3]; 5]) -> (u8, u8, u8) {
    let i = if t < 0.25 {
        0
    } else if t < 0.5 {
        1
    } else if t < 0.75 {
        2
    } else {
        3
    };
    let s = (t - i as f64 * 0.25) / 0.25;
    let channel = |c: usize| {
        let a = f64::from(colors[i][c]);
        let b = f64::from(colors[i + 1][c]);
        (a + s * (b - a)).clamp(0., 255.) as u8
    };
    (channel(0), channel(1), channel(2))
}

/// 4-segment linear approximation of the viridis colormap.
pub(crate) fn viridis(t: f64) -> (u8, u8, u8) {
    interpolate(
        t,
        [
            [68, 1, 84],
            [49, 54, 149],
            [33, 145, 140],
            [143, 215, 68],
            [253, 231, 37],
        ],
    )
}

/// Interpolate inferno colors at quarter-interval control points.
pub(crate) fn inferno(t: f64) -> (u8, u8, u8) {
    interpolate(
        t,
        [
            [0, 0, 4],
            [87, 16, 110],
            [188, 55, 84],
            [249, 142, 9],
            [252, 255, 164],
        ],
    )
}

/// Interpolate plasma colors at quarter-interval control points.
pub(crate) fn plasma(t: f64) -> (u8, u8, u8) {
    interpolate(
        t,
        [
            [13, 8, 135],
            [126, 3, 168],
            [203, 71, 119],
            [248, 149, 40],
            [240, 249, 33],
        ],
    )
}

/// Linear grayscale colormap (black to white).
pub(crate) fn grayscale(t: f64) -> (u8, u8, u8) {
    let v = (t.clamp(0.0, 1.0) * 255.0) as u8;
    (v, v, v)
}

pub(crate) const FITTED: (u8, u8, u8) = (48, 164, 121);
pub(crate) const MASKED: (u8, u8, u8) = (146, 146, 146);
pub(crate) const FAILED: (u8, u8, u8) = (237, 79, 58);
pub(crate) const UNFITTED: (u8, u8, u8) = (232, 232, 232);

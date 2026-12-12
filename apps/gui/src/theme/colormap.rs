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

/// 4-segment linear approximation of the viridis colormap.
pub(crate) fn viridis(t: f64) -> (u8, u8, u8) {
    let (r, g, b) = if t < 0.25 {
        let s = t / 0.25;
        (
            68.0 + s * (49.0 - 68.0),
            1.0 + s * (54.0 - 1.0),
            84.0 + s * (149.0 - 84.0),
        )
    } else if t < 0.5 {
        let s = (t - 0.25) / 0.25;
        (
            49.0 + s * (33.0 - 49.0),
            54.0 + s * (145.0 - 54.0),
            149.0 + s * (140.0 - 149.0),
        )
    } else if t < 0.75 {
        let s = (t - 0.5) / 0.25;
        (
            33.0 + s * (143.0 - 33.0),
            145.0 + s * (215.0 - 145.0),
            140.0 + s * (68.0 - 140.0),
        )
    } else {
        let s = (t - 0.75) / 0.25;
        (
            143.0 + s * (253.0 - 143.0),
            215.0 + s * (231.0 - 215.0),
            68.0 + s * (37.0 - 68.0),
        )
    };

    (
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    )
}

/// Interpolate inferno colors at quarter-interval control points.
pub(crate) fn inferno(t: f64) -> (u8, u8, u8) {
    let (r, g, b) = if t < 0.25 {
        let s = t / 0.25;
        (
            0.0 + s * (87.0 - 0.0),
            0.0 + s * (16.0 - 0.0),
            4.0 + s * (110.0 - 4.0),
        )
    } else if t < 0.5 {
        let s = (t - 0.25) / 0.25;
        (
            87.0 + s * (188.0 - 87.0),
            16.0 + s * (55.0 - 16.0),
            110.0 + s * (84.0 - 110.0),
        )
    } else if t < 0.75 {
        let s = (t - 0.5) / 0.25;
        (
            188.0 + s * (249.0 - 188.0),
            55.0 + s * (142.0 - 55.0),
            84.0 + s * (9.0 - 84.0),
        )
    } else {
        let s = (t - 0.75) / 0.25;
        (
            249.0 + s * (252.0 - 249.0),
            142.0 + s * (255.0 - 142.0),
            9.0 + s * (164.0 - 9.0),
        )
    };

    (
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
    )
}

/// Interpolate plasma colors at quarter-interval control points.
pub(crate) fn plasma(t: f64) -> (u8, u8, u8) {
    let (r, g, b) = if t < 0.25 {
        let s = t / 0.25;
        (
            13.0 + s * (126.0 - 13.0),
            8.0 + s * (3.0 - 8.0),
            135.0 + s * (168.0 - 135.0),
        )
    } else if t < 0.5 {
        let s = (t - 0.25) / 0.25;
        (
            126.0 + s * (203.0 - 126.0),
            3.0 + s * (71.0 - 3.0),
            168.0 + s * (119.0 - 168.0),
        )
    } else if t < 0.75 {
        let s = (t - 0.5) / 0.25;
        (
            203.0 + s * (248.0 - 203.0),
            71.0 + s * (149.0 - 71.0),
            119.0 + s * (40.0 - 119.0),
        )
    } else {
        let s = (t - 0.75) / 0.25;
        (
            248.0 + s * (240.0 - 248.0),
            149.0 + s * (249.0 - 149.0),
            40.0 + s * (33.0 - 40.0),
        )
    };

    (
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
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

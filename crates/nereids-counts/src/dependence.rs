#[derive(Default)]
pub(crate) struct Window {
    previous: [Option<f64>; 2],
    squares: f64,
    information: f64,
    concentration: f64,
    pub(crate) bins: usize,
    pub(crate) observations: usize,
    pub(crate) pairs: [usize; 2],
    pub(crate) imbalance: f64,
    pub(crate) products: [f64; 2],
    invalid: bool,
}

impl Window {
    pub(crate) fn push(&mut self, pixels: usize, influence: f64, information: f64) {
        let h = if pixels == 0 {
            None
        } else {
            self.invalid |= !influence.is_finite() || !information.is_finite() || information < 0.;
            self.bins += 1;
            self.observations += pixels;
            self.imbalance += influence;
            self.information += information;
            self.concentration = self.concentration.hypot(information);
            for (k, v) in self.previous.iter().enumerate() {
                if let Some(u) = v {
                    self.pairs[k] += 1;
                    self.products[k] += u * influence;
                }
            }
            Some(influence)
        };
        let sum = h.unwrap_or_default() + self.previous.iter().flatten().sum::<f64>();
        self.squares += sum * sum;
        self.previous = [h, self.previous[0]];
    }

    pub(crate) fn factor(&self, q: usize) -> Option<f64> {
        let (b, n) = (self.bins, self.observations);
        (b > 1 && n > q).then(|| b as f64 / (b - 1) as f64 * (n - 1) as f64 / (n - q) as f64)
    }

    pub(crate) fn effective(&self) -> Option<f64> {
        let b = (self.information / self.concentration).powi(2);
        (!self.invalid && b.is_finite() && b > 0.).then_some(b)
    }

    pub(crate) fn error(&self, q: usize) -> Result<f64, &'static str> {
        if self.bins < 2 {
            return Err("Fewer than two included time bins.");
        }
        let factor = self
            .factor(q)
            .ok_or("Too few pixel-bin pairs for the fitted terms.")?;
        if self.pairs[0] == 0 {
            return Err("No adjacent included pairs.");
        }
        if self.pairs[1] == 0 {
            return Err("No included pairs two bins apart.");
        }
        if self.effective().is_none() {
            return Err("No finite positive target information.");
        }
        // The last two windows end beyond the final time position.
        let [a, b] = self.previous.map(Option::unwrap_or_default);
        let variance = factor * (self.squares + (a + b).powi(2) + a * a) / 3.;
        if !variance.is_finite() || variance <= 0. {
            return Err("No finite positive score variance.");
        }
        Ok(variance.sqrt())
    }
}

#[cfg(test)]
pub(crate) fn check() {
    let h = [2., -1., 0., 4., -3., 2.];
    let weights = [1., 2. / 3., 1. / 3.];
    let mut dense = 0.;
    for (i, x) in h.iter().enumerate() {
        for (j, y) in h.iter().enumerate() {
            dense += x * y * weights.get(i.abs_diff(j)).unwrap_or(&0.);
        }
    }
    for reverse in [true, false] {
        let mut w = Window::default();
        for i in 0..h.len() {
            let j = if reverse { h.len() - 1 - i } else { i };
            w.push(usize::from(j != 2), h[j], f64::from(j == 3));
        }
        assert_eq!((w.bins, w.observations, w.pairs), (5, 5, [3, 2]));
        assert_eq!(w.imbalance, 4.);
        assert_eq!(w.products, [-20., 4.]);
        assert_eq!(w.effective(), Some(1.));
        assert!((w.error(2).unwrap().powi(2) - dense * 5. / 3.).abs() < 1e-13);
        assert!(w.error(5).is_err());
    }
    let mut w = Window::default();
    assert!(w.error(0).is_err());
    for (i, n) in [2, 1, 3].into_iter().enumerate() {
        w.push(n, 0., 1.);
        assert!(w.error(i).is_err());
    }
    assert!((w.effective().unwrap() - 3.).abs() < 1e-14);
    assert_eq!(w.factor(2), Some(1.875));
    let mut bad = Window::default();
    for _ in 0..3 {
        bad.push(1, 1., 0.);
    }
    assert!(bad.error(1).is_err());
    bad.push(1, f64::NAN, 1.);
    assert!(bad.error(1).is_err());
    let mut alternating = Window::default();
    for n in [1, 0, 1, 0, 1] {
        alternating.push(n, 1., 1.);
    }
    assert_eq!(alternating.pairs, [0, 2]);
    assert_eq!(alternating.error(1), Err("No adjacent included pairs."));
    let mut gap = Window::default();
    for n in [1, 1, 0, 0, 1] {
        gap.push(n, 1., 1.);
    }
    assert!(gap.error(1).is_err());
}

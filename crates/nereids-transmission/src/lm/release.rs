use super::*;

impl Linearization {
    pub(super) fn releases(
        &self,
        free: &[usize],
        bounds: &[ActiveBound],
    ) -> Vec<(usize, Option<Vec<Vec<f64>>>)> {
        if free.is_empty() {
            return Vec::new();
        }
        bounds
            .iter()
            .enumerate()
            .filter_map(|(j, b)| {
                if self.scales[j] == 0. || !matches!(b, ActiveBound::Lower | ActiveBound::Upper) {
                    return None;
                }
                let mut cols = free.to_vec();
                cols.push(j);
                Some((j, self.covariance(&cols).ok()))
            })
            .collect()
    }
}

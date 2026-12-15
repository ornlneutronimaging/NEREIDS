use super::{Resolution, ResolutionError};
use nereids_core::records::TableExtension;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default)]
pub struct KernelCoverage(Option<Arc<Mutex<Vec<TableExtension>>>>);

impl KernelCoverage {
    pub fn nearest() -> Self {
        Self(Some(Arc::default()))
    }

    pub fn allows_nearest(&self) -> bool {
        self.0.is_some()
    }

    pub fn extensions(&self) -> Vec<TableExtension> {
        self.0
            .as_ref()
            .map(|v| v.lock().unwrap().clone())
            .unwrap_or_default()
    }

    pub(super) fn check(
        &self,
        table: &str,
        refs: &[f64],
        low: f64,
        high: f64,
    ) -> Result<(), ResolutionError> {
        let (a, b) = (refs[0], refs[refs.len() - 1]);
        if low >= a && high <= b {
            return Ok(());
        }
        let Some(record) = &self.0 else {
            let choice = if table == "moderator grid" {
                "Use nearest pulse outside the grid"
            } else {
                "Use nearest kernel outside the table"
            };
            return Err(ResolutionError::Coverage(format!(
                "The {table} covers {a} to {b} eV. Cover {low} to {high} eV or select “{choice}” (extend_response_nearest)."
            )));
        };
        let mut spans = record.lock().unwrap();
        for (start, end) in [(low, a), (b, high)] {
            if start >= end {
                continue;
            }
            if let Some(s) = spans.iter_mut().find(|s| s.start == start || s.end == end) {
                s.start = s.start.min(start);
                s.end = s.end.max(end);
            } else {
                spans.push(TableExtension {
                    table: table.into(),
                    start,
                    end,
                    unit: "eV".into(),
                });
            }
        }
        spans.sort_by(|x, y| x.start.total_cmp(&y.start));
        Ok(())
    }
}

impl Resolution {
    pub fn coverage(&self) -> Option<&KernelCoverage> {
        match self {
            Self::Tabulated(t) => Some(&t.coverage),
            Self::IkedaCarpenter(t) => Some(&t.coverage),
            _ => None,
        }
    }

    pub fn set_coverage(&mut self, policy: KernelCoverage) {
        match self {
            Self::Tabulated(t) => Arc::make_mut(t).coverage = policy,
            Self::IkedaCarpenter(t) => Arc::make_mut(t).coverage = policy,
            Self::Gaussian(_) => {}
        }
    }

    pub(super) fn check_range(&self, low: f64, high: f64) -> Result<(), ResolutionError> {
        match self {
            Self::Tabulated(t) => {
                t.coverage
                    .check("tabulated response", t.ref_energies(), low, high)
            }
            Self::IkedaCarpenter(t) => t.check_range(low, high),
            _ => Ok(()),
        }
    }

    pub(super) fn check_detector(
        &self,
        q: &super::DetectorQuadrature,
        scale: nereids_core::units::EnergyScale,
    ) -> Result<(), ResolutionError> {
        if self.coverage().is_some() {
            let mut used = q
                .grid
                .nodes()
                .iter()
                .enumerate()
                .filter_map(|(i, &t)| q.first_receiving_bin(i).map(|_| scale.energy_ev(t)));
            if let Some(high) = used.next() {
                self.check_range(used.next_back().unwrap_or(high), high)?;
            }
        }
        Ok(())
    }
}

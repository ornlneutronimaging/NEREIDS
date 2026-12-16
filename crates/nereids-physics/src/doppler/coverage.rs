use super::{CrossSectionError, CrossSectionPlan};

/// Common upper limit of sample evaluations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluationEnd {
    pub(crate) isotope: nereids_core::types::Isotope,
    pub(crate) end_ev: f64,
}

impl EvaluationEnd {
    /// Find the highest energy in eV covered by every member.
    pub fn common<'a, 'b: 'a>(
        plans: impl Iterator<Item = &'a CrossSectionPlan<'b>>,
    ) -> Result<Option<Self>, CrossSectionError> {
        let mut end: Option<Self> = None;
        for plan in plans {
            if plan.end_ev == 0. {
                return Err(CrossSectionError::InvalidData(
                    "no usable upper evaluation range",
                ));
            }
            if end.is_none_or(|e| plan.end_ev < e.end_ev) {
                end = Some(Self {
                    isotope: plan.material.isotope,
                    end_ev: plan.end_ev,
                });
            }
        }
        Ok(end)
    }
}

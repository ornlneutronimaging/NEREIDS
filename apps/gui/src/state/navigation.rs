use super::*;

impl AppState {
    pub(crate) fn export_kind(&self) -> Option<ExportFormat> {
        (self.spatial_result.is_some()
            && (self.pixel_fit_result.is_none() || self.inspecting_map()))
        .then_some(self.export_format)
    }

    pub(crate) fn inspecting_map(&self) -> bool {
        self.guided_step == GuidedStep::Results
            && self.spatial_result.is_some()
            && (self.pixel_fit_result.is_none() || self.map_cursor.is_some())
    }

    pub(crate) fn display_pixel(&self) -> Option<(usize, usize)> {
        if self.inspecting_map() {
            self.map_cursor.or(self.selected_pixel)
        } else {
            self.selected_pixel
        }
    }

    pub(crate) fn has_results(&self) -> bool {
        self.pixel_fit_result.is_some() || self.spatial_result.is_some()
    }

    pub(crate) fn previous(&self) -> GuidedStep {
        let target = match self.guided_step {
            GuidedStep::ForwardModel | GuidedStep::Detectability => self.tool_origin,
            step => GuidedStep::STEPS[(step as usize).saturating_sub(1)],
        };
        GuidedStep::STEPS[..=target as usize]
            .iter()
            .rev()
            .copied()
            .find(|step| crate::guided::blocked(self, *step).is_none())
            .unwrap_or(GuidedStep::Landing)
    }

    pub(crate) fn nav_prev(&mut self) {
        self.guided_step = self.previous();
    }
}

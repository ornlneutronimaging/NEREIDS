#[derive(Clone, Default)]
pub(in crate::walkthrough) struct Layout {
    pub(super) title: Option<(egui::Rect, egui::Rect)>,
    pub(in crate::walkthrough) fields: Vec<(egui::Rect, egui::Rect)>,
    pub(super) cards: Vec<egui::Rect>,
    pub(super) plot: Option<egui::Rect>,
}

fn record(ctx: &egui::Context, apply: impl FnOnce(&mut Layout)) {
    ctx.data_mut(|d| apply(d.get_temp_mut_or_default(egui::Id::new("layout"))));
}

pub(crate) fn record_title(ctx: &egui::Context, label: egui::Rect, control: egui::Rect) {
    record(ctx, |m| {
        *m = Layout {
            title: Some((label, control)),
            ..Default::default()
        }
    });
}
pub(crate) fn record_field(ctx: &egui::Context, label: egui::Rect, control: egui::Rect) {
    record(ctx, |m| m.fields.push((label, control)));
}
pub(crate) fn record_card(ctx: &egui::Context, card: egui::Rect) {
    record(ctx, |m| m.cards.push(card));
}
pub(crate) fn record_plot(ctx: &egui::Context, rect: egui::Rect) {
    record(ctx, |m| m.plot = Some(rect));
}

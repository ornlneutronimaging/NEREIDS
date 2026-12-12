//! Periodic Table modal widget for interactive element/isotope selection.
//!
//! Renders a standard 18-column periodic table as a grid of colored buttons.
//! When an element is selected, its natural isotopes are shown as clickable
//! chips that add the isotope to the appropriate target list (Configure,
//! Forward Model, or Detectability).

use super::design;
use crate::quantity as q;
use crate::state::{
    AppState, DetectTraceEntry, EndfStatus, GroupMemberState, IsotopeEntry, IsotopeGroupEntry,
    PeriodicTableTarget,
};
use egui::{Color32, CornerRadius};
use nereids_core::types::Isotope;
use nereids_io::endf::{self as retrieval};

/// Atomic number, row and column, with separate lanthanide and actinide rows.
const ELEMENT_POSITIONS: [(u32, u32, u32); 118] = [
    (1, 0, 0),
    (2, 0, 17),
    (3, 1, 0),
    (4, 1, 1),
    (5, 1, 12),
    (6, 1, 13),
    (7, 1, 14),
    (8, 1, 15),
    (9, 1, 16),
    (10, 1, 17),
    (11, 2, 0),
    (12, 2, 1),
    (13, 2, 12),
    (14, 2, 13),
    (15, 2, 14),
    (16, 2, 15),
    (17, 2, 16),
    (18, 2, 17),
    (19, 3, 0),
    (20, 3, 1),
    (21, 3, 2),
    (22, 3, 3),
    (23, 3, 4),
    (24, 3, 5),
    (25, 3, 6),
    (26, 3, 7),
    (27, 3, 8),
    (28, 3, 9),
    (29, 3, 10),
    (30, 3, 11),
    (31, 3, 12),
    (32, 3, 13),
    (33, 3, 14),
    (34, 3, 15),
    (35, 3, 16),
    (36, 3, 17),
    (37, 4, 0),
    (38, 4, 1),
    (39, 4, 2),
    (40, 4, 3),
    (41, 4, 4),
    (42, 4, 5),
    (43, 4, 6),
    (44, 4, 7),
    (45, 4, 8),
    (46, 4, 9),
    (47, 4, 10),
    (48, 4, 11),
    (49, 4, 12),
    (50, 4, 13),
    (51, 4, 14),
    (52, 4, 15),
    (53, 4, 16),
    (54, 4, 17),
    (55, 5, 0),
    (56, 5, 1),
    (72, 5, 3),
    (73, 5, 4),
    (74, 5, 5),
    (75, 5, 6),
    (76, 5, 7),
    (77, 5, 8),
    (78, 5, 9),
    (79, 5, 10),
    (80, 5, 11),
    (81, 5, 12),
    (82, 5, 13),
    (83, 5, 14),
    (84, 5, 15),
    (85, 5, 16),
    (86, 5, 17),
    (87, 6, 0),
    (88, 6, 1),
    (104, 6, 3),
    (105, 6, 4),
    (106, 6, 5),
    (107, 6, 6),
    (108, 6, 7),
    (109, 6, 8),
    (110, 6, 9),
    (111, 6, 10),
    (112, 6, 11),
    (113, 6, 12),
    (114, 6, 13),
    (115, 6, 14),
    (116, 6, 15),
    (117, 6, 16),
    (118, 6, 17),
    (57, 8, 3),
    (58, 8, 4),
    (59, 8, 5),
    (60, 8, 6),
    (61, 8, 7),
    (62, 8, 8),
    (63, 8, 9),
    (64, 8, 10),
    (65, 8, 11),
    (66, 8, 12),
    (67, 8, 13),
    (68, 8, 14),
    (69, 8, 15),
    (70, 8, 16),
    (71, 8, 17),
    (89, 9, 3),
    (90, 9, 4),
    (91, 9, 5),
    (92, 9, 6),
    (93, 9, 7),
    (94, 9, 8),
    (95, 9, 9),
    (96, 9, 10),
    (97, 9, 11),
    (98, 9, 12),
    (99, 9, 13),
    (100, 9, 14),
    (101, 9, 15),
    (102, 9, 16),
    (103, 9, 17),
];

/// Look up which element is at a given (row, col), if any.
fn element_at(row: u32, col: u32) -> Option<u32> {
    ELEMENT_POSITIONS
        .iter()
        .find(|(_, r, c)| *r == row && *c == col)
        .map(|(z, _, _)| *z)
}

/// Render the periodic table as a modal window overlay.
///
/// Does nothing if `state.periodic_table_open` is `false`.
pub(crate) fn periodic_table_modal(ctx: &egui::Context, state: &mut AppState) {
    if !state.periodic_table_open {
        return;
    }

    egui::Window::new("Periodic Table")
        .collapsible(false)
        .resizable(true)
        .min_width(770.)
        .default_size([790., 550.])
        .max_size(ctx.content_rect().size() - egui::vec2(64., 96.))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let layer = ui.layer_id();
            ctx.memory_mut(|m| m.set_modal_layer(layer));
            table_contents(ui, state);
        });

    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        close_modal(state);
    }
}

fn table_contents(ui: &mut egui::Ui, state: &mut AppState) {
    let c = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let accent = c.accent;
    ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
    let background = ui.visuals().widgets.inactive.bg_fill;
    ui.visuals_mut().widgets.inactive.bg_fill = c.border;
    let _scroll = egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.visuals_mut().widgets.inactive.bg_fill = background;
            let prev_z = state.periodic_table_selected_z;
            let cell_size = egui::vec2(crate::theme::size(ui, 40.), crate::theme::size(ui, 28.));
            egui::Grid::new("pt_grid")
                .min_col_width(cell_size.x)
                .spacing([2.0, 2.0])
                .show(ui, |ui| {
                    for row in 0..=9 {
                        if row == 7 {
                            ui.allocate_space(egui::vec2(0.0, 6.0));
                            ui.end_row();
                            continue;
                        }

                        for col in 0..18 {
                            if let Some(z) = element_at(row, col) {
                                let sym = endf_mat::element_symbol(z).unwrap_or("??");
                                let bg = c.bg3;

                                let is_selected = state.periodic_table_selected_z == Some(z);
                                let btn = egui::Button::new(
                                    egui::RichText::new(sym)
                                        .size(crate::theme::size(ui, 10.0))
                                        .color(if is_selected { c.on_accent } else { c.fg }),
                                )
                                .min_size(cell_size)
                                .fill(if is_selected {
                                    accent
                                } else {
                                    bg
                                });

                                let cell = ui.add(btn.selected(is_selected));
                                ui.ctx().accesskit_node_builder(cell.id, |n| {
                                    n.set_selected(is_selected)
                                });
                                if cell.gained_focus() {
                                    cell.scroll_to_me(None);
                                }
                                if is_selected {
                                    let y = cell.rect.bottom() - 4.;
                                    ui.painter().hline(
                                        cell.rect.shrink(6.).x_range(),
                                        y,
                                        egui::Stroke::new(2_f32, c.on_accent),
                                    );
                                }
                                if cell.clicked() {
                                    state.periodic_table_selected_z = Some(z);
                                }
                            } else if row == 5 && col == 2 {
                                ui.label(
                                    egui::RichText::new("*")
                                        .size(crate::theme::size(ui, 10.0))
                                        .strong(),
                                );
                            } else if row == 6 && col == 2 {
                                ui.label(
                                    egui::RichText::new("**")
                                        .size(crate::theme::size(ui, 10.0))
                                        .strong(),
                                );
                            } else if row == 8 && col == 2 {
                                ui.label(
                                    egui::RichText::new("*")
                                        .size(crate::theme::size(ui, 10.0))
                                        .strong(),
                                );
                            } else if row == 9 && col == 2 {
                                ui.label(
                                    egui::RichText::new("**")
                                        .size(crate::theme::size(ui, 10.0))
                                        .strong(),
                                );
                            } else {
                                ui.allocate_space(cell_size);
                            }
                        }
                        ui.end_row();
                    }
                });

            if state.periodic_table_selected_z != prev_z {
                state.periodic_table_selected_isotopes.clear();
            }

            ui.add_space(8.0);
            ui.separator();

            if state.periodic_table_target == PeriodicTableTarget::ConfigureGroup {
                if let Some(z) = state.periodic_table_selected_z {
                    let name = endf_mat::element_name(z).unwrap_or("Unknown");
                    let sym = endf_mat::element_symbol(z).unwrap_or("??");
                    ui.label(
                        egui::RichText::new(format!("Z={z}  {sym} - {name}"))
                            .strong()
                            .size(crate::theme::size(ui, 14.0)),
                    );

                    let lib = state.endf_library;
                    let known_a: std::collections::HashSet<u32> =
                        retrieval::known_isotopes_for(z, lib).into_iter().collect();
                    let natural = nereids_core::types::Isotope::natural_isotopes(z);
                    let missing_a: Vec<u32> = natural
                        .iter()
                        .map(|(iso, _)| iso.a())
                        .filter(|a| !known_a.contains(a))
                        .collect();
                    let lib_label = super::design::library_name(lib);

                    if natural.is_empty() {
                        ui.label("No natural isotopes for this element.");
                    } else {
                        ui.label("Natural isotopes in group:");
                        let parts: Vec<String> = natural
                            .iter()
                            .map(|(iso, frac)| {
                                format!("{sym}-{} ({})", iso.a(), q::abundance(*frac))
                            })
                            .collect();
                        ui.label(parts.join(", "));

                        if !missing_a.is_empty() {
                            let missing_list: Vec<String> =
                                missing_a.iter().map(|a| format!("{sym}-{a}")).collect();
                            ui.add_space(2.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "⚠ {lib_label} is missing {}: {}. \
                                     Switch library or add isotopes individually.",
                                    if missing_a.len() == 1 {
                                        "1 natural isotope"
                                    } else {
                                        "natural isotopes"
                                    },
                                    missing_list.join(", "),
                                ))
                                .color(c.warning)
                                .size(crate::theme::size(ui, 11.0)),
                            );
                        }

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            design::field(ui, q::DENSITY.name, q::DENSITY.unit, "", |ui| {
                                ui.add(design::density_input(&mut state.periodic_table_density))
                            });
                            let fetching = state.is_fetching_endf;
                            ui.label(lib_label);
                            let already = state.isotope_groups.iter().any(|g| g.z == z);
                            let covered = missing_a.is_empty();
                            if crate::theme::control(
                                ui,
                                !fetching && !already && covered,
                                egui::Button::new(format!("Add {sym} Group")),
                            )
                            .clicked()
                            {
                                add_element_group(state, z);
                            }
                            if already {
                                ui.label(
                                    egui::RichText::new("(already added)")
                                        .size(crate::theme::size(ui, 10.0))
                                        .color(c.fg2),
                                );
                            } else if !covered {
                                ui.label(
                                    egui::RichText::new(format!("(not in {lib_label})"))
                                        .size(crate::theme::size(ui, 10.0))
                                        .color(c.fg2),
                                );
                            }
                        });
                    }
                } else {
                    ui.label("Click an element to add it as a natural isotope group.");
                }
            } else {
                let lib = state.endf_library;
                if let Some(z) = state.periodic_table_selected_z {
                    let name = endf_mat::element_name(z).unwrap_or("Unknown");
                    let sym = endf_mat::element_symbol(z).unwrap_or("??");
                    ui.label(
                        egui::RichText::new(format!("Z={z}  {sym} - {name}"))
                            .strong()
                            .size(crate::theme::size(ui, 14.0)),
                    );

                    let known_mass_numbers = retrieval::known_isotopes_for(z, lib);
                    let known_a: std::collections::HashSet<u32> =
                        known_mass_numbers.iter().copied().collect();
                    let natural: Vec<(Isotope, f64)> =
                        nereids_core::types::Isotope::natural_isotopes(z)
                            .into_iter()
                            .filter(|(iso, _)| known_a.contains(&iso.a()))
                            .collect();
                    let known: Vec<Isotope> = known_mass_numbers
                        .iter()
                        .filter_map(|&a| Isotope::new(z, a).ok())
                        .collect();

                    if natural.is_empty() && known.is_empty() {
                        ui.label("No ENDF evaluations available.");
                    } else {
                        if !natural.is_empty() {
                            ui.label("Natural isotopes:");
                            ui.horizontal_wrapped(|ui| {
                                for (iso, frac) in &natural {
                                    let a = iso.a();
                                    isotope_chip(ui, state, z, a, sym, Some(*frac), accent);
                                }
                            });
                        }

                        let natural_a: Vec<u32> = natural.iter().map(|(iso, _)| iso.a()).collect();
                        let extra: Vec<u32> = known
                            .iter()
                            .map(|iso| iso.a())
                            .filter(|a| !natural_a.contains(a))
                            .collect();

                        if !extra.is_empty() {
                            let label = if natural.is_empty() {
                                "ENDF evaluations:"
                            } else {
                                "Additional ENDF evaluations:"
                            };
                            ui.label(label);
                            ui.horizontal_wrapped(|ui| {
                                for a in &extra {
                                    isotope_chip(ui, state, z, *a, sym, None, accent);
                                }
                            });
                        }
                    }
                } else {
                    ui.label("Click an element to see its natural isotopes.");
                }

                ui.add_space(4.0);
                egui::CollapsingHeader::new("Custom Isotope (manual Z/A)")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            design::field(ui, "Z", "", "", |ui| {
                                ui.add(
                                    egui::DragValue::new(&mut state.periodic_table_custom_z)
                                        .range(crate::quantity::ATOMIC_NUMBER),
                                )
                            });
                            design::field(ui, "A", "", "", |ui| {
                                ui.add(
                                    egui::DragValue::new(&mut state.periodic_table_custom_a)
                                        .range(crate::quantity::MASS_NUMBER),
                                )
                            });
                        });
                        if state.periodic_table_custom_z > state.periodic_table_custom_a {
                            state.periodic_table_custom_a = state.periodic_table_custom_z;
                        }
                        let cz = state.periodic_table_custom_z;
                        let ca = state.periodic_table_custom_a;
                        let csym = endf_mat::element_symbol(cz).unwrap_or("??");
                        let has_eval = retrieval::has_endf_evaluation_for(cz, ca, lib);
                        let lib_label = super::design::library_name(lib);
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(format!("{csym}-{ca}")).strong());
                            if has_eval {
                                ui.label(
                                    egui::RichText::new(format!("{lib_label} eval available"))
                                        .color(c.success),
                                );
                            } else {
                                ui.label(
                                    egui::RichText::new(format!("No {lib_label} eval"))
                                        .color(c.warning),
                                );
                            }
                        });
                        let already = state.periodic_table_selected_isotopes.contains(&(cz, ca));
                        if crate::theme::control(
                            ui,
                            !already && has_eval,
                            egui::Button::new(format!("Add {csym}-{ca}")),
                        )
                        .clicked()
                        {
                            state.periodic_table_selected_isotopes.push((cz, ca));
                        }
                    });

                if !state.periodic_table_selected_isotopes.is_empty() {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let is_ppm =
                            state.periodic_table_target == PeriodicTableTarget::DetectTrace;
                        if is_ppm {
                            design::field(
                                ui,
                                q::CONCENTRATION.name,
                                q::CONCENTRATION.unit,
                                "",
                                |ui| {
                                    ui.add(q::concentration_input(
                                        &mut state.periodic_table_density,
                                    ))
                                },
                            );
                        } else {
                            design::field(ui, q::DENSITY.name, q::DENSITY.unit, "", |ui| {
                                ui.add(design::density_input(&mut state.periodic_table_density))
                            });
                        }
                        let fetching = match state.periodic_table_target {
                            PeriodicTableTarget::Configure
                            | PeriodicTableTarget::ConfigureGroup => state.is_fetching_endf,
                            PeriodicTableTarget::ForwardModel => state.is_fetching_fm_endf,
                            PeriodicTableTarget::DetectMatrix
                            | PeriodicTableTarget::DetectTrace => state.is_fetching_detect_endf,
                        };
                        ui.label(super::design::library_name(lib));
                        let n_sel = state.periodic_table_selected_isotopes.len();
                        ui.label(format!("{n_sel} selected"));
                        if crate::theme::control(ui, !fetching, egui::Button::new("Add selected"))
                            .clicked()
                        {
                            add_selected_isotopes(state);
                        }
                    });
                }
            }

            ui.add_space(8.0);

            ui.horizontal(|ui| {
                if ui.button("Close").clicked() {
                    close_modal(state);
                }
            });
        });
    #[cfg(test)]
    ui.ctx().data_mut(|d| {
        d.insert_temp(
            egui::Id::new("table viewport"),
            (
                _scroll.inner_rect,
                _scroll.content_size,
                _scroll.state.offset,
            ),
        )
    });
}

mod selection;
use selection::{add_element_group, add_selected_isotopes, close_modal};

/// Toggle the isotope selection and show its natural abundance when available.
fn isotope_chip(
    ui: &mut egui::Ui,
    state: &mut AppState,
    z: u32,
    a: u32,
    sym: &str,
    frac: Option<f64>,
    accent: Color32,
) {
    let pair = (z, a);
    let selected = state.periodic_table_selected_isotopes.contains(&pair);

    let label = match frac {
        Some(f) => format!("{sym}-{a} ({})", q::abundance(f)),
        None => format!("{sym}-{a}"),
    };

    let c = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let (bg, text_color) = if selected {
        (accent, c.on_accent)
    } else {
        (c.bg3, c.fg)
    };
    let label = if selected {
        format!("✓ {label}")
    } else {
        label
    };
    let btn = egui::Button::new(
        egui::RichText::new(label)
            .size(crate::theme::size(ui, 12.0))
            .color(text_color),
    )
    .fill(bg)
    .corner_radius(CornerRadius::same(12));

    let chip = ui.add(btn.selected(selected));
    ui.ctx().accesskit_node_builder(chip.id, |n| {
        n.set_label(format!("{sym}-{a}"));
        n.set_selected(selected);
        if let Some(f) = frac {
            n.set_value(q::abundance(f));
        }
    });
    if chip.clicked() {
        if selected {
            state
                .periodic_table_selected_isotopes
                .retain(|p| *p != pair);
        } else {
            state.periodic_table_selected_isotopes.push(pair);
        }
    }
}

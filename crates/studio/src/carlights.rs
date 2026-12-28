//! Lights window (like Liveries): per-car headlights / tail / brake / rain
//! light / flashing, quick to edit. Open with the top "💡 Lights [H]" button
//! or right-click a car in the viewport to jump straight to it. "All cars"
//! is the default the other cars use (same as the render panel's Lights tab).

use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::{egui, EguiContexts};

use crate::export::{ExportSettings, LightSet, FLASH_MODES, RAIN_LIGHT_MODES};
use crate::track::to_bevy;

#[derive(Resource, Default)]
pub struct CarLightsUi {
    pub open: bool,
    /// None = "All cars"
    pub selected: Option<u8>,
    press: Option<(Vec2, f64)>,
    init: bool,
}

/// Right-click (no drag) on a car: open the Lights window on that car.
#[allow(clippy::too_many_arguments)]
pub fn right_click_car(
    buttons: Res<ButtonInput<MouseButton>>,
    flags: Res<crate::UiFlags>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<crate::MainCam>>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    time: Res<Time<Real>>,
    mut ui: ResMut<CarLightsUi>,
) {
    let Ok(win) = windows.single() else { return };
    let cursor = win.cursor_position();
    if buttons.just_pressed(MouseButton::Right) && !flags.egui_pointer {
        ui.press = cursor.map(|c| (c, time.elapsed_secs_f64()));
    }
    if !buttons.just_released(MouseButton::Right) {
        return;
    }
    let Some((start, t0)) = ui.press.take() else { return };
    let (Some(c), Ok((camera, gt)), Some(l)) = (cursor, cam.single(), loaded) else { return };
    // a click, not a mouse-look drag
    if c.distance(start) > 6.0 || time.elapsed_secs_f64() - t0 > 0.4 {
        return;
    }
    let Ok(ray) = camera.viewport_to_world(gt, c) else { return };
    let dir = *ray.direction;
    let mut best: Option<(u8, f32)> = None;
    for (id, car) in &l.replay.cars {
        let Some(s) = car.state_at(playback.t) else { continue };
        let v = to_bevy(s.pos) + Vec3::Y * 0.6 - ray.origin;
        let along = v.dot(dir);
        if along < 0.5 {
            continue;
        }
        let perp = (v - dir * along).length();
        if perp < 1.8 + along * 0.008 && best.is_none_or(|(_, d)| along < d) {
            best = Some((*id, along));
        }
    }
    if let Some((id, _)) = best {
        ui.open = true;
        ui.selected = Some(id);
    }
}

fn light_editor(ui: &mut egui::Ui, set: &mut LightSet, salt: &str) {
    egui::Grid::new(format!("lights_{salt}")).num_columns(3).spacing([8.0, 4.0]).show(ui, |ui| {
        for (label, v, tip) in [
            ("Headlights", &mut set.headlights, "beams and the lamp glass (0 = off)"),
            ("Tail lights", &mut set.tail, "the always-on rear lights"),
            ("Brake lights", &mut set.brake, "the rear lights when braking"),
        ] {
            ui.label(label);
            ui.add(egui::Slider::new(v, 0.0..=4.0).step_by(0.05).suffix("×")).on_hover_text(tip);
            if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                *v = 1.0;
            }
            ui.end_row();
        }
        ui.label("Rain light");
        egui::ComboBox::from_id_salt(format!("rain_{salt}"))
            .selected_text(RAIN_LIGHT_MODES[set.rain as usize % RAIN_LIGHT_MODES.len()])
            .show_ui(ui, |ui| {
                for (i, m) in RAIN_LIGHT_MODES.iter().enumerate() {
                    ui.selectable_value(&mut set.rain, i as u8, *m);
                }
            }).response.on_hover_text("Rear rain light: on automatically when the track is wet, always on, or off");
        ui.label("");
        ui.end_row();
        ui.label("Headlight flashing");
        egui::ComboBox::from_id_salt(format!("flash_{salt}"))
            .selected_text(FLASH_MODES[set.flash as usize % FLASH_MODES.len()])
            .show_ui(ui, |ui| {
                for (i, m) in FLASH_MODES.iter().enumerate() {
                    ui.selectable_value(&mut set.flash, i as u8, *m);
                }
            })
            .response
            .on_hover_text("From replay: flashes where you flashed in the session (your car, needs telemetry). Auto: when closing up on a car ahead. Pulse: a double flash every 2 s.");
        ui.label("");
        ui.end_row();
        ui.label("Sync with replay");
        ui.checkbox(&mut set.sync, "")
            .on_hover_text("headlights switch on / off and flash as in the session (your car's telemetry)");
        ui.label("");
        ui.end_row();
    });
}

pub fn car_lights_ui(
    mut contexts: EguiContexts,
    mut ui_state: ResMut<CarLightsUi>,
    mut settings: ResMut<ExportSettings>,
    loaded: Option<Res<crate::Loaded>>,
    keys: Res<ButtonInput<KeyCode>>,
    job: Res<crate::export::RenderJob>,
) {
    if job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let ctx = contexts.ctx_mut();
    if keys.just_pressed(KeyCode::KeyH) && !ctx.wants_keyboard_input() {
        ui_state.open = !ui_state.open;
    }
    let Some(l) = loaded else { return };
    if !ui_state.init {
        ui_state.init = true;
        // LMU_LIGHTS_OPEN=<car id> (or "all"): open on start (screenshots)
        if let Ok(v) = std::env::var("LMU_LIGHTS_OPEN") {
            ui_state.open = true;
            ui_state.selected = v.parse().ok();
            if let Some(id) = ui_state.selected {
                let d = settings.default_lights();
                settings.car_lights.entry(id).or_insert(LightSet { headlights: 1.6, flash: 2, ..d });
            }
        }
    }
    egui::Area::new(egui::Id::new("lights_btn"))
        .anchor(egui::Align2::LEFT_TOP, [540.0, 8.0])
        .show(ctx, |ui| {
            if ui.button("💡 Lights  [H]").on_hover_text("per-car lights (or right-click a car)").clicked() {
                ui_state.open = !ui_state.open;
            }
        });
    if !ui_state.open {
        return;
    }
    let mut cars: Vec<(u8, String)> = l
        .replay
        .cars
        .keys()
        .map(|id| {
            let name = l.replay.driver(*id).map(|d| format!("#{} {}", d.number, d.name)).unwrap_or(format!("car {id}"));
            (*id, name)
        })
        .collect();
    cars.sort_by_key(|(id, n)| {
        let num: u32 = n.trim_start_matches('#').split(' ').next().and_then(|x| x.parse().ok()).unwrap_or(999);
        (num, *id)
    });
    let mut open = ui_state.open;
    egui::Window::new("💡 Lights")
        .open(&mut open)
        .default_pos([440.0, 60.0])
        .default_width(560.0)
        .show(ctx, |ui| {
            ui.horizontal_top(|ui| {
                // car list
                ui.vertical(|ui| {
                    ui.set_width(200.0);
                    egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                        if ui.selectable_label(ui_state.selected.is_none(), "🚗 All cars (default)").on_hover_text("Edit the light settings every car uses unless it has its own").clicked() {
                            ui_state.selected = None;
                        }
                        for (id, name) in &cars {
                            let own = settings.car_lights.contains_key(id);
                            let label = if own { format!("● {name}") } else { format!("   {name}") };
                            if ui.selectable_label(ui_state.selected == Some(*id), label)
                                .on_hover_text(if own { "has its own lights" } else { "uses All cars" })
                                .clicked()
                            {
                                ui_state.selected = Some(*id);
                            }
                        }
                    });
                });
                ui.separator();
                ui.vertical(|ui| {
                    match ui_state.selected {
                        None => {
                            ui.strong("All cars");
                            ui.label(egui::RichText::new("every car without its own settings").small().weak());
                            let mut set = settings.default_lights();
                            light_editor(ui, &mut set, "all");
                            settings.set_default_lights(set);
                        }
                        Some(id) => {
                            let name = cars.iter().find(|c| c.0 == id).map(|c| c.1.clone()).unwrap_or_default();
                            ui.strong(name);
                            let mut own = settings.car_lights.contains_key(&id);
                            if ui.checkbox(&mut own, "Own settings for this car").on_hover_text("Give this car its own light settings instead of the all-cars defaults").changed() {
                                if own {
                                    let d = settings.default_lights();
                                    settings.car_lights.insert(id, d);
                                } else {
                                    settings.car_lights.remove(&id);
                                }
                            }
                            if let Some(set) = settings.car_lights.get_mut(&id) {
                                light_editor(ui, set, &format!("c{id}"));
                            } else {
                                ui.label(egui::RichText::new("uses All cars").weak());
                            }
                        }
                    }
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("Applies to renders (videos and photos). Right-click a car in the view to edit it.").small().weak());
                });
            });
        });
    ui_state.open = open;
}

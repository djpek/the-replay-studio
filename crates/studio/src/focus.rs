//! iPhone-style tap to focus / expose: left-click a car in the viewport to
//! focus on it (the render keeps that car sharp for the whole shot), or the
//! ground to focus at that spot. A yellow square marks it; the sun slider
//! next to it is the export exposure. Click empty sky or press Esc to go back
//! to autofocus.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use crate::track::to_bevy;

#[derive(Resource, Default, Clone, Copy, PartialEq)]
pub struct FocusTap {
    pub car: Option<u8>,
    pub point: Option<Vec3>,
}

impl FocusTap {
    pub fn is_set(&self) -> bool {
        self.car.is_some() || self.point.is_some()
    }

    /// Where the focus is now (car: its body, ~0.6 m up).
    pub fn world_pos(&self, l: &crate::Loaded, t: f32) -> Option<Vec3> {
        if let Some(id) = self.car {
            let c = l.replay.cars.get(&id)?;
            return c.state_at(t).map(|s| to_bevy(s.pos) + Vec3::Y * 0.6);
        }
        self.point
    }
}

/// A left click egui didn't use (set after the whole UI is built, so a
/// click on any panel, window or button never reaches the viewport).
#[derive(Resource, Default)]
pub struct FocusClick(pub bool);

/// Runs last in the egui pass: a left click (press + release without a drag)
/// that landed outside every panel and window is a focus tap.
pub fn focus_click_gate(mut contexts: bevy_egui::EguiContexts, mut click: ResMut<FocusClick>) {
    let ctx = contexts.ctx_mut();
    let (clicked, pos) = ctx.input(|i| (i.pointer.primary_clicked(), i.pointer.interact_pos()));
    if !clicked {
        return;
    }
    // is_pointer_over_area counts side panels only once they've been laid
    // out this pass (the background layer covers the whole screen; its free
    // centre is the 3D view), which is why this runs after all the UI
    let over_ui = pos.is_none()
        || ctx.is_using_pointer()
        || ctx.wants_pointer_input()
        || ctx.is_pointer_over_area();
    if !over_ui {
        click.0 = true;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn tap_focus(
    mut click: ResMut<FocusClick>,
    keys: Res<ButtonInput<KeyCode>>,
    flags: Res<crate::UiFlags>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<crate::MainCam>>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    mut tap: ResMut<FocusTap>,
) {
    if keys.just_pressed(KeyCode::Escape) && !flags.egui_keyboard {
        *tap = FocusTap::default();
    }
    if !std::mem::take(&mut click.0) {
        return;
    }
    let (Ok(win), Ok((camera, gt)), Some(l)) = (windows.single(), cam.single(), loaded) else {
        return;
    };
    let Some(cursor) = win.cursor_position() else { return };
    let Ok(ray) = camera.viewport_to_world(gt, cursor) else { return };
    let dir = *ray.direction;
    let t = playback.t;
    // the car nearest the click ray (a car is ~2 m across)
    let mut best: Option<(u8, f32)> = None;
    let mut nearest_y = None;
    for (id, c) in &l.replay.cars {
        let Some(s) = c.state_at(t) else { continue };
        let p = to_bevy(s.pos) + Vec3::Y * 0.6;
        let v = p - ray.origin;
        let along = v.dot(dir);
        if along < 1.5 {
            continue; // behind us / the car we sit in
        }
        if nearest_y.is_none_or(|(_, d)| along < d) {
            nearest_y = Some((p.y - 0.6, along));
        }
        let perp = (v - dir * along).length();
        if perp < 1.7 + along * 0.008 && best.is_none_or(|(_, d)| along < d) {
            best = Some((*id, along));
        }
    }
    if let Some((id, _)) = best {
        *tap = FocusTap { car: Some(id), point: None };
        info!("tap focus: car {id}");
        return;
    }
    // no car: the ground (at the cars' height), sky = back to autofocus
    let gy = nearest_y.map_or(ray.origin.y - 1.5, |(y, _)| y);
    if dir.y < -1e-3 {
        let k = (gy - ray.origin.y) / dir.y;
        if k > 0.5 && k < 1500.0 {
            *tap = FocusTap { car: None, point: Some(ray.origin + dir * k) };
            info!("tap focus: point {:.0} m away", k);
            return;
        }
    }
    *tap = FocusTap::default();
    info!("tap focus: back to autofocus");
}

/// Sun (exposure) slider beside the focus square.
#[allow(clippy::too_many_arguments)]
pub fn focus_overlay(
    mut contexts: bevy_egui::EguiContexts,
    mut tap: ResMut<FocusTap>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    cam: Query<(&Camera, &GlobalTransform), With<crate::MainCam>>,
    mut settings: ResMut<crate::export::ExportSettings>,
    job: Res<crate::export::RenderJob>,
) {
    use bevy_egui::egui;
    if !tap.is_set() || job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let (Some(l), Ok((camera, gt))) = (loaded, cam.single()) else { return };
    let Some(p) = tap.world_pos(&l, playback.t) else { return };
    let Ok(v) = camera.world_to_viewport(gt, p) else { return };
    let ctx = contexts.ctx_mut();
    let ppp = ctx.pixels_per_point();
    let c = egui::pos2(v.x / ppp, v.y / ppp);
    // the yellow focus square, a constant size on screen like the phone's
    let yellow = egui::Color32::from_rgb(255, 210, 26);
    let half = 34.0;
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("focus_square")));
    painter.rect_stroke(egui::Rect::from_center_size(c, egui::vec2(half * 2.0, half * 2.0)), 0.0,
        egui::Stroke::new(1.5, yellow), egui::StrokeKind::Middle);
    for d in [egui::vec2(1.0, 0.0), egui::vec2(-1.0, 0.0), egui::vec2(0.0, 1.0), egui::vec2(0.0, -1.0)] {
        painter.line_segment([c + d * half, c + d * (half + 6.0)], egui::Stroke::new(1.5, yellow));
    }
    let pos = egui::pos2(c.x + half + 10.0, c.y - half);
    let label = match tap.car {
        Some(id) => l.replay.driver(id).map(|d| format!("AF #{}", d.number)).unwrap_or_else(|| "AF car".into()),
        None => "AF".into(),
    };
    egui::Area::new(egui::Id::new("focus_sun"))
        .fixed_pos(pos)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            ui.visuals_mut().override_text_color = Some(egui::Color32::from_rgb(255, 210, 26));
            ui.label(egui::RichText::new(format!("☀ {:+.1} EV", settings.exposure)).strong());
            ui.add(egui::Slider::new(&mut settings.exposure, -4.0..=4.0).vertical().show_value(false).step_by(0.1)).on_hover_text("Render exposure: drag up to brighten, down to darken (stops)");
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(label).small());
                if ui.small_button("✕").on_hover_text("back to autofocus (Esc)").clicked() {
                    *tap = FocusTap::default();
                }
            });
        });
}

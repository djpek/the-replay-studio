//! ⚙ Settings (top bar): memory caps, scanned trees, terrain backdrop.
//! Saved to ~/.config/lmu-replay-studio/settings.json. Render options reach
//! Blender as LMU_* environment variables (see `render_env`).

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use serde::{Deserialize, Serialize};

#[derive(Resource, Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct AppSettings {
    /// RAM Blender may use for a render, GB (its own memory scope)
    pub blender_mem_gb: f32,
    /// Cycles texture size cap for renders (px)
    pub texture_limit: u32,
    // scanned trees
    pub trees_viewport: bool,
    pub trees_render: bool,
    pub tree_viewport_max: u32,
    pub tree_viewport_near_m: f32,
    pub tree_viewport_far_m: f32,
    pub tree_render_lod0_m: f32,
    pub tree_render_card_m: f32,
    // terrain
    pub backdrop: bool,
    pub far_terrain_recolour: bool,
    #[serde(skip)]
    pub open: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            blender_mem_gb: 26.0,
            texture_limit: 2048,
            trees_viewport: true,
            trees_render: true,
            tree_viewport_max: 30000,
            tree_viewport_near_m: 150.0,
            tree_viewport_far_m: 4000.0,
            tree_render_lod0_m: 250.0,
            tree_render_card_m: 1200.0,
            backdrop: true,
            far_terrain_recolour: true,
            open: false,
        }
    }
}

fn path() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::Path::new(&home).join(".config/lmu-replay-studio/settings.json")
}

impl AppSettings {
    pub fn load() -> Self {
        std::fs::read(path()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }
    fn save(&self) {
        let p = path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, s);
        }
    }
    /// Environment for the Blender render process.
    pub fn render_env(&self) -> Vec<(&'static str, String)> {
        vec![
            ("LMU_BLENDER_MEM", format!("{:.0}G", self.blender_mem_gb)),
            ("LMU_TEXTURE_LIMIT", self.texture_limit.to_string()),
            ("LMU_TREES", if self.trees_render { "1" } else { "0" }.into()),
            ("LMU_TREE_LOD0_M", format!("{:.0}", self.tree_render_lod0_m)),
            ("LMU_TREE_CARD_M", format!("{:.0}", self.tree_render_card_m)),
            ("LMU_BACKDROP", if self.backdrop { "1" } else { "0" }.into()),
            ("LMU_FAR_TERRAIN_LOOK", if self.far_terrain_recolour { "backdrop" } else { "game" }.into()),
        ]
    }
}

fn total_ram_gb() -> f32 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemTotal")).map(|l| l.to_string()))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f32>().ok()))
        .map(|kb| kb / 1048576.0)
        .unwrap_or(40.0)
}

/// The top bar with the ⚙ Settings button, and the settings window.
pub fn settings_ui(
    mut contexts: EguiContexts,
    mut s: ResMut<AppSettings>,
    mut snd: ResMut<crate::sound::SoundSettings>,
    mut places: ResMut<crate::places::PlacesUi>,
    capture: Res<crate::Capture>,
) {
    if capture.clean {
        return;
    }
    let ctx = contexts.ctx_mut();
    // in the same row as the Replays / Liveries / weather / Lights buttons (a
    // separate top panel ran into them)
    egui::Area::new(egui::Id::new("settings_sound_btns"))
        .anchor(egui::Align2::LEFT_TOP, [545.0, 8.0])
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new("⚙ Settings").selected(s.open)).on_hover_text("Memory caps, trees and terrain").clicked() {
                    s.open = !s.open;
                }
                if ui.add(egui::Button::new("🔊 Sound").selected(snd.open)).on_hover_text("Tyre squeal, kerbs, mic; redo a render's sound").clicked() {
                    snd.open = !snd.open;
                }
            });
        });
    if !s.open {
        return;
    }
    let before = s.clone();
    let mut open = s.open;
    let ram = total_ram_gb();
    egui::Window::new("⚙ Settings").open(&mut open).resizable(true).default_width(380.0).max_width(560.0).vscroll(true).show(ctx, |ui| {
        let gone = places.missing();
        if ui.button(if gone == 0 { "📁 Folders".into() } else { format!("📁 Folders ({gone} missing)") }).on_hover_text("Where the models, the game and its extracted files are, and what's missing").clicked() {
            places.open = !places.open;
        }
        ui.heading("Memory");
        ui.add(egui::Slider::new(&mut s.blender_mem_gb, 8.0..=(ram - 4.0).max(8.0)).suffix(" GB").text("Blender render RAM cap"))
            .on_hover_text(format!(
                "Most RAM a render may use ({ram:.0} GB in this PC). Past it only the render is stopped, never the studio or the desktop. Lower it when two renders run at once."
            ));
        egui::ComboBox::from_label("Render texture size cap")
            .selected_text(format!("{} px", s.texture_limit))
            .show_ui(ui, |ui| {
                for v in [512u32, 1024, 2048, 4096] {
                    ui.selectable_value(&mut s.texture_limit, v, format!("{v} px"));
                }
            })
            .response
            .on_hover_text("Largest texture Cycles keeps. Lower uses less GPU memory (your card has 8 GB).");

        ui.separator();
        ui.heading("Trees");
        ui.checkbox(&mut s.trees_viewport, "Scanned trees in the viewport")
            .on_hover_text("Replace the track's flat billboard trees with 3D trees in the live view.");
        ui.add_enabled_ui(s.trees_viewport, |ui| {
            ui.add(egui::Slider::new(&mut s.tree_viewport_max, 1000..=120000).logarithmic(true).text("max trees in viewport"))
                .on_hover_text("Big forests are thinned to this many trees in the live view only (renders keep all). Lower if the viewport stutters.");
            ui.add(egui::Slider::new(&mut s.tree_viewport_near_m, 30.0..=600.0).suffix(" m").text("3D trees up to"))
                .on_hover_text("Closer than this trees are 3D (light version); further out they're flat cards.");
            ui.add(egui::Slider::new(&mut s.tree_viewport_far_m, 500.0..=10000.0).suffix(" m").text("cards up to"))
                .on_hover_text("Trees past this distance aren't drawn in the viewport.");
        });
        ui.checkbox(&mut s.trees_render, "Scanned trees in renders")
            .on_hover_text("Off keeps the game's billboard trees in renders.");
        ui.add_enabled_ui(s.trees_render, |ui| {
            ui.add(egui::Slider::new(&mut s.tree_render_lod0_m, 50.0..=1500.0).suffix(" m").text("full detail within"))
                .on_hover_text("Trees this close to the camera's path use the full ~150k-face model.");
            ui.add(egui::Slider::new(&mut s.tree_render_card_m, 300.0..=5000.0).suffix(" m").text("cards past"))
                .on_hover_text("Past this distance from the camera's path trees are flat cards.");
        });

        ui.separator();
        ui.heading("Terrain");
        ui.checkbox(&mut s.backdrop, "Real-terrain backdrop (renders)")
            .on_hover_text("Real hills from elevation data beyond the game's own terrain. The game's track and terrain shape are never changed.");
        ui.add_enabled_ui(s.backdrop, |ui| {
            ui.checkbox(&mut s.far_terrain_recolour, "Forest/field colours on the game's far terrain")
                .on_hover_text("Off keeps the game's own far-terrain texture. Its shape stays the game's either way.");
        });
        ui.separator();
        if ui.button("Reset to defaults").clicked() {
            *s = AppSettings { open: true, ..Default::default() };
        }
    });
    s.open = open;
    let mut cmp = before.clone();
    cmp.open = s.open;
    if cmp != *s {
        s.save();
    }
}

//! What moves around the cars in a render (pit crews, repairs, crash physics, crowd ..): switches in the Moments window.
//! Saved to ~/.config/lmu-replay-studio/life.json, and handed to Blender as LMU_* environment variables (see `render_env`).

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};

#[derive(Resource, Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct LifeSettings {
    pub pit_crew: bool,
    pub repairs: bool,
    pub real_seams: bool,
    pub suspension: bool,
    pub stop_board: bool,
    pub garage_push: bool,
    /// open garages with things in them, how many
    pub garages: u32,
    pub pit_sound: f32,
    pub crash: bool,
    pub crash_dust: bool,
    /// bodywork worked out as sheet metal: it buckles, creases and rips
    pub crash_metal: bool,
    /// the frame, engine and radiators under the panels that come off
    pub crash_frame: bool,
    pub old_dents: bool,
    /// tyres that squash and lose their air
    pub soft_tyres: bool,
    /// how brightly hot brake discs glow (1 = like the replay's temperatures)
    pub disc_glow: f32,
    pub crowd: bool,
    pub crowd_max: u32,
}

impl Default for LifeSettings {
    fn default() -> Self {
        Self {
            pit_crew: true,
            repairs: true,
            real_seams: true,
            suspension: true,
            stop_board: true,
            garage_push: true,
            garages: 12,
            pit_sound: 1.0,
            crash: true,
            crash_dust: true,
            crash_metal: true,
            crash_frame: true,
            old_dents: true,
            soft_tyres: true,
            disc_glow: 1.0,
            crowd: true,
            crowd_max: 6000,
        }
    }
}

fn path() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::Path::new(&home).join(".config/lmu-replay-studio/life.json")
}

impl LifeSettings {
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
        let on = |b: bool| if b { "1" } else { "0" }.to_string();
        vec![
            ("LMU_PIT", on(self.pit_crew)),
            ("LMU_REPAIR", on(self.repairs)),
            ("LMU_SEAMS", on(self.real_seams)),
            ("LMU_BENT", on(self.suspension)),
            ("LMU_STOP_BOARD", on(self.stop_board)),
            ("LMU_PUSH", on(self.garage_push)),
            ("LMU_GARAGE", on(self.garages > 0)),
            ("LMU_GARAGES", self.garages.max(1).to_string()),
            ("LMU_PIT_SOUND", format!("{:.2}", self.pit_sound)),
            ("LMU_CRASH", on(self.crash)),
            ("LMU_CRASH_DUST", on(self.crash_dust)),
            ("LMU_SHEET", on(self.crash_metal)),
            ("LMU_FRAME", on(self.crash_frame)),
            ("LMU_DENTS", on(self.old_dents)),
            ("LMU_TYRES", on(self.soft_tyres)),
            ("LMU_DISC_GLOW", format!("{:.2}", self.disc_glow)),
            ("LMU_CROWD", on(self.crowd)),
            ("LMU_CROWD_MAX", self.crowd_max.to_string()),
        ]
    }
}

/// The switches (a tab of the Moments window).
pub fn life_ui(ui: &mut egui::Ui, life: &mut LifeSettings) {
    let before = life.clone();
    ui.label(egui::RichText::new("These show up in renders, not in the live view.").weak());
    ui.add_space(4.0);
    ui.heading("Pit lane");
    ui.checkbox(&mut life.pit_crew, "Pit crews").on_hover_text("Tyre changes, fuel, air jacks and the crew, timed to what the car really did in the replay");
    ui.add_enabled_ui(life.pit_crew, |ui| {
        ui.indent("crew", |ui| {
            ui.checkbox(&mut life.repairs, "Repairs").on_hover_text("New nose, tail, wing, hood or side panel: whatever the replay says was hit before this stop");
            ui.add_enabled_ui(life.repairs, |ui| {
                ui.indent("rep", |ui| {
                    ui.checkbox(&mut life.real_seams, "Bodywork comes off at the panel lines").on_hover_text("Cuts the car's own model where its body panels meet. Off: a straight cut");
                    ui.checkbox(&mut life.suspension, "Bent suspension").on_hover_text("A wheel that took a hard hit sits askew, and two mechanics change the arm");
                    ui.checkbox(&mut life.garage_push, "Push it into the garage for rear damage").on_hover_text("Where the replay leaves the car standing long enough, and the pit lane has garages");
                });
            });
            ui.checkbox(&mut life.stop_board, "Stop-board man").on_hover_text("Stands in front of the car with the STOP board until it may go");
        });
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut life.pit_sound, 0.0..=2.0).step_by(0.05).text("pit sounds")).on_hover_text("Wheel guns, air jacks, bodywork clips and people in the pit lane. 0 = none");
        });
    });
    ui.add(egui::Slider::new(&mut life.garages, 0..=30).text("open garages")).on_hover_text("Garages with tyres, tools and screens in them, the nearest to the camera first. Fewer = a smaller scene");
    ui.separator();
    ui.heading("Crashes and damage");
    ui.checkbox(&mut life.crash, "Crash physics").on_hover_text("Barriers and bodywork that bend, parts that fly off. The car itself stays exactly where the replay has it");
    ui.add_enabled_ui(life.crash, |ui| {
        ui.indent("crash", |ui| {
            ui.checkbox(&mut life.crash_metal, "Calculated damage").on_hover_text("Works the bodywork, wheels and frame out as metal and carbon: panels buckle, crease, rip and let go at their gaps. Takes about a minute per crash. Off: simpler dents");
            ui.add_enabled_ui(life.crash_metal, |ui| {
                ui.indent("metal", |ui| {
                    ui.checkbox(&mut life.crash_frame, "Frame and engine underneath").on_hover_text("What you see where panels are gone: crash beams, radiators, frame, engine");
                });
            });
            ui.checkbox(&mut life.crash_dust, "Dust and splinters");
        });
    });
    ui.checkbox(&mut life.old_dents, "Keep earlier damage").on_hover_text("A car that hit something before the shot starts still looks like it");
    ui.checkbox(&mut life.soft_tyres, "Tyres that squash").on_hover_text("The sidewall gives under load, and a flat tyre is flat");
    ui.add(egui::Slider::new(&mut life.disc_glow, 0.0..=3.0).step_by(0.05).text("brake glow")).on_hover_text("From the disc temperatures in the replay. 1 = like life, 0 = off");
    ui.separator();
    ui.heading("People");
    ui.checkbox(&mut life.crowd, "3D crowd").on_hover_text("Off: the game's flat people in the stands");
    ui.add_enabled_ui(life.crowd, |ui| {
        ui.add(egui::Slider::new(&mut life.crowd_max, 500..=20000).logarithmic(true).text("people at most")).on_hover_text("Fewer = less memory and a quicker start");
    });
    ui.separator();
    if ui.button("Reset to defaults").clicked() {
        *life = LifeSettings::default();
    }
    if before != *life {
        life.save();
    }
}

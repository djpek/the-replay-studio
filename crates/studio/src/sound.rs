//! 🔊 Sound (top bar): how renders sound (tyre squeal, kerbs, gearbox whine,
//! which car the trackside mic follows), and redoing the sound of a finished
//! render without rendering its frames again (tools/remix_audio.py).
//! Saved to ~/.config/lmu-replay-studio/sound.json; new renders get it as
//! LMU_* environment variables (see `render_env`).

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use serde::{Deserialize, Serialize};

#[derive(Resource, Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct SoundSettings {
    /// our own tyre squeal on top of the game's samples (0 = off)
    pub squeal_volume: f32,
    /// middle pitch of the squeal, Hz
    pub squeal_pitch_hz: f32,
    /// squeal also on the hardest cornering, from this lateral g (0 = slides only)
    pub corner_squeal_g: f32,
    /// sideways speed (m/s) where a slide starts to squeal
    pub slide_start_ms: f32,
    /// the game's own skid / scrub samples
    pub game_skid_gain: f32,
    pub kerb_gain: f32,
    pub kerb_synth: f32,
    pub gearbox_whine: f32,
    /// camera wind noise (x the shot's own wind setting)
    pub wind_level: f32,
    /// the game's "aeroflute" aero-whistle loops (Huracan, LMP3s, Valkyrie...)
    pub aero_whistle: f32,
    /// traced sound paths through the track: blocking, echoes, reverb
    pub occlusion: f32,
    pub echo: f32,
    pub reverb: f32,
    /// "none" = every car by its real distance to the camera, "shot" = a
    /// trackside mic that follows the shot's focus car, or a car id
    pub focus_car: String,
    pub focus_max_m: f32,
    /// recording device: "phone", "tv", "gopro"
    pub mic_profile: String,
    /// onboard (cockpit) sound: "synced" with the camera, "off", "on" (focus car throughout)
    pub onboard: String,
    #[serde(skip)]
    pub open: bool,
    #[serde(skip)]
    pub remix_dir: Option<String>,
    #[serde(skip)]
    pub renders: Vec<(String, String)>,
}

impl Default for SoundSettings {
    fn default() -> Self {
        Self {
            squeal_volume: 1.0,
            squeal_pitch_hz: 650.0,
            corner_squeal_g: 1.8,
            slide_start_ms: 2.0,
            game_skid_gain: 6.0,
            kerb_gain: 2.0,
            kerb_synth: 0.8,
            gearbox_whine: 1.0,
            wind_level: 0.5,
            aero_whistle: 0.15,
            occlusion: 1.0,
            echo: 1.0,
            reverb: 1.0,
            focus_car: "none".into(),
            focus_max_m: 40.0,
            mic_profile: "phone".into(),
            onboard: "synced".into(),
            open: false,
            remix_dir: None,
            renders: vec![],
        }
    }
}

fn path() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::Path::new(&home).join(".config/lmu-replay-studio/sound.json")
}

fn repo() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

impl SoundSettings {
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
    /// Environment for a render's sound (engine_audio.py, run by the render).
    pub fn render_env(&self) -> Vec<(&'static str, String)> {
        let mut v = vec![
            ("LMU_SQUEAL_SYNTH", format!("{:.2}", self.squeal_volume)),
            ("LMU_SQUEAL_HZ", format!("{:.0}", self.squeal_pitch_hz)),
            ("LMU_SLIP_START", format!("{:.2}", self.slide_start_ms)),
            ("LMU_SKID_GAIN", format!("{:.2}", self.game_skid_gain)),
            ("LMU_KERB_GAIN", format!("{:.2}", self.kerb_gain)),
            ("LMU_KERB_SYNTH", format!("{:.2}", self.kerb_synth)),
            ("LMU_WHINE", format!("{:.2}", self.gearbox_whine)),
            ("LMU_WIND_LEVEL", format!("{:.2}", self.wind_level)),
            ("LMU_AERO_WHISTLE", format!("{:.2}", self.aero_whistle)),
            ("LMU_OCCLUSION", format!("{:.2}", self.occlusion)),
            ("LMU_ECHO", format!("{:.2}", self.echo)),
            ("LMU_REVERB", format!("{:.2}", self.reverb)),
            ("LMU_AUDIO_FOCUS_M", format!("{:.0}", self.focus_max_m)),
        ];
        v.push(("LMU_MIC_PROFILE", self.mic_profile.clone()));
        v.push(("LMU_ONBOARD", self.onboard.clone()));
        if self.corner_squeal_g > 0.0 {
            v.push(("LMU_SQUEAL_G", format!("{:.2}", self.corner_squeal_g)));
        }
        let f = self.focus_car.trim().to_lowercase();
        if !f.is_empty() && f != "none" {
            v.push(("LMU_AUDIO_FOCUS", f));
        }
        v
    }
    /// Finished renders (folders with a video.mp4), newest first: (dir, label).
    fn scan_renders(&mut self) {
        let mut out = vec![];
        if let Ok(rd) = std::fs::read_dir(repo().join("renders")) {
            for e in rd.flatten() {
                let p = e.path();
                let v = p.join("video.mp4");
                if p.is_dir() && v.exists() && p.join("shot.json").exists() {
                    let t = v.metadata().and_then(|m| m.modified()).ok();
                    out.push((t, p.to_string_lossy().to_string(), e.file_name().to_string_lossy().to_string()));
                }
            }
        }
        out.sort_by(|a, b| b.0.cmp(&a.0));
        self.renders = out.into_iter().map(|(_, d, n)| (d, n)).collect();
    }
}

fn remix_status(dir: &str) -> Option<String> {
    let s = std::fs::read_to_string(std::path::Path::new(dir).join("remix.log")).ok()?;
    s.lines().rev().find(|l| !l.trim().is_empty() && !l.starts_with(' ')).map(|l| l.to_string())
}

fn start_remix(dir: &str) {
    let script = repo().join("tools/remix_audio.py");
    let _ = std::fs::write(std::path::Path::new(dir).join("remix.log"), "starting...\n");
    let _ = std::process::Command::new("nice")
        .args(["-n", "10", "python3"])
        .arg(script)
        .arg(dir)
        .arg(path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

fn last_line(dir: &str, log: &str) -> Option<String> {
    let t = std::fs::read_to_string(std::path::Path::new(dir).join(log)).ok()?;
    t.lines().rev().find(|l| !l.trim().is_empty()).map(|l| l.chars().take(90).collect())
}

fn start_overlay(dir: &str) {
    let log = std::path::Path::new(dir).join("overlay.log");
    let _ = std::fs::write(&log, "starting...\n");
    let _ = std::process::Command::new("sh")
        .arg("-c")
        .arg("nice -n 10 python3 \"$0\" \"$1\" >> \"$2\" 2>&1 || echo \"FAILED: $(tail -1 \"$2\")\" >> \"$2\"")
        .arg(repo().join("tools/tv_overlay.py"))
        .arg(dir)
        .arg(&log)
        .spawn();
}

/// The 🔊 Sound button (in the top bar, see settings.rs) opens this window.
pub fn sound_ui(mut contexts: EguiContexts, mut s: ResMut<SoundSettings>, capture: Res<crate::Capture>) {
    if capture.clean || !s.open {
        return;
    }
    let ctx = contexts.ctx_mut();
    let before = s.clone();
    let mut open = s.open;
    egui::Window::new("🔊 Sound").open(&mut open).resizable(true).default_width(430.0).max_width(640.0).vscroll(true).show(ctx, |ui| {
        ui.heading("Tyres");
        ui.add(egui::Slider::new(&mut s.squeal_volume, 0.0..=4.0).text("tyre squeal volume"))
            .on_hover_text("Squeal mixed on top of the game's own tyre sounds (which sit far under the engine). 0 = off.");
        ui.add(egui::Slider::new(&mut s.squeal_pitch_hz, 300.0..=1500.0).suffix(" Hz").text("squeal pitch at speed"))
            .on_hover_text("Squeal pitch at racing speed (each car varies ±15%); it sinks to a lower groan (x0.75) as a car slows to a stop.");
        ui.add(egui::Slider::new(&mut s.corner_squeal_g, 0.0..=3.5).suffix(" g").text("squeal on hard corners from"))
            .on_hover_text("Cars also squeal when cornering harder than this (Eau Rouge ~2.5 g). 0 = only on real slides.");
        ui.add(egui::Slider::new(&mut s.slide_start_ms, 0.5..=6.0).suffix(" m/s").text("slide squeal starts at"))
            .on_hover_text("How fast the car has to move sideways before a slide squeals. Lower = more squeal.");
        ui.add(egui::Slider::new(&mut s.game_skid_gain, 0.0..=12.0).text("game skid samples"));
        ui.separator();
        ui.heading("Kerbs and car");
        ui.add(egui::Slider::new(&mut s.kerb_gain, 0.0..=8.0).text("kerb rumble (game samples)"));
        ui.add(egui::Slider::new(&mut s.kerb_synth, 0.0..=5.0).text("kerb buzz (added)"));
        ui.add(egui::Slider::new(&mut s.gearbox_whine, 0.0..=3.0).text("gearbox whine"));
        ui.add(egui::Slider::new(&mut s.aero_whistle, 0.0..=1.0).text("aero whistle"))
            .on_hover_text("The game's high whistle on some cars (Huracan, LMP3s, Valkyrie). At full level it chirps like birds as each car goes past.");
        ui.add(egui::Slider::new(&mut s.wind_level, 0.0..=2.0).text("camera wind noise"))
            .on_hover_text("The wind rumble on the camera's mic (loudest when no cars are near). 0 = off.");
        ui.separator();
        ui.heading("Surroundings (traced through the track)");
        ui.add(egui::Slider::new(&mut s.occlusion, 0.0..=2.0).text("blocking by hills / walls"))
            .on_hover_text("Cars behind a crest, barrier or building get quieter and duller, by how far the sound has to bend round it.");
        ui.add(egui::Slider::new(&mut s.echo, 0.0..=3.0).text("echoes off walls / buildings"))
            .on_hover_text("Delayed reflections off the hard surfaces round the camera (pit building, stands, walls, rock).");
        ui.add(egui::Slider::new(&mut s.reverb, 0.0..=2.0).text("reverb"))
            .on_hover_text("The echo tail, sized from how enclosed the camera's spot is.");
        ui.separator();
        ui.heading("Microphone");
        egui::ComboBox::from_label("sounds like")
            .selected_text(match s.mic_profile.as_str() { "tv" => "TV broadcast", "gopro" => "GoPro", _ => "Phone" })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.mic_profile, "phone".to_string(), "Phone");
                ui.selectable_value(&mut s.mic_profile, "tv".to_string(), "TV broadcast");
                ui.selectable_value(&mut s.mic_profile, "gopro".to_string(), "GoPro");
            })
            .response
            .on_hover_text("Phone: as recorded on a phone (the iPhone look). TV broadcast: full range, wide, less wind, gentle levelling. GoPro: no bass, bright, narrow stereo, lots of wind, pumping auto-gain.");
        egui::ComboBox::from_label("onboard sound")
            .selected_text(match s.onboard.as_str() { "off" => "Off", "on" => "On (focus car)", _ => "Synced with camera" })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.onboard, "synced".to_string(), "Synced with camera");
                ui.selectable_value(&mut s.onboard, "off".to_string(), "Off");
                ui.selectable_value(&mut s.onboard, "on".to_string(), "On (focus car)");
            })
            .response
            .on_hover_text("Synced: the cockpit sound when the camera rides in a car, trackside otherwise. Off: always trackside. On: the focus car's cockpit sound the whole video, like a TV onboard feed.");
        let label = match s.focus_car.as_str() {
            "none" => "Camera only (real distances)".to_string(),
            "shot" => "Trackside mic on the focus car".to_string(),
            id => format!("Trackside mic on car {id}"),
        };
        egui::ComboBox::from_label("what you hear")
            .selected_text(label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.focus_car, "none".to_string(), "Camera only (real distances)");
                ui.selectable_value(&mut s.focus_car, "shot".to_string(), "Trackside mic on the focus car");
            })
            .response
            .on_hover_text("Camera only: every car as loud as it really is from the camera. Trackside mic: the focus car stays close and loud wherever it is (TV style).");
        ui.add_enabled_ui(s.focus_car != "none", |ui| {
            ui.add(egui::Slider::new(&mut s.focus_max_m, 5.0..=200.0).suffix(" m").text("focus car never further than"));
        });
        ui.separator();
        ui.heading("Redo the sound of a finished render");
        ui.add(egui::Label::new("Rebuilds just the sound with the settings above and swaps it into the video (and Jellyfin). The picture isn't rendered again: about a minute.").wrap());
        if s.renders.is_empty() || ui.small_button("↻ refresh list").clicked() {
            s.scan_renders();
        }
        let sel = s.remix_dir.clone();
        egui::ComboBox::from_label("render")
            .width(300.0)
            .selected_text(sel.as_ref().and_then(|d| s.renders.iter().find(|r| &r.0 == d)).map(|r| r.1.clone()).unwrap_or_else(|| "pick a render".into()))
            .show_ui(ui, |ui| {
                let list = s.renders.clone();
                for (d, n) in list {
                    ui.selectable_value(&mut s.remix_dir, Some(d.clone()), n);
                }
            });
        if let Some(d) = s.remix_dir.clone() {
            let status = remix_status(&d);
            let busy = status.as_deref().is_some_and(|l| !l.starts_with("DONE") && !l.starts_with("FAILED"));
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("🔊 Redo sound")).clicked() {
                    start_remix(&d);
                }
                if let Some(st) = status {
                    ui.label(st);
                }
            });
            // the game's official broadcast overlay, over the finished video
            let tv = last_line(&d, "overlay.log");
            let tv_busy = tv.as_deref().is_some_and(|l| !l.starts_with("DONE") && !l.starts_with("FAILED"));
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!tv_busy && !busy, egui::Button::new("📺 Add WEC TV graphics"))
                    .on_hover_text("Le Mans Ultimate's own broadcast overlay (timing tower, race clock, driver box) with this race's real order, gaps and pit stops (best laps in practice and qualifying). Makes video_wec.mp4 next to video.mp4.")
                    .clicked()
                {
                    start_overlay(&d);
                }
                if let Some(st) = tv {
                    ui.label(st);
                }
            });
            if busy || tv_busy {
                ctx.request_repaint_after(std::time::Duration::from_millis(500));
            }
        }
        ui.separator();
        if ui.button("Reset to defaults").clicked() {
            *s = SoundSettings { open: true, ..Default::default() };
        }
    });
    s.open = open;
    let mut cmp = before.clone();
    cmp.open = s.open;
    cmp.remix_dir = s.remix_dir.clone();
    cmp.renders = s.renders.clone();
    if cmp != *s {
        s.save();
    }
}

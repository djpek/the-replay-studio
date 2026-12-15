//! Replay browser: lists the game's saved replays with track, session type
//! and length, and opens one with a click.

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct Entry {
    pub path: PathBuf,
    pub name: String,
    pub track: String,
    pub session: &'static str,
    pub modified: std::time::SystemTime,
    pub size: u64,
    /// None until the background scan reaches it.
    pub info: Option<Result<vcr::Summary, String>>,
}

#[derive(Resource)]
pub struct Browser {
    pub dir: Option<PathBuf>,
    pub open: bool,
    pub filter: String,
    pub session_filter: Option<&'static str>,
    pub entries: Arc<Mutex<Vec<Entry>>>,
    scanning: bool,
}

impl Default for Browser {
    fn default() -> Self {
        Self {
            dir: replays_dir(),
            open: false,
            filter: String::new(),
            session_filter: None,
            entries: Arc::new(Mutex::new(Vec::new())),
            scanning: false,
        }
    }
}

/// The game's replay folder (or the Replays shortcut in the repo).
pub fn replays_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let candidates = [
        PathBuf::from("Replays"),
        home.join(".steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData/Replays"),
        home.join(".local/share/Steam/steamapps/common/Le Mans Ultimate/UserData/Replays"),
        home.join(".steam/steam/steamapps/common/Le Mans Ultimate/UserData/Replays"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

/// "Grand Prix of Long Beach Q1 5" -> ("Grand Prix of Long Beach", "Qualifying")
fn split_name(stem: &str) -> (String, &'static str) {
    let parts: Vec<&str> = stem.rsplitn(3, ' ').collect();
    if parts.len() == 3 && parts[0].chars().all(|c| c.is_ascii_digit()) {
        let ses = match parts[1].chars().next() {
            Some('P') => Some("Practice"),
            Some('Q') => Some("Qualifying"),
            Some('R') => Some("Race"),
            Some('W') => Some("Warmup"),
            _ => None,
        };
        if let Some(s) = ses {
            return (parts[2].to_string(), s);
        }
    }
    (stem.to_string(), "?")
}

fn list(dir: &Path) -> Vec<Entry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().map(|x| x.eq_ignore_ascii_case("vcr")) != Some(true) {
            continue;
        }
        let Ok(meta) = e.metadata() else { continue };
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let (track, session) = split_name(&stem);
        out.push(Entry {
            name: stem,
            track,
            session,
            modified: meta.modified().unwrap_or(std::time::UNIX_EPOCH),
            size: meta.len(),
            path,
            info: None,
        });
    }
    out.sort_by(|a, b| b.modified.cmp(&a.modified));
    out
}

pub fn rescan(b: &mut Browser) {
    let Some(dir) = b.dir.clone() else { return };
    let entries = list(&dir);
    *b.entries.lock().unwrap() = entries.clone();
    b.scanning = true;
    let shared = b.entries.clone();
    std::thread::spawn(move || {
        for e in entries {
            let info = vcr::summarize(&e.path).map_err(|err| err.to_string());
            if let Some(slot) = shared.lock().unwrap().iter_mut().find(|x| x.path == e.path) {
                slot.info = Some(info);
            }
        }
    });
}

fn fmt_len(s: f32) -> String {
    let s = s.max(0.0) as u32;
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn fmt_age(t: std::time::SystemTime) -> String {
    let secs = std::time::SystemTime::now().duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    match secs {
        0..=3599 => format!("{} min ago", secs / 60),
        3600..=86399 => format!("{} h ago", secs / 3600),
        _ => format!("{} d ago", secs / 86400),
    }
}

/// Car classes in the field, from the vehicle names.
fn classes(v: &[String]) -> String {
    let mut c = std::collections::BTreeSet::new();
    for n in v {
        let u = n.to_uppercase();
        let cls = if ["LMP3", "LIGIER", "DUQUEINE", "GINETTA", "D09", "JS P3", "G61"].iter().any(|k| u.contains(k)) {
            "LMP3"
        } else if u.contains("ORECA") || u.contains("LMP2") || u.contains("07") && u.contains("GIBSON") {
            "LMP2"
        } else if ["499P", "963", "9X8", "GR010", "TS050", "V-SERIES", "M HYBRID", "A424", "SC63", "VALKYRIE", "GMR", "TIPO", "SCG"]
            .iter()
            .any(|k| u.contains(k))
            && !u.contains("GT")
        {
            "Hyper"
        } else {
            "GT3"
        };
        c.insert(cls);
    }
    c.into_iter().collect::<Vec<_>>().join(" · ")
}

pub fn browser_ui(
    mut contexts: EguiContexts,
    mut b: ResMut<Browser>,
    mut pending: ResMut<crate::Pending>,
    loaded: Option<Res<crate::Loaded>>,
    keys: Res<ButtonInput<KeyCode>>,
    job: Res<crate::export::RenderJob>,
) {
    // while Blender renders the studio unloads its scene: that isn't "no replay open"
    if job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let ctx = contexts.ctx_mut();
    if !b.scanning {
        rescan(&mut b);
    }
    let nothing_loaded = loaded.is_none();
    if keys.just_pressed(KeyCode::KeyO) && !ctx.wants_keyboard_input() {
        b.open = !b.open;
    }
    if !nothing_loaded {
        egui::Area::new(egui::Id::new("replays_btn"))
            .anchor(egui::Align2::LEFT_TOP, [8.0, 8.0])
            .show(ctx, |ui| {
                if ui.button("📂 Replays  [O]").on_hover_text("Open the replay browser: pick an LMU replay to load (O)").clicked() {
                    b.open = !b.open;
                }
            });
    }
    if !(b.open || nothing_loaded) {
        return;
    }
    let mut open = true;
    let mut win = egui::Window::new("📂 Replays")
        .default_size([760.0, 520.0])
        .collapsible(false)
        .resizable(true);
    if nothing_loaded {
        win = win.anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]);
    } else {
        win = win.open(&mut open);
    }
    let mut pick = None;
    win.show(ctx, |ui| {
        let Some(dir) = b.dir.clone() else {
            ui.label("Couldn't find the LMU replay folder. Drop a .Vcr on the window instead.");
            return;
        };
        ui.horizontal(|ui| {
            ui.label("🔍");
            ui.add(egui::TextEdit::singleline(&mut b.filter).hint_text("track or name").desired_width(220.0)).on_hover_text("Filter the replay list by track or driver name");
            for s in [None, Some("Practice"), Some("Qualifying"), Some("Race")] {
                let label = s.unwrap_or("All");
                if ui.selectable_label(b.session_filter == s, label).on_hover_text("Show only replays from this kind of session").clicked() {
                    b.session_filter = s;
                }
            }
            if ui.button("⟳").on_hover_text("Rescan the folder").clicked() {
                rescan(&mut b);
            }
        });
        ui.label(egui::RichText::new(dir.display().to_string()).small().weak());
        ui.separator();
        let filter = b.filter.to_lowercase();
        let sf = b.session_filter;
        let entries = b.entries.lock().unwrap().clone();
        let shown: Vec<&Entry> = entries
            .iter()
            .filter(|e| sf.is_none_or(|s| e.session == s))
            .filter(|e| filter.is_empty() || e.name.to_lowercase().contains(&filter))
            .collect();
        let row_h = 22.0;
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, row_h, shown.len(), |ui, range| {
            egui::Grid::new("replay_grid").striped(true).num_columns(6).min_row_height(row_h).show(ui, |ui| {
                for e in &shown[range] {
                    let (len, cars, cls) = match &e.info {
                        Some(Ok(s)) => (
                            format!("{}{}", fmt_len(s.duration()), if s.truncated { " ⚠" } else { "" }),
                            if s.drivers > 0 { s.drivers.to_string() } else { "–".into() },
                            classes(&s.vehicles),
                        ),
                        Some(Err(_)) => ("unreadable".into(), "–".into(), String::new()),
                        None => ("…".into(), "…".into(), String::new()),
                    };
                    let color = match e.session {
                        "Race" => egui::Color32::from_rgb(230, 90, 80),
                        "Qualifying" => egui::Color32::from_rgb(230, 190, 70),
                        "Practice" => egui::Color32::from_rgb(110, 170, 230),
                        _ => egui::Color32::GRAY,
                    };
                    if ui.add(egui::Button::new(&e.track).frame(false)).on_hover_text(&e.name).clicked() {
                        pick = Some(e.path.clone());
                    }
                    ui.colored_label(color, e.session);
                    ui.label(len);
                    ui.label(format!("{cars} cars"));
                    ui.label(egui::RichText::new(cls).small());
                    ui.label(
                        egui::RichText::new(format!("{} · {:.0} MB", fmt_age(e.modified), e.size as f64 / 1e6))
                            .small()
                            .weak(),
                    );
                    ui.end_row();
                }
            });
        });
    });
    if let Some(p) = pick {
        pending.0 = Some(p);
        b.open = false;
    } else if !open {
        b.open = false;
    }
}

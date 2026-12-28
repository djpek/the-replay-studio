//! 📁 Folders: where the car and track models, the game and the extracted game files are.
//! The code comes from git, the models don't (they're big, and the game's), so on a new PC
//! the models folder is copied over by hand and picked once. It's saved in
//! ~/.config/lmu-replay-studio/places.json. Everything in the studio and its tools looks in
//! <repo>/models, so what the picked folder has and the repo doesn't is linked in there.
//! At every start `check` looks for what's missing and says what each thing is for.

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const GAME: &str = "steamapps/common/Le Mans Ultimate";

/// Empty = find it yourself.
#[derive(Serialize, Deserialize, Default, Clone, PartialEq)]
#[serde(default)]
pub struct Places {
    /// the models folder copied from another PC (empty: they're in the repo already)
    pub models: String,
    /// the Le Mans Ultimate folder in Steam
    pub game: String,
    /// the extracted game files (lmu-analysis), only for Blender renders
    pub assets: String,
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| ".".into())
}

fn cfg() -> PathBuf {
    home().join(".config/lmu-replay-studio/places.json")
}

fn full(p: &str) -> PathBuf {
    match p.trim().strip_prefix("~/") {
        Some(r) => home().join(r),
        None => PathBuf::from(p.trim()),
    }
}

impl Places {
    pub fn load() -> Self {
        std::fs::read(cfg()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }
    fn save(&self) -> std::io::Result<()> {
        let p = cfg();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, serde_json::to_string_pretty(self).unwrap_or_default())
    }
}

/// Every Steam library's copy of the game, the usual one first.
fn find_game(steams: &[PathBuf]) -> Option<PathBuf> {
    for s in steams {
        let mut libs = vec![s.clone()];
        if let Ok(t) = std::fs::read_to_string(s.join("steamapps/libraryfolders.vdf")) {
            // "path"   "/mnt/games/SteamLibrary"
            libs.extend(t.lines().filter(|l| l.trim_start().starts_with("\"path\"")).filter_map(|l| l.split('"').nth(3)).map(PathBuf::from));
        }
        if let Some(g) = libs.into_iter().map(|l| l.join(GAME)).find(|g| g.is_dir()) {
            return Some(g);
        }
    }
    None
}

fn steams() -> Vec<PathBuf> {
    let h = home();
    [".steam/debian-installation", ".local/share/Steam", ".steam/steam", ".var/app/com.valvesoftware.Steam/.local/share/Steam"].iter().map(|s| h.join(s)).collect()
}

/// The Le Mans Ultimate folder (`init` has put it in LMU_DIR).
pub fn game_dir() -> PathBuf {
    std::env::var_os("LMU_DIR").map(PathBuf::from).unwrap_or_else(|| home().join(".steam/debian-installation").join(GAME))
}

/// The extracted game files (`init` has put it in LMU_ASSETS).
pub fn assets_dir() -> PathBuf {
    std::env::var_os("LMU_ASSETS").map(PathBuf::from).unwrap_or_else(|| home().join("lmu-analysis"))
}

/// First thing in main, before any thread: the tools and Blender get the folders as LMU_DIR and LMU_ASSETS.
pub fn init() {
    let p = Places::load();
    if std::env::var_os("LMU_DIR").is_none() {
        let g = if p.game.trim().is_empty() { find_game(&steams()) } else { Some(full(&p.game)) };
        if let Some(g) = g {
            std::env::set_var("LMU_DIR", g);
        }
    }
    if std::env::var_os("LMU_ASSETS").is_none() && !p.assets.trim().is_empty() {
        std::env::set_var("LMU_ASSETS", full(&p.assets));
    }
    if !p.models.trim().is_empty() && std::env::var_os("LMU_STUDIO_MODELS").is_none() {
        if let Err(e) = link_models(&full(&p.models), &crate::models_dir()) {
            eprintln!("models folder {}: {e}", p.models);
        }
    }
}

/// The folder with lmu/index.json in it: the one picked, or its models/ when the whole project was picked.
fn models_root(p: &Path) -> Option<PathBuf> {
    [p.to_path_buf(), p.join("models")].into_iter().find(|d| d.join("lmu/index.json").is_file())
}

/// Links what `from` has and `to` hasn't. Real files in `to` are never touched. Returns how many links it made.
fn link_models(from: &Path, to: &Path) -> Result<usize, String> {
    if !from.is_dir() {
        return Err("isn't there. Is the drive plugged in?".into());
    }
    let from = models_root(from).ok_or("isn't a models folder: it has no lmu/index.json")?;
    let (a, b) = (std::fs::canonicalize(&from).map_err(|e| e.to_string())?, std::fs::canonicalize(to).map_err(|e| e.to_string())?);
    if a == b {
        return Ok(0);
    }
    if a.starts_with(&b) || b.starts_with(&a) {
        return Err("overlaps the project's own models folder".into());
    }
    let mut n = 0;
    link_dir(&a, &b, &mut n).map_err(|e| e.to_string())?;
    Ok(n)
}

fn link_dir(from: &Path, to: &Path, n: &mut usize) -> std::io::Result<()> {
    for e in std::fs::read_dir(from)?.flatten() {
        let (src, dst) = (e.path(), to.join(e.file_name()));
        match std::fs::symlink_metadata(&dst) {
            Err(_) => {}
            // a link from before, to a folder that was moved or isn't the one picked now
            Ok(m) if m.file_type().is_symlink() => {
                if std::fs::read_link(&dst).is_ok_and(|l| l == src) {
                    continue;
                }
                std::fs::remove_file(&dst)?;
            }
            Ok(m) if m.is_dir() && src.is_dir() => {
                link_dir(&src, &dst, n)?;
                continue;
            }
            Ok(_) => continue,
        }
        std::os::unix::fs::symlink(&src, &dst)?;
        *n += 1;
    }
    Ok(())
}

/// The lists in models/lmu name the extracted files by the full path they had on the PC that made them.
pub fn fix_paths(text: &str, assets: &Path) -> String {
    const KEY: &str = "/lmu-analysis/";
    let to = assets.to_string_lossy();
    let (mut out, mut rest) = (String::with_capacity(text.len()), text);
    while let Some(i) = rest.find(KEY) {
        match rest[..i].rfind('"') {
            Some(q) if rest[q + 1..].starts_with('/') => {
                out.push_str(&rest[..=q]);
                out.push_str(&to);
                out.push('/');
            }
            _ => out.push_str(&rest[..i + KEY.len()]),
        }
        rest = &rest[i + KEY.len()..];
    }
    out.push_str(rest);
    out
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Use {
    Live,
    Render,
    Extra,
}

impl Use {
    fn label(self) -> &'static str {
        match self {
            Use::Live => "Needed for the live view",
            Use::Render => "Needed for Blender renders",
            Use::Extra => "Nice to have",
        }
    }
}

#[derive(Clone)]
pub struct Item {
    pub name: String,
    pub ok: bool,
    pub of: Use,
    /// where it is, or what to do about it
    pub note: String,
}

fn some(names: &[String]) -> String {
    let n = names.len();
    let s = names.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
    if n > 4 { format!("{s} and {} more", n - 4) } else { s }
}

/// Everything the studio needs that isn't in git. Only looks whether files are there: no reading, so it's quick.
pub(crate) fn check(lmu: &crate::LmuAssets) -> Vec<Item> {
    let m = crate::models_dir();
    let mut v = vec![];
    let mut add = |name: &str, ok: bool, of: Use, good: String, bad: &str| v.push(Item { name: name.into(), ok, of, note: if ok { good } else { bad.into() } });
    let pick = "Make them on this PC from the installed game, or copy the models folder from your other PC";
    let list = m.join("lmu/index.json").is_file();
    add("Car and track list", list, Use::Live, format!("{} tracks, {} liveries", lmu.tracks.len(), lmu.vehicles.len()), pick);
    if list {
        let (tr, cars) = (lmu.missing_tracks(), lmu.missing_cars());
        add("Track models", tr.is_empty(), Use::Live, "all there".into(), &format!("missing: {}. Copy models/lmu/tracks again", some(&tr)));
        add("Car models", cars.is_empty(), Use::Live, "all there".into(), &format!("missing: {}. Copy models/lmu/bases again", some(&cars)));
    }
    let full_dir = |d: &str| std::fs::read_dir(m.join(d)).is_ok_and(|mut r| r.next().is_some());
    for (name, d, of) in [
        ("Liveries", "lmu/liveries", Use::Live),
        ("Engine sounds", "lmu/audio", Use::Extra),
        ("Dash screens", "lmu/dash", Use::Extra),
        ("Trees, grass and ground", "pbr", Use::Render),
        ("Land around the tracks", "terrain", Use::Render),
        ("Skies", "hdri", Use::Render),
    ] {
        add(name, full_dir(d), of, format!("models/{d}"), &format!("models/{d} isn't there. It comes with the kit, or copy it from your other PC"));
    }
    let g = game_dir();
    add("Le Mans Ultimate", g.is_dir(), Use::Extra, g.display().to_string(), "Not found in Steam. Replays from anywhere else still open. Pick its folder if it's installed somewhere unusual");
    let bl = crate::export::find_blender();
    add("Blender", bl.is_some(), Use::Render, bl.map(|b| b.display().to_string()).unwrap_or_default(), "Not found. Install it from Steam or blender.org");
    let a = assets_dir();
    if list {
        let gone = lmu.missing_originals();
        add(
            "Extracted game files",
            gone.is_empty(),
            Use::Render,
            a.display().to_string(),
            &if a.is_dir() { format!("{} has no {}", a.display(), some(&gone)) } else { format!("{} isn't there. Copy the lmu-analysis folder too and pick it, the full-detail cars and tracks are in it", a.display()) },
        );
    }
    v.sort_by_key(|i| i.of);
    v
}

/// `lmu-studio --check`: the list in the terminal, without opening the studio.
pub(crate) fn report(lmu: &crate::LmuAssets) -> bool {
    let v = check(lmu);
    let mut last = None;
    for i in &v {
        if last != Some(i.of) {
            println!("\n{}", i.of.label());
            last = Some(i.of);
        }
        println!("  {} {:<26} {}", if i.ok { "ok     " } else { "MISSING" }, i.name, i.note);
    }
    let n = v.iter().filter(|i| !i.ok).count();
    let listed = crate::models_dir().join("lmu/index.json").is_file();
    println!("\n{}", if n == 0 { "Everything is there.".into() } else { format!("{n} missing. Folders can be picked in the studio (⚙ Settings, 📁 Folders){}", if listed { "" } else { ", or the models folder here: ./lmu-studio --models /path/to/models" }) });
    !v.iter().any(|i| !i.ok && i.of == Use::Live)
}

/// `lmu-studio --models DIR`: remembers the folder and links it in.
pub fn set_models(dir: &str) -> Result<usize, String> {
    let d = std::path::absolute(full(dir)).map_err(|e| e.to_string())?;
    let n = link_models(&d, &crate::models_dir()).map_err(|e| format!("{} {e}", d.display()))?;
    let mut p = Places::load();
    p.models = d.display().to_string();
    p.save().map_err(|e| e.to_string())?;
    Ok(n)
}

#[derive(Resource)]
pub struct PlacesUi {
    pub open: bool,
    p: Places,
    items: Vec<Item>,
    said: String,
}

impl PlacesUi {
    /// Opens by itself when something the live view needs is missing (with no models at all the 🔧 Models window does).
    pub(crate) fn new(lmu: &crate::LmuAssets) -> Self {
        let items = check(lmu);
        for i in items.iter().filter(|i| !i.ok) {
            warn!("missing: {} ({}): {}", i.name, i.of.label(), i.note);
        }
        Self { open: items.iter().any(|i| !i.ok && i.of == Use::Live) && crate::models_dir().join("lmu/index.json").is_file(), p: Places::load(), items, said: String::new() }
    }
    pub(crate) fn recheck(&mut self) {
        self.items = check(&crate::LmuAssets::load());
    }
    pub fn missing(&self) -> usize {
        self.items.iter().filter(|i| !i.ok).count()
    }
}

pub(crate) fn browse(at: &str) -> Option<String> {
    let mut c = std::process::Command::new("zenity");
    c.args(["--file-selection", "--directory", "--title=Pick the folder"]);
    if !at.is_empty() {
        c.arg(format!("--filename={}/", full(at).display()));
    }
    let o = c.output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

pub(crate) fn places_ui(mut contexts: EguiContexts, mut ui_: ResMut<PlacesUi>, capture: Res<crate::Capture>) {
    if capture.clean || !ui_.open {
        return;
    }
    let ctx = contexts.ctx_mut();
    let mut open = true;
    let s = &mut *ui_;
    egui::Window::new("📁 Folders").open(&mut open).default_width(520.0).max_width(640.0).vscroll(true).show(ctx, |ui| {
        let no_models = !crate::models_dir().join("lmu/index.json").is_file();
        let found = (game_dir().display().to_string(), assets_dir().display().to_string());
        for (name, v, hint, tip) in [
            ("Models folder", &mut s.p.models, if no_models { "pick the copied models folder" } else { "in the project already" }.to_string(), "The models folder copied from your other PC. It can stay on another drive, it isn't copied again"),
            ("Le Mans Ultimate", &mut s.p.game, found.0, "Only when it isn't found by itself"),
            ("Extracted game files", &mut s.p.assets, found.1, "The lmu-analysis folder. Only Blender renders need it"),
        ] {
            ui.horizontal(|ui| {
                ui.add_sized([130.0, 20.0], egui::Label::new(name)).on_hover_text(tip);
                ui.add(egui::TextEdit::singleline(v).hint_text(hint).desired_width(300.0));
                if ui.button("Browse").clicked() {
                    if let Some(d) = browse(v) {
                        *v = d;
                    }
                }
            });
        }
        if ui.add_enabled(s.p != Places::load(), egui::Button::new("Save")).clicked() {
            let linked = if s.p.models.trim().is_empty() { Ok(0) } else { link_models(&full(&s.p.models), &crate::models_dir()) };
            s.said = match linked.and_then(|n| s.p.save().map(|_| n).map_err(|e| e.to_string())) {
                Ok(_) => "Saved. Close the studio and open it again to use them.".into(),
                Err(e) => format!("Not saved: the models folder {e}"),
            };
        }
        if !s.said.is_empty() {
            ui.label(&s.said);
        }
        ui.separator();
        let n = s.items.iter().filter(|i| !i.ok).count();
        ui.heading(if n == 0 { "Everything is there".into() } else { format!("{n} missing") });
        let mut last = None;
        for i in &s.items {
            if last != Some(i.of) {
                ui.add_space(4.0);
                ui.strong(i.of.label());
                last = Some(i.of);
            }
            ui.horizontal_wrapped(|ui| {
                let (t, c) = if i.ok { ("✔", egui::Color32::from_rgb(110, 200, 120)) } else { ("✖", egui::Color32::from_rgb(240, 110, 90)) };
                ui.colored_label(c, t);
                ui.label(&i.name);
                if i.ok {
                    ui.weak(&i.note);
                } else {
                    ui.colored_label(egui::Color32::from_gray(190), &i.note);
                }
            });
        }
    });
    s.open = open;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(n: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lmu_places_{n}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(p: PathBuf, t: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, t).unwrap();
    }

    #[test]
    fn links_only_what_the_repo_lacks() {
        let d = tmp("link");
        let (a, b) = (d.join("usb/models"), d.join("repo/models"));
        put(a.join("lmu/index.json"), "{}");
        put(a.join("lmu/bases/car.lite.glb"), "car");
        put(a.join("lmu/mic_eq.json"), "old");
        put(a.join("pbr/tree"), "tree");
        put(b.join("lmu/mic_eq.json"), "from git");
        put(b.join("cars.txt"), "x");
        // the whole project can be picked too
        assert_eq!(link_models(&d.join("usb"), &b), Ok(3));
        assert_eq!(std::fs::read_to_string(b.join("lmu/bases/car.lite.glb")).unwrap(), "car");
        assert_eq!(std::fs::read_to_string(b.join("lmu/mic_eq.json")).unwrap(), "from git");
        assert_eq!(link_models(&a, &b), Ok(0));
        // moved to another drive: the links follow
        std::fs::rename(d.join("usb"), d.join("disk")).unwrap();
        assert!(link_models(&a, &b).is_err());
        assert_eq!(link_models(&d.join("disk/models"), &b), Ok(3));
        assert_eq!(std::fs::read_to_string(b.join("pbr/tree")).unwrap(), "tree");
        assert_eq!(link_models(&b, &b), Ok(0));
        assert!(link_models(&d.join("repo/models/lmu"), &b).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn paths_from_another_pc() {
        let t = r#"{"a":"/home/me/lmu-analysis/x/y.glb","b":"see lmu-analysis","c":"/lmu-analysis/z"}"#;
        assert_eq!(fix_paths(t, Path::new("/mnt/usb/files")), r#"{"a":"/mnt/usb/files/x/y.glb","b":"see lmu-analysis","c":"/mnt/usb/files/z"}"#);
        assert_eq!(fix_paths(t.split(",\"c").next().unwrap(), Path::new("/home/me/lmu-analysis")), t.split(",\"c").next().unwrap());
    }

    #[test]
    fn finds_the_game_in_another_library() {
        let d = tmp("steam");
        let lib = d.join("games lib");
        std::fs::create_dir_all(lib.join(GAME)).unwrap();
        put(d.join("steam/steamapps/libraryfolders.vdf"), &format!("\"libraryfolders\"\n{{\n\t\"1\"\n\t{{\n\t\t\"path\"\t\t\"{}\"\n\t}}\n}}\n", lib.display()));
        assert_eq!(find_game(&[d.join("none"), d.join("steam")]), Some(lib.join(GAME)));
        assert_eq!(find_game(&[d.join("none")]), None);
        std::fs::remove_dir_all(d).unwrap();
    }
}

//! The 🔧 Models window: the cars and tracks made on this PC out of its own installed game, by
//! tools/build_models.py. It needs the small kit from the PC that has the models already (tools/make_kit.py); the kit has
//! parts of the game in it, so it's never in here or in git, only looked for on USB sticks and in the home folder.
//! It runs on its own: closing the studio doesn't stop it, and the next studio picks it up again.

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use std::collections::BTreeSet;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn cache() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into())).join(".cache/lmu-replay-studio")
}

fn is_kit(d: &Path) -> bool {
    d.join("kit.json").is_file() && d.join("pipeline").is_dir()
}

/// The kit used last, else one lying in a usual place: these folders themselves or anything directly in them.
fn find_kit(last: Option<PathBuf>, places: &[PathBuf]) -> Option<PathBuf> {
    if let Some(k) = last.filter(|k| is_kit(k)) {
        return Some(k);
    }
    places.iter().find_map(|p| {
        if is_kit(p) {
            return Some(p.clone());
        }
        let mut v: Vec<PathBuf> = std::fs::read_dir(p).ok()?.flatten().map(|e| e.path()).filter(|d| is_kit(d)).collect();
        v.sort();
        v.into_iter().next()
    })
}

fn usual_places() -> Vec<PathBuf> {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into()));
    let user = std::env::var("USER").unwrap_or_default();
    let mut v = vec![];
    // every plugged in stick and drive
    for m in [format!("/media/{user}"), format!("/run/media/{user}"), "/mnt".into()] {
        v.extend(std::fs::read_dir(m).into_iter().flatten().flatten().map(|e| e.path()));
    }
    // on the PC that has everything, a kit can lie with the extracted game files
    v.extend([crate::places::assets_dir(), home.join("Downloads"), home.join("Documents"), home.join("Desktop"), home]);
    v
}

fn last_kit() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("HOME")?).join(".config/lmu-replay-studio/kit.json");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
    v.get("kit")?.as_str().map(PathBuf::from)
}

/// Is that process still our build? (a number can be somebody else's by now)
fn alive(pid: u32) -> bool {
    let running = std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.rsplit(") ").next().unwrap_or("Z").starts_with('Z'));
    running && std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|c| String::from_utf8_lossy(&c).contains("build_models.py"))
}

#[derive(Default, Debug, PartialEq)]
struct Progress {
    done: usize,
    of: usize,
    now: String,
    failed: Vec<String>,
    /// what it said last, when that isn't a car or track
    said: String,
}

/// Reads the tool's own lines: "[3/57] Name ... 7 liveries, 2.3 min (about 90 min left)"
fn read_log(t: &str) -> Progress {
    let mut p = Progress::default();
    for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !(l.contains(": images ") && !l.starts_with('['))) {
        let head = l.strip_prefix('[').and_then(|r| r.split_once("] ")).and_then(|(n, rest)| {
            let (i, of) = n.split_once('/')?;
            Some((i.parse::<usize>().ok()?, of.parse::<usize>().ok()?, rest))
        });
        if let Some((i, of, rest)) = head {
            let name = rest.split(" ...").next().unwrap_or(rest);
            (p.done, p.of, p.now, p.said) = (i - 1, of, name.replace('_', " "), String::new());
        }
        if l.contains("didn't work:") {
            if !p.now.is_empty() && !l.starts_with("Done:") {
                p.failed.push(p.now.clone());
            }
        }
        if l.ends_with("min") || l.ends_with("min left)") || l.contains("didn't work:") {
            p.done = (p.done + 1).min(p.of);
            p.said = l.rsplit_once('(').filter(|(_, r)| r.ends_with("left)")).map(|(_, r)| r.trim_end_matches(')').to_string()).unwrap_or_default();
        } else if head.is_none() {
            p.said = l.into();
        }
    }
    p
}

#[derive(Clone, Copy, PartialEq, Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Ok,
    New,
    Updated,
    Damaged,
}

/// A car or track of the installed game and how its model is, as build_models.py --list --json says it.
#[derive(Clone, Debug, serde::Deserialize)]
struct Row {
    kind: String,
    name: String,
    status: Status,
    why: String,
}

type Checking = Arc<Mutex<Option<Result<Vec<Row>, String>>>>;

#[derive(Resource, Default)]
pub struct Make {
    open: bool,
    rows: Vec<Row>,
    picked: BTreeSet<String>,
    checking: Option<Checking>,
    kit: String,
    looked: bool,
    pid: Option<u32>,
    ran: bool,
    ended: bool,
    read: Option<Instant>,
    p: Progress,
    err: String,
}

impl Make {
    fn log() -> PathBuf {
        cache().join("build_models.log")
    }
    fn pidfile() -> PathBuf {
        cache().join("build_models.pid")
    }

    /// (the whole group: Blender and the others it started too)
    fn stop(pid: u32) {
        let _ = Command::new("kill").args(["-TERM", "--", &format!("-{pid}")]).status();
    }

    fn start(&mut self) -> Result<(), String> {
        let e = |x: std::io::Error| x.to_string();
        std::fs::create_dir_all(cache()).map_err(e)?;
        let out = std::fs::File::create(Self::log()).map_err(e)?;
        let py: Vec<String> = ["python3", "-u"].iter().map(|s| s.to_string()).chain([crate::repo_dir().join("tools/build_models.py").display().to_string(), "--kit".into(), self.kit.trim().into()])
            .chain(["--names".to_string()])
            .chain(self.picked.iter().cloned())
            .collect();
        // its own memory scope: in the studio's, Blender and the studio together would run into the studio's cap
        let scope = Command::new("systemd-run").args(["--user", "--scope", "--quiet", "true"]).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
        let mut c = if scope { let mut c = Command::new("systemd-run"); c.args(["--user", "--scope", "--quiet"]).args(&py); c } else { let mut c = Command::new(&py[0]); c.args(&py[1..]); c };
        let child = c.stdin(Stdio::null()).stderr(out.try_clone().map_err(e)?).stdout(out).process_group(0).spawn().map_err(e)?;
        self.pid = Some(child.id());
        std::fs::write(Self::pidfile(), child.id().to_string()).map_err(e)?;
        // somebody has to collect it when it ends
        std::thread::spawn(move || {
            let mut child = child;
            let _ = child.wait();
        });
        (self.ran, self.p, self.read) = (true, Progress::default(), None);
        Ok(())
    }

    fn look(&mut self) {
        if !self.looked {
            self.looked = true;
            self.kit = find_kit(last_kit(), &usual_places()).map(|k| k.display().to_string()).unwrap_or_default();
            // one that an earlier studio started
            self.pid = std::fs::read_to_string(Self::pidfile()).ok().and_then(|s| s.trim().parse().ok()).filter(|p| alive(*p));
            self.ran = self.pid.is_some();
            // comes up by itself when there's nothing to show yet
            self.open = self.ran || !crate::models_dir().join("lmu/index.json").is_file();
            self.check();
        }
        if self.ran && self.read.is_none_or(|t| t.elapsed().as_secs_f32() > 1.0) {
            self.read = Some(Instant::now());
            self.p = read_log(&std::fs::read_to_string(Self::log()).unwrap_or_default());
            if self.pid.is_some_and(|p| !alive(p)) {
                (self.pid, self.ended) = (None, true);
                let _ = std::fs::remove_file(Self::pidfile());
            }
        }
    }

    /// Asks the tool what's installed and how its models are. Takes a second, so not on the drawing thread.
    fn check(&mut self) {
        if self.checking.is_some() {
            return;
        }
        let got = Arc::new(Mutex::new(None));
        self.checking = Some(got.clone());
        std::thread::spawn(move || {
            let r = Command::new("python3").arg(crate::repo_dir().join("tools/build_models.py")).args(["--list", "--json"]).stdin(Stdio::null()).output();
            let r = match r {
                Ok(o) if o.status.success() => serde_json::from_slice::<Vec<Row>>(&o.stdout).map_err(|e| e.to_string()),
                Ok(o) => {
                    let t = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                    Err(t.trim().lines().last().unwrap_or("the check stopped").to_string())
                }
                Err(e) => Err(e.to_string()),
            };
            if let Ok(mut g) = got.lock() {
                *g = Some(r);
            }
        });
    }

    fn collect(&mut self) {
        let Some(r) = self.checking.as_ref().and_then(|c| c.lock().ok()?.take()) else { return };
        self.checking = None;
        match r {
            Ok(rows) => {
                self.picked = if self.ran {
                    // what was asked for and isn't there yet stays ticked, so Make goes on with just that
                    rows.iter().filter(|r| r.status != Status::Ok && self.picked.contains(&r.name)).map(|r| r.name.clone()).collect()
                } else {
                    // new and damaged ones come ticked. Updated ones don't: after a game update that's nearly all of them, a whole night
                    rows.iter().filter(|r| matches!(r.status, Status::New | Status::Damaged)).map(|r| r.name.clone()).collect()
                };
                (self.rows, self.err) = (rows, String::new());
            }
            Err(e) => self.err = format!("Couldn't check: {e}"),
        }
    }

    fn count(&self, s: Status) -> usize {
        self.rows.iter().filter(|r| r.status == s).count()
    }

    fn progress(&mut self, ui: &mut egui::Ui, pid: u32) {
        ui.heading("Making models");
        let f = if self.p.of > 0 { self.p.done as f32 / self.p.of as f32 } else { 0.0 };
        ui.add(egui::ProgressBar::new(f).text(if self.p.of > 0 { format!("{} of {}", self.p.done, self.p.of) } else { "starting".into() }));
        ui.label(if self.p.now.is_empty() { self.p.said.clone() } else if self.p.said.is_empty() { self.p.now.clone() } else { format!("{}, {}", self.p.now, self.p.said) });
        if ui.button("Stop").on_hover_text("What's made stays. Making models again goes on from there").clicked() {
            Self::stop(pid);
        }
        ui.weak("You can close the studio, it goes on by itself. It waits while the game is running.");
        ui.ctx().request_repaint_after(std::time::Duration::from_secs(1));
    }

    fn result(&self, ui: &mut egui::Ui) {
        if self.p.said.is_empty() && self.p.of > self.p.done {
            ui.label(format!("Stopped at {} of {}.", self.p.done, self.p.of));
        }
        if !self.p.said.is_empty() {
            ui.label(&self.p.said);
        }
        if !self.p.failed.is_empty() {
            ui.colored_label(RED, format!("Didn't work: {}", self.p.failed.join(", ")));
        }
        if self.p.done > self.p.failed.len() {
            ui.strong("Close the studio and open it again to use the new models.");
        }
    }

    /// `needed`: there are no models at all yet. Returns true when the Folders window is asked for.
    fn ui(&mut self, ui: &mut egui::Ui, needed: bool) -> bool {
        let mut folders = false;
        if let Some(pid) = self.pid {
            self.progress(ui, pid);
            return false;
        }
        if self.ran {
            self.result(ui);
            ui.separator();
        }
        if needed {
            ui.label("The cars and tracks are made here, out of the Le Mans Ultimate on this PC. Nothing big has to be copied over.");
            folders = ui.button("I have a copied models folder").clicked();
            ui.add_space(4.0);
        }
        ui.horizontal(|ui| {
            let (n, u, d) = (self.count(Status::New), self.count(Status::Updated), self.count(Status::Damaged));
            if self.rows.is_empty() {
                ui.label(if self.checking.is_some() { "Looking at the game and the models..." } else { "Nothing found yet." });
            } else if n + u + d == 0 {
                ui.colored_label(GREEN, "Everything is made and up to date");
            } else {
                let t: Vec<String> = [(n, "new"), (u, "changed by a game update"), (d, "damaged")].iter().filter(|(n, _)| *n > 0).map(|(n, t)| format!("{n} {t}")).collect();
                ui.label(t.join(", "));
            }
            if ui.add_enabled(self.checking.is_none(), egui::Button::new("Look again")).clicked() {
                if !is_kit(Path::new(self.kit.trim())) {
                    self.kit = find_kit(last_kit(), &usual_places()).map(|k| k.display().to_string()).unwrap_or_default();
                }
                self.check();
            }
        });
        if !self.rows.is_empty() {
            ui.horizontal(|ui| {
                ui.label("Tick");
                for (t, s) in [("new", Status::New), ("updated", Status::Updated), ("damaged", Status::Damaged)] {
                    if ui.add_enabled(self.count(s) > 0, egui::Button::new(t)).clicked() {
                        self.picked.extend(self.rows.iter().filter(|r| r.status == s).map(|r| r.name.clone()));
                    }
                }
                if ui.button("all").clicked() {
                    self.picked = self.rows.iter().map(|r| r.name.clone()).collect();
                }
                if ui.button("none").clicked() {
                    self.picked.clear();
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().max_height(320.0).auto_shrink([false, true]).show(ui, |ui| {
                for (kind, title) in [("car", "Cars"), ("track", "Tracks")] {
                    ui.strong(title);
                    for r in self.rows.iter().filter(|r| r.kind == kind) {
                        ui.horizontal(|ui| {
                            let mut on = self.picked.contains(&r.name);
                            if ui.checkbox(&mut on, r.name.replace('_', " ")).changed() {
                                if on {
                                    self.picked.insert(r.name.clone());
                                } else {
                                    self.picked.remove(&r.name);
                                }
                            }
                            match r.status {
                                Status::Ok => ui.weak("up to date"),
                                Status::New => ui.colored_label(BLUE, "not made yet"),
                                Status::Updated => ui.colored_label(AMBER, "the game updated it"),
                                Status::Damaged => ui.colored_label(RED, "damaged").on_hover_text(&r.why),
                            };
                        });
                    }
                    ui.add_space(6.0);
                }
            });
            ui.separator();
        }
        ui.horizontal(|ui| {
            ui.label("Kit folder").on_hover_text("The small folder made on the PC that has the models already, with: python3 tools/make_kit.py FOLDER");
            ui.add(egui::TextEdit::singleline(&mut self.kit).hint_text("lmu-model-kit").desired_width(300.0));
            if ui.button("Browse").clicked() {
                if let Some(d) = crate::places::browse(&self.kit) {
                    self.kit = d;
                }
            }
        });
        let kit = is_kit(Path::new(self.kit.trim()));
        ui.horizontal(|ui| {
            let n = self.picked.len();
            if ui.add_enabled(kit && n > 0, egui::Button::new(match n { 0 => "Make models".into(), 1 => "Make 1 model".into(), n => format!("Make {n} models") })).clicked() {
                self.err = self.start().err().map(|e| format!("Couldn't start: {e}")).unwrap_or_default();
            }
            if !kit {
                ui.label(if self.kit.trim().is_empty() { "Plug in the USB stick with the kit, or pick its folder." } else { "That folder isn't a kit." });
            } else if n > 0 {
                let tracks = self.rows.iter().filter(|r| r.kind == "track" && self.picked.contains(&r.name)).count();
                ui.weak(takes(n - tracks, tracks));
            }
        });
        if !self.err.is_empty() {
            ui.colored_label(RED, &self.err);
        }
        folders
    }
}

/// How long that many take, roughly: a car 5 minutes, a track 10.
fn takes(cars: usize, tracks: usize) -> String {
    let m = cars * 5 + tracks * 10;
    if m < 90 { format!("about {m} minutes") } else { format!("about {} hours", (m + 30) / 60) }
}

const RED: egui::Color32 = egui::Color32::from_rgb(240, 110, 90);
const GREEN: egui::Color32 = egui::Color32::from_rgb(110, 200, 120);
const AMBER: egui::Color32 = egui::Color32::from_rgb(235, 180, 90);
const BLUE: egui::Color32 = egui::Color32::from_rgb(120, 175, 240);

/// The 🔧 Models button, left of 📂 Replays, and its window.
pub(crate) fn models_ui(mut contexts: EguiContexts, mut m: ResMut<Make>, mut places: ResMut<crate::places::PlacesUi>, capture: Res<crate::Capture>, job: Res<crate::export::RenderJob>) {
    if capture.clean || job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let ctx = contexts.ctx_mut();
    let m = &mut *m;
    m.look();
    m.collect();
    if std::mem::take(&mut m.ended) {
        m.check();
        places.recheck();
    }
    let fix = m.count(Status::New) + m.count(Status::Damaged);
    egui::Area::new(egui::Id::new("models_btn")).anchor(egui::Align2::LEFT_TOP, [8.0, 8.0]).show(ctx, |ui| {
        let t = egui::RichText::new(if m.pid.is_some() { "⏳ Models" } else { "🔧 Models" });
        let t = if fix > 0 { t.color(AMBER) } else { t };
        if ui.add(egui::Button::new(t).selected(m.open)).on_hover_text("Make the cars and tracks: new ones, ones a game update changed, or damaged ones").clicked() {
            m.open = !m.open;
            if m.open && m.pid.is_none() {
                m.check();
            }
        }
    });
    if !m.open {
        return;
    }
    let needed = !crate::models_dir().join("lmu/index.json").is_file();
    let mut open = true;
    let mut folders = false;
    egui::Window::new("🔧 Models").open(&mut open).default_pos([8.0, 44.0]).default_width(460.0).max_width(560.0).show(ctx, |ui| folders = m.ui(ui, needed));
    if m.checking.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
    }
    m.open = open;
    places.open |= folders;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_tool() {
        let t = "57 to make, in /x\n[1/57] Genesis_GMR001_2026 ... /x/G.glb: images 113 MB -> 7 MB\n7 liveries, 2.3 min (about 90 min left)\n[2/57] Cadillac_V-lmdh_2023 ... ";
        let p = read_log(t);
        assert_eq!((p.done, p.of, p.now.as_str()), (1, 57, "Cadillac V-lmdh 2023"));
        let p = read_log(&format!("{t}didn't work: 3 parts didn't come through. Details: /x/C.log\n"));
        assert_eq!((p.done, p.failed), (2, vec!["Cadillac V-lmdh 2023".to_string()]));
        assert_eq!(read_log("[1/2] A_1 ... \n/x/A.glb: images 65 MB -> 7 MB\n").said, "");
        let p = read_log(&format!("{t}24 liveries, 4.0 min\nDone: 2 made\n"));
        assert_eq!((p.done, p.said.as_str()), (2, "Done: 2 made"));
        assert_eq!(read_log("Needs Blender: from Steam or blender.org\n").said, "Needs Blender: from Steam or blender.org");
    }

    #[test]
    fn reads_the_list() {
        let r: Vec<Row> = serde_json::from_str(r#"[{"kind": "car", "name": "A_1", "status": "updated", "why": ""}, {"kind": "track", "name": "B", "status": "damaged", "why": "B.lite.glb is gone"}]"#).unwrap();
        assert_eq!((r[0].status, r[1].status, r[1].why.as_str()), (Status::Updated, Status::Damaged, "B.lite.glb is gone"));
        assert_eq!((takes(3, 1), takes(34, 18)), ("about 25 minutes".to_string(), "about 6 hours".to_string()));
    }

    #[test]
    fn finds_a_kit_on_a_stick() {
        let d = std::env::temp_dir().join(format!("lmu_kit_{}", std::process::id()));
        let k = d.join("STICK/lmu-model-kit");
        std::fs::create_dir_all(k.join("pipeline")).unwrap();
        assert_eq!(find_kit(None, &[d.join("STICK")]), None);
        std::fs::write(k.join("kit.json"), "{}").unwrap();
        assert_eq!(find_kit(None, &[d.join("nope"), d.join("STICK")]), Some(k.clone()));
        assert_eq!(find_kit(Some(d.join("gone")), &[k.clone()]), Some(k));
        std::fs::remove_dir_all(d).unwrap();
    }
}

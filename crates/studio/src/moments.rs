//! 🏁 Moments (top bar): the pit stops and crashes of the loaded replay. One click goes there, another one sets up a camera path that
//! films it: cut by cut, around the car, timed to what happened. tools/moments.py finds them (what a stop mended, what a hit broke).

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::path::{CamPath, Ease, Key, KeyCam};

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Moment {
    pub kind: String,
    pub car: u8,
    pub t: f32,
    /// what to film
    pub t0: f32,
    pub t1: f32,
    pub stands: f32,
    pub goes: f32,
    pub what: Vec<String>,
    pub force: f32,
    pub other: Option<u8>,
}

impl Moment {
    fn pit(&self) -> bool {
        self.kind == "pit"
    }
    fn has(&self, s: &str) -> bool {
        self.what.iter().any(|w| w.starts_with(s))
    }
    fn title(&self) -> String {
        if self.pit() {
            let new: Vec<&str> = [("nose", "nose"), ("tail", "tail"), ("wing", "rear wing"), ("left side", "left side"), ("right side", "right side"), ("tyres", "tyres")].iter().filter(|(k, _)| self.has(k)).map(|(_, n)| *n).collect();
            let mut s = if new.is_empty() { String::new() } else { format!("new {}", new.join(" + ")) };
            for w in self.what.iter().filter_map(|w| w.strip_prefix("suspension ")) {
                s += if s.is_empty() { "" } else { ", " };
                s += w;
                s += " suspension";
            }
            if s.is_empty() {
                s = "fuel".into();
            }
            s
        } else {
            let off: Vec<&str> = self.what.iter().filter(|w| w.ends_with("off")).map(|s| s.as_str()).collect();
            let mut s = if self.force > 4500.0 { "big one" } else if self.force > 1800.0 { "hard hit" } else { "knock" }.to_string();
            let at: Vec<&str> = self.what.iter().filter(|w| !w.ends_with("off")).map(|s| s.as_str()).collect();
            if !at.is_empty() {
                s += &format!(" on the {}", at.join(" and "));
            }
            if !off.is_empty() {
                s += &format!(", {}", off.join(", "));
            }
            s
        }
    }
}

type Found = Arc<Mutex<Option<Result<Vec<Moment>, String>>>>;

#[derive(Resource)]
pub struct Moments {
    pub open: bool,
    tab: u8,
    /// the replay the list belongs to
    of: Option<PathBuf>,
    job: Option<Found>,
    list: Vec<Moment>,
    err: Option<String>,
    pits: bool,
    crashes: bool,
    mine: bool,
    /// the one whose cameras are set up
    set: Option<(u8, f32)>,
    msg: Option<String>,
}

impl Default for Moments {
    fn default() -> Self {
        // (LMU_UI_MOMENTS=1|2 opens it at start: for pictures of the studio)
        let at = std::env::var("LMU_UI_MOMENTS").ok().and_then(|v| v.parse::<u8>().ok());
        Self { open: at.is_some(), tab: at.map_or(0, |v| v.saturating_sub(1)), of: None, job: None, list: Vec::new(), err: None, pits: true, crashes: true, mine: true, set: None, msg: None }
    }
}

fn find(replay: PathBuf) -> Found {
    let slot: Found = Arc::new(Mutex::new(None));
    let out = slot.clone();
    std::thread::spawn(move || {
        let r = std::process::Command::new("nice")
            .args(["-n", "5", "python3"])
            .arg(crate::repo_dir().join("tools/moments.py"))
            .arg(&replay)
            .output()
            .map_err(|e| e.to_string())
            .and_then(|o| serde_json::from_slice::<Vec<Moment>>(&o.stdout).map_err(|_| String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("no answer from tools/moments.py").to_string()));
        *out.lock().unwrap() = Some(r);
    });
    slot
}

fn clock(t: f32) -> String {
    let t = t.max(0.0) as u32;
    if t >= 3600 { format!("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60) } else { format!("{}:{:02}", t / 60, t % 60) }
}

/// Where a car is: its place, and turned only about the vertical (x = its left, y = up, z = forwards).
fn flat_pose(r: &vcr::Replay, car: u8, t: f32) -> Option<(Vec3, Quat)> {
    let s = r.cars.get(&car)?.state_at(t)?;
    let f = crate::rot_to_bevy(s.rot) * Vec3::Z;
    Some((crate::to_bevy(s.pos), Quat::from_rotation_y(f.x.atan2(f.z))))
}

fn at(p: (Vec3, Quat), x: Vec3) -> Vec3 {
    p.0 + p.1 * x
}

fn fov(lens: f32) -> f32 {
    2.0 * (10.125 / lens).atan().to_degrees()
}

fn look(t: f32, eye: Vec3, aim: Vec3, lens: f32, ease: Ease) -> Key {
    let mut k = Key::new(t, &Transform::from_translation(eye).looking_at(aim, Vec3::Y), fov(lens));
    k.ease = ease;
    k
}

fn live(t: f32, r: &vcr::Replay, cam: KeyCam, lens: f32) -> Key {
    // (a live camera's own place isn't used, but the path editor shows the key somewhere: at the car)
    let car = match cam {
        KeyCam::TvCustom { car, .. } | KeyCam::Relative { car, .. } | KeyCam::Tv { car, .. } => car,
        _ => 0,
    };
    let p = flat_pose(r, car, t).unwrap_or_default();
    let mut k = Key::new(t, &Transform::from_translation(at(p, Vec3::new(3.0, 1.6, 6.0))).looking_at(p.0, Vec3::Y), fov(lens));
    k.cam = cam;
    k.ease = Ease::Hold;
    k
}

/// A camera path for a pit stop: beside the lane, along with the car, in front of its box, then round it while they work, and out again.
fn pit_path(r: &vcr::Replay, m: &Moment) -> Option<Vec<Key>> {
    let b = flat_pose(r, m.car, (m.stands + m.goes) / 2.0)?;
    // which side of it the lane is: where it came from and where it went
    let side = |t: f32| flat_pose(r, m.car, t).map(|p| b.1.inverse() * (p.0 - b.0)).filter(|v| v.z.abs() < 90.0).map_or(0.0, |v| v.x);
    let l = if (0..8).map(|i| side(m.stands - 1.0 - i as f32 * 0.5) + side(m.goes + 1.0 + i as f32 * 0.5)).sum::<f32>() >= 0.0 { 1.0 } else { -1.0 };
    let v = |x: f32, y: f32, z: f32| Vec3::new(x * l, y, z);
    let mut keys = Vec::new();
    let tv = |t: f32, pos: Vec3, frame: f32| live(t, r, KeyCam::TvCustom { car: m.car, pos: pos.to_array(), frame }, 40.0);
    // in
    let t = (m.stands - 12.5).max(m.t0);
    if m.stands - t > 7.5 {
        let p = flat_pose(r, m.car, m.stands - 7.5)?;
        keys.push(tv(t, at(p, v(-4.2, 0.8, 5.0)), 2.6));
    }
    let on = Transform::from_translation(v(3.4, 0.6, 3.6)).looking_at(Vec3::new(0.0, 0.3, -0.3), Vec3::Y);
    keys.push(live((m.stands - 7.5).max(m.t0), r, KeyCam::Relative { car: m.car, pos: on.translation.to_array(), rot: on.rotation.to_array() }, 28.0));
    keys.push(tv(m.stands - 3.0, at(b, v(2.2, 1.75, 7.4)), 3.4));
    // while it stands: the views that show what is done, each for a few seconds
    struct View(Vec3, Vec3, Vec3, f32);
    let front = View(v(4.4, 1.6, 7.4), v(4.0, 1.5, 7.0), v(0.0, 0.7, 3.0), 27.0);
    let wide = View(v(8.6, 2.0, 1.2), v(8.4, 1.9, 0.4), v(0.0, 0.7, 0.2), 22.0);
    let rear = View(v(5.2, 1.9, -6.2), v(4.6, 1.7, -5.6), v(-0.2, 0.6, -2.0), 26.0);
    let nose = View(v(-3.0, 1.9, 5.8), v(-2.4, 1.8, 5.4), v(0.2, 0.7, 0.2), 24.0);
    let tail = View(v(3.3, 1.35, -3.7), v(2.9, 1.2, -3.5), v(0.4, 0.45, -1.75), 34.0);
    let wheel = |f: f32, s: f32| View(v(4.2 * s, 1.3, 1.3 + f * 1.4), v(3.7 * s, 1.2, 1.0 + f * 1.4), v(0.9 * s, 0.45, f * 1.6), 34.0);
    let mut views = Vec::new();
    if m.has("nose") {
        views.push(front);
        views.push(wide);
    } else {
        views.push(wide);
        views.push(front);
    }
    if m.has("tail") || m.has("wing") {
        views.push(rear);
        views.push(tail);
    }
    if m.has("tyres") {
        views.push(wheel(1.0, 1.0));
        views.push(wheel(-1.0, 1.0));
    }
    for (w, s) in [("left side", l), ("right side", -l)] {
        if m.has(w) && s > 0.0 {
            views.push(View(v(4.4, 1.5, 1.6), v(4.0, 1.4, 1.2), v(0.8, 0.5, 0.0), 32.0));
        }
    }
    for w in m.what.iter().filter_map(|w| w.strip_prefix("suspension ")) {
        // (the car's left is +x; a wheel at the wall side is filmed over the car's end)
        let s = if w.starts_with("left") { l } else { -l };
        if s > 0.0 {
            views.push(wheel(if w.ends_with("front") { 1.0 } else { -1.0 }, 1.0));
        }
    }
    views.push(nose);
    let len = m.goes - m.stands;
    let n = ((len / 4.0).floor() as usize).clamp(1, views.len());
    let each = len / n as f32;
    let mut t = m.stands;
    for View(a, z, aim, lens) in views.into_iter().take(n) {
        keys.push(look(t + 0.06, at(b, a), at(b, aim), lens, Ease::EaseInOut));
        keys.push(look(t + each - 0.05, at(b, z), at(b, aim), lens, Ease::Hold));
        t += each;
    }
    // and out
    keys.push(tv(m.goes, at(b, v(3.4, 1.5, 8.6)), 3.4));
    let end = (m.goes + 4.0).min(m.t1.max(m.goes + 2.0));
    keys.push(tv(end, at(b, v(3.4, 1.5, 8.6)), 3.4));
    Some(keys)
}

/// A camera path for a crash: the TV camera until just before it, then from where the car came from, then closer.
fn crash_path(r: &vcr::Replay, m: &Moment) -> Option<Vec<Key>> {
    let hit = flat_pose(r, m.car, m.t)?;
    let mut back = Vec3::ZERO;
    for i in 1..30 {
        if let Some(p) = flat_pose(r, m.car, m.t - i as f32 * 0.05) {
            back = p.0 - hit.0;
            if back.length() > 13.0 {
                break;
            }
        }
    }
    back.y = 0.0;
    let back = if back.length() < 2.0 { hit.1 * Vec3::NEG_Z * 10.0 } else { back.normalize() * back.length().clamp(9.0, 15.0) };
    let mut keys = vec![live(m.t0, r, KeyCam::Tv { car: m.car, set: 1 }, 40.0)];
    let place = |turn: f32, k: f32, up: f32| (hit.0 + Quat::from_rotation_y(turn) * back * k + Vec3::Y * up).to_array();
    keys.push(live(m.t - 1.6, r, KeyCam::TvCustom { car: m.car, pos: place(0.55, 1.0, 1.5), frame: 3.6 }, 40.0));
    keys.push(live(m.t + 2.6, r, KeyCam::TvCustom { car: m.car, pos: place(-0.6, 0.8, 1.1), frame: 2.8 }, 40.0));
    keys.push(live(m.t1.max(m.t + 4.0), r, KeyCam::TvCustom { car: m.car, pos: place(-0.6, 0.8, 1.1), frame: 2.8 }, 40.0));
    Some(keys)
}

pub fn film(r: &vcr::Replay, m: &Moment) -> Option<Vec<Key>> {
    let mut k = if m.pit() { pit_path(r, m) } else { crash_path(r, m) }?;
    k.sort_by(|a, b| a.t.total_cmp(&b.t));
    k.dedup_by(|b, a| b.t - a.t < 0.02);
    Some(k)
}

/// `lmu-replay-studio --moments REPLAY [car [time]]`: the list, and the camera path of the one nearest to that time.
pub fn report(args: &[String]) {
    let Some(f) = args.first().map(PathBuf::from) else { return };
    let job = find(f.clone());
    let list = loop {
        if let Some(x) = job.lock().unwrap().take() {
            break x;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let list = match list {
        Ok(l) => l,
        Err(e) => return println!("{e}"),
    };
    let (car, t) = (args.get(1).and_then(|v| v.parse::<u8>().ok()), args.get(2).and_then(|v| v.parse::<f32>().ok()));
    for m in list.iter().filter(|m| car.is_none_or(|c| c == m.car)) {
        println!("{:>8} {:5} car {:2}  {}", clock(m.t), m.kind, m.car, m.title());
    }
    let (Some(car), Some(t)) = (car, t) else { return };
    let Some(m) = list.iter().filter(|m| m.car == car).min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs())) else { return };
    if let Ok(r) = vcr::Replay::open(&f) {
        println!("{}", serde_json::to_string(&film(&r, m)).unwrap_or_default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moments_ui(
    mut contexts: EguiContexts,
    mut mo: ResMut<Moments>,
    mut life: ResMut<crate::life::LifeSettings>,
    loaded: Option<Res<crate::Loaded>>,
    mut playback: ResMut<crate::Playback>,
    mut cam: ResMut<crate::CamState>,
    mut cam_path: ResMut<CamPath>,
    mut settings: ResMut<crate::export::ExportSettings>,
    mut export_req: ResMut<crate::export::ExportRequest>,
    job: Res<crate::export::RenderJob>,
    capture: Res<crate::Capture>,
) {
    let Some(l) = loaded else { return };
    if capture.clean {
        return;
    }
    let ctx = contexts.ctx_mut();
    egui::Area::new(egui::Id::new("moments_btn")).anchor(egui::Align2::LEFT_TOP, [688.0, 8.0]).show(ctx, |ui| {
        if ui.add(egui::Button::new("🏁 Moments").selected(mo.open)).on_hover_text("Pit stops and crashes in this replay: go there, or film one with ready-made cameras").clicked() {
            mo.open = !mo.open;
        }
    });
    if !mo.open {
        return;
    }
    if mo.of.as_ref() != Some(&l.path) {
        mo.of = Some(l.path.clone());
        mo.list.clear();
        (mo.err, mo.set, mo.msg) = (None, None, None);
        mo.job = Some(find(l.path.clone()));
    }
    let done = mo.job.as_ref().and_then(|j| j.lock().unwrap().take());
    if let Some(r) = done {
        mo.job = None;
        match r {
            Ok(v) => mo.list = v,
            Err(e) => mo.err = Some(e),
        }
    }
    let mut open = mo.open;
    let mo = &mut *mo;
    let who = |id: u8| l.replay.drivers.iter().find(|d| d.id == id).map_or(format!("car {id}"), |d| format!("#{} {}", d.number, d.name));
    egui::Window::new("🏁 Moments").open(&mut open).default_pos([12.0, 44.0]).default_width(560.0).default_height(460.0).resizable(true).show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut mo.tab, 0, "Pit stops and crashes");
            ui.selectable_value(&mut mo.tab, 1, "What's in a render").on_hover_text("Pit crews, repairs, crash physics, crowd ..");
        });
        ui.separator();
        if mo.tab == 1 {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| crate::life::life_ui(ui, &mut life));
            return;
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut mo.pits, "Pit stops");
            ui.checkbox(&mut mo.crashes, "Crashes");
            ui.checkbox(&mut mo.mine, "Only the car I'm watching").on_hover_text(cam.car.map_or("Pick a car first".into(), &who));
            if let Some(d) = l.replay.track.damage {
                ui.label(egui::RichText::new(format!("damage {d}%")).weak()).on_hover_text(if d == 0 { "This session was set to no damage: nothing breaks, so nothing gets repaired" } else { "This session's damage setting. Repairs and dents go by it" });
            }
        });
        if mo.job.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("reading the replay");
            });
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
        if let Some(e) = &mo.err {
            ui.colored_label(egui::Color32::from_rgb(240, 120, 100), format!("Couldn't look for them: {e}"));
        }
        // (two cars that hit each other are in the list twice: once is enough, seen from the car he watches or from the one that got it worse)
        let watch = cam.car.filter(|_| mo.mine);
        let twin = |m: &Moment| {
            mo.list.iter().any(|o| {
                !o.pit() && !m.pit() && o.other == Some(m.car) && m.other == Some(o.car) && (o.t - m.t).abs() < 2.0 && if watch.is_some() { watch == Some(o.car) } else { (o.force, o.car) > (m.force, m.car) }
            })
        };
        let shown: Vec<Moment> = mo.list.iter().filter(|m| (if m.pit() { mo.pits } else { mo.crashes }) && watch.is_none_or(|c| c == m.car || m.other == Some(c)) && !twin(m)).cloned().collect();
        if shown.is_empty() && mo.job.is_none() && mo.err.is_none() {
            ui.label("Nothing here. Untick “Only the car I'm watching” to see everyone's.");
        }
        let running = job.0.lock().unwrap().running;
        // (LMU_UI_FILM=car:time presses Film it by itself: for pictures of the studio)
        let auto = std::env::var("LMU_UI_FILM").ok().and_then(|v| v.split_once(':').and_then(|(c, t)| Some((c.parse::<u8>().ok()?, t.parse::<f32>().ok()?))));
        let foot = 62.0;
        let h = (ui.available_height() - foot).max(120.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).max_height(h).show_rows(ui, 24.0, shown.len(), |ui, rows| {
            for m in &shown[rows] {
                let on = mo.set == Some((m.car, m.t));
                ui.horizontal(|ui| {
                    ui.set_min_height(24.0);
                    ui.add_sized([54.0, 20.0], egui::Label::new(egui::RichText::new(clock(m.t - l.replay.start_time)).monospace()));
                    let c = if m.pit() { egui::Color32::from_rgb(120, 190, 255) } else { egui::Color32::from_rgb(255, 150, 90) };
                    ui.add_sized([38.0, 20.0], egui::Label::new(egui::RichText::new(if m.pit() { "PIT" } else { "HIT" }).color(c).strong()));
                    if ui.small_button("Go to").on_hover_text("Jump there and watch this car").clicked() {
                        playback.t = if m.pit() { m.stands - 6.0 } else { m.t - 3.0 };
                        cam.car = Some(m.car);
                        if cam.mode == crate::CamMode::Path || cam.mode == crate::CamMode::Free {
                            cam.mode = crate::CamMode::Tv;
                        }
                    }
                    let asked = auto.is_some_and(|(c, at)| c == m.car && (m.t - at).abs() < 3.0 && mo.set.is_none());
                    if ui.add_enabled(!running, egui::Button::new("🎬 Film it").small().selected(on)).on_hover_text("Sets up a camera path that films this, cut by cut. Your own camera path is kept").clicked() || asked {
                        match film(&l.replay, m) {
                            Some(keys) => {
                                let stem = l.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                                cam_path.save(); // (his own, as it is now)
                                cam_path.file = Some(crate::repo_dir().join("paths/moments").join(format!("{stem} {} {} {:.0}.json", m.kind, m.car, m.t)));
                                cam_path.keys = keys;
                                cam_path.selected = None;
                                cam_path.save();
                                playback.t = if auto.is_some() { m.t + 6.0 } else { cam_path.keys[0].t };
                                playback.playing = auto.is_none();
                                cam.car = Some(m.car);
                                cam.mode = crate::CamMode::Path;
                                mo.set = Some((m.car, m.t));
                                mo.msg = None;
                            }
                            None => mo.msg = Some("The replay has nothing of this car around then.".into()),
                        }
                    }
                    let extra = if m.pit() { format!("  {:.0} s", m.goes - m.stands) } else { m.other.map_or(String::new(), |o| format!("  with {}", who(o))) };
                    let name = if mo.mine && cam.car.is_some() { String::new() } else { format!("{}: ", who(m.car)) };
                    ui.add(egui::Label::new(format!("{name}{}{extra}", m.title())).truncate());
                });
            }
        });
        ui.separator();
        if let Some(e) = &mo.msg {
            ui.label(e);
        }
        ui.horizontal(|ui| {
            if mo.set.is_some() {
                let s = cam_path.span().map_or(0.0, |(a, b)| b - a);
                if ui.add_enabled(!running, egui::Button::new(format!("Render it ({s:.0} s)"))).on_hover_text("Renders the path with the settings of the Render panel on the right").clicked() {
                    settings.tab = 0;
                    settings.photo_tab = false;
                    export_req.0 = true;
                }
                if ui.button("Back to my own cameras").on_hover_text("Loads the camera path you had for this replay").clicked() {
                    cam_path.load_for(&l.path, crate::repo_dir().join("paths"));
                    mo.set = None;
                }
                ui.label(egui::RichText::new("You can change the cuts in the camera path on the right.").weak());
            } else {
                ui.label(egui::RichText::new("Film it: ready-made cameras. The crew, repairs and crash physics are in the render, not in the live view.").weak());
            }
        });
    });
    mo.open = open;
}

//! Custom liveries: player paint from the game's livery cache (picked up when a
//! replay opens) and imported livery files, assignable per driver.
//! The work is done by tools/custom_livery.py; results land in
//! models/lmu/custom/<uid>/ and models/lmu/liveries/CUSTOM_<uid>/.

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::{models_dir, repo_dir, CarVis, LmuAssets, Loaded};

#[derive(serde::Deserialize, Clone, Default)]
pub struct Meta {
    pub veh: String,
    pub uid: String,
    pub name: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Default)]
struct Job {
    done: bool,
    log: String,
    /// something new to show: respawn the cars
    changed: bool,
}

#[derive(Resource, Default)]
pub struct Liveries {
    pub open: bool,
    /// driver name -> livery key ("" or missing = automatic)
    pub assign: HashMap<String, String>,
    pub list: Vec<Meta>,
    job: Option<Arc<Mutex<Job>>>,
    status: String,
    scanned_for: Option<std::path::PathBuf>,
    loaded_list: bool,
    import_path: String,
    import_car: String,
    import_name: String,
    respawn: bool,
}

fn assign_path() -> std::path::PathBuf {
    models_dir().join("lmu/custom/assign.json")
}

impl Liveries {
    fn reload_list(&mut self) {
        self.loaded_list = true;
        self.assign = std::fs::read_to_string(assign_path())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        self.list.clear();
        if let Ok(rd) = std::fs::read_dir(models_dir().join("lmu/custom")) {
            for e in rd.flatten() {
                if let Some(m) = std::fs::read_to_string(e.path().join("meta.json"))
                    .ok()
                    .and_then(|t| serde_json::from_str::<Meta>(&t).ok())
                {
                    self.list.push(m);
                }
            }
        }
        self.list.sort_by(|a, b| a.name.cmp(&b.name));
    }

    fn save_assign(&self) {
        let _ = std::fs::create_dir_all(models_dir().join("lmu/custom"));
        let _ = std::fs::write(
            assign_path(),
            serde_json::to_string_pretty(&self.assign).unwrap_or_default(),
        );
    }

    fn run(&mut self, args: Vec<String>, what: &str) {
        let job = Arc::new(Mutex::new(Job::default()));
        self.job = Some(job.clone());
        self.status = format!("{what}…");
        std::thread::spawn(move || {
            let out = std::process::Command::new("python3")
                .arg(repo_dir().join("tools/custom_livery.py"))
                .args(&args)
                .current_dir(repo_dir())
                .output();
            let mut j = job.lock().unwrap();
            match out {
                Ok(o) => {
                    let s = String::from_utf8_lossy(&o.stdout).to_string()
                        + &String::from_utf8_lossy(&o.stderr);
                    j.changed = o.status.success()
                        && (s.contains("extracted") || s.contains("CUSTOM_"));
                    j.log = s;
                }
                Err(e) => j.log = format!("couldn't run python3: {e}"),
            }
            j.done = true;
        });
    }
}

/// Player-livery cars of a replay whose paint isn't extracted yet.
fn missing(replay: &vcr::Replay) -> Vec<String> {
    let mut args = vec![];
    for d in &replay.drivers {
        let uid = d.vehicle_uid.as_str();
        let hex = uid.len() == 24 && uid.bytes().all(|b| b.is_ascii_hexdigit());
        if hex
            && !models_dir()
                .join(format!("lmu/liveries/CUSTOM_{uid}/livery.json"))
                .exists()
        {
            args.push(d.vehicle.clone());
            args.push(uid.to_string());
        }
    }
    args
}

/// Start the cache extraction for a newly opened replay; finish jobs.
pub fn livery_jobs(mut liv: ResMut<Liveries>, loaded: Option<Res<Loaded>>) {
    if !liv.loaded_list {
        liv.reload_list();
        liv.open = std::env::var("LMU_LIVERIES_OPEN").is_ok();
    }
    if let Some(job) = liv.job.clone() {
        let j = job.lock().unwrap();
        if j.done {
            let last = j.log.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
            liv.status = if last.starts_with('{') {
                let n = j.log.matches(": extracted").count();
                let skipped = j.log.matches("not in the livery cache").count();
                format!(
                    "livery cache: {n} extracted{}",
                    if skipped > 0 { format!(", {skipped} not in the cache (never seen in game)") } else { String::new() }
                )
            } else {
                last
            };
            if j.changed {
                liv.respawn = true;
            }
            drop(j);
            liv.job = None;
            liv.reload_list();
        }
        return;
    }
    let Some(l) = loaded else { return };
    if liv.scanned_for.as_ref() == Some(&l.path) {
        return;
    }
    liv.scanned_for = Some(l.path.clone());
    let args = missing(&l.replay);
    if !args.is_empty() {
        let n = args.len() / 2;
        let mut a = vec!["cache".to_string()];
        a.extend(args);
        liv.run(a, &format!("extracting {n} custom liveries from the game cache"));
    }
}

/// Respawn the cars (new liveries / assignments) without reloading the replay.
#[allow(clippy::too_many_arguments)]
pub fn livery_respawn(
    mut commands: Commands,
    mut liv: ResMut<Liveries>,
    loaded: Option<Res<Loaded>>,
    cars: Query<Entity, With<CarVis>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    models: Res<crate::CarModels>,
    mut lmu: ResMut<LmuAssets>,
    assets: Res<AssetServer>,
) {
    if !liv.respawn {
        return;
    }
    liv.respawn = false;
    let Some(l) = loaded else { return };
    lmu.custom_assign = liv.assign.clone();
    for e in &cars {
        commands.entity(e).try_despawn();
    }
    crate::spawn_cars(
        &mut commands,
        &mut meshes,
        &mut mats,
        &models,
        &mut lmu,
        &assets,
        &l.replay,
    );
}

fn label_for(key: &str, list: &[Meta]) -> String {
    if key.is_empty() {
        return "Automatic".into();
    }
    if let Some(uid) = key.strip_prefix("CUSTOM_") {
        if let Some(m) = list.iter().find(|m| m.uid == uid) {
            return format!("🎨 {}", m.name);
        }
        return format!("🎨 {}", &uid[uid.len().saturating_sub(6)..]);
    }
    key.to_string()
}

pub fn liveries_ui(
    mut contexts: EguiContexts,
    mut liv: ResMut<Liveries>,
    mut lmu: ResMut<LmuAssets>,
    loaded: Option<Res<Loaded>>,
    keys: Res<ButtonInput<KeyCode>>,
    job: Res<crate::export::RenderJob>,
) {
    if job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let ctx = contexts.ctx_mut();
    if lmu.custom_assign != liv.assign {
        lmu.custom_assign = liv.assign.clone();
    }
    if keys.just_pressed(KeyCode::KeyL) && !ctx.wants_keyboard_input() {
        liv.open = !liv.open;
    }
    let Some(l) = loaded else { return };
    egui::Area::new(egui::Id::new("liveries_btn"))
        .anchor(egui::Align2::LEFT_TOP, [140.0, 8.0])
        .show(ctx, |ui| {
            let busy = liv.job.is_some();
            if ui
                .button(if busy { "🎨 Liveries  ⏳" } else { "🎨 Liveries  [L]" })
                .clicked()
            {
                liv.open = !liv.open;
            }
        });
    if !liv.open {
        return;
    }
    let mut open = true;
    let mut changed = false;
    egui::Window::new("🎨 Liveries")
        .open(&mut open)
        .default_size([620.0, 560.0])
        .resizable(true)
        .show(ctx, |ui| {
            if !liv.status.is_empty() {
                ui.label(egui::RichText::new(&liv.status).weak());
            }
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(liv.job.is_none(), egui::Button::new("⟳ Check livery cache"))
                    .on_hover_text("Extract this replay's custom paint from LMU's CustomLiveryCache")
                    .clicked()
                {
                    liv.scanned_for = None;
                    if missing(&l.replay).is_empty() {
                        liv.status = "livery cache: everything in this replay is already extracted".into();
                    }
                }
            });
            ui.separator();
            ui.heading("Cars in this replay");
            egui::ScrollArea::vertical()
                .id_salt("liv_cars")
                .max_height(300.0)
                .show(ui, |ui| {
                    egui::Grid::new("liv_grid").striped(true).num_columns(3).show(ui, |ui| {
                        let mut drivers: Vec<&vcr::Driver> = l.replay.drivers.iter().collect();
                        drivers.sort_by_key(|d| d.number.parse::<u32>().unwrap_or(999));
                        for d in drivers {
                            ui.label(format!("#{} {}", d.number, d.name));
                            let car = lmu.vehicles.get(&d.vehicle.to_uppercase()).map(|v| v.car.clone());
                            ui.label(egui::RichText::new(car.clone().unwrap_or(d.vehicle.clone())).weak());
                            let cur = liv.assign.get(&d.name).cloned().unwrap_or_default();
                            let shown = lmu.livery_key(&d.vehicle, &d.name, &d.vehicle_uid);
                            let mut pick = cur.clone();
                            egui::ComboBox::from_id_salt(("liv", d.id))
                                .width(220.0)
                                .selected_text(if cur.is_empty() {
                                    format!("Auto: {}", label_for(&shown, &liv.list))
                                } else {
                                    label_for(&cur, &liv.list)
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut pick, String::new(), "Automatic");
                                    let Some(car) = &car else { return };
                                    for m in liv.list.iter().filter(|m| {
                                        lmu.vehicles.get(&m.veh).is_some_and(|v| &v.car == car)
                                    }) {
                                        let k = format!("CUSTOM_{}", m.uid);
                                        let txt = label_for(&k, &liv.list);
                                        ui.selectable_value(&mut pick, k, txt);
                                    }
                                    let mut team: Vec<&String> = lmu
                                        .vehicles
                                        .iter()
                                        .filter(|(k, v)| &v.car == car && !k.starts_with("397"))
                                        .map(|(k, _)| k)
                                        .filter(|k| models_dir().join(format!("lmu/liveries/{k}/livery.json")).exists())
                                        .collect();
                                    team.sort();
                                    for k in team {
                                        ui.selectable_value(&mut pick, k.clone(), k.as_str());
                                    }
                                });
                            if pick != cur {
                                if pick.is_empty() {
                                    liv.assign.remove(&d.name);
                                } else {
                                    liv.assign.insert(d.name.clone(), pick);
                                }
                                changed = true;
                            }
                            ui.end_row();
                        }
                    });
                });
            ui.separator();
            ui.heading("Import a livery");
            ui.label(egui::RichText::new("A livery .mas (exported/shared custom paint) or a body texture (.dds / .png / .jpg in the car's paint template layout).").weak());
            ui.horizontal(|ui| {
                ui.label("File");
                ui.add(egui::TextEdit::singleline(&mut liv.import_path).desired_width(360.0));
                if ui.button("Browse…").clicked() {
                    if let Ok(o) = std::process::Command::new("zenity")
                        .args(["--file-selection", "--title=Livery file", "--file-filter=Liveries | *.mas *.MAS *.dds *.DDS *.png *.jpg *.jpeg"])
                        .output()
                    {
                        let p = String::from_utf8_lossy(&o.stdout).trim().to_string();
                        if !p.is_empty() {
                            if liv.import_name.is_empty() {
                                liv.import_name = std::path::Path::new(&p)
                                    .file_stem()
                                    .map(|s| s.to_string_lossy().to_string())
                                    .unwrap_or_default();
                            }
                            liv.import_path = p;
                        }
                    }
                }
            });
            // cars: those in this replay first, then everything
            let mut cars: Vec<String> = vec![];
            for d in &l.replay.drivers {
                if let Some(v) = lmu.vehicles.get(&d.vehicle.to_uppercase()) {
                    if !cars.contains(&v.car) {
                        cars.push(v.car.clone());
                    }
                }
            }
            let mut rest: Vec<String> = lmu.vehicles.values().map(|v| v.car.clone()).collect();
            rest.sort();
            rest.dedup();
            rest.retain(|c| !cars.contains(c));
            cars.extend(rest);
            ui.horizontal(|ui| {
                ui.label("Car");
                let mut car = liv.import_car.clone();
                egui::ComboBox::from_id_salt("imp_car")
                    .width(260.0)
                    .selected_text(if car.is_empty() { "pick a car" } else { car.as_str() })
                    .show_ui(ui, |ui| {
                        for c in &cars {
                            ui.selectable_value(&mut car, c.clone(), c);
                        }
                    });
                liv.import_car = car;
                ui.label("Name");
                ui.add(egui::TextEdit::singleline(&mut liv.import_name).desired_width(140.0));
            });
            let veh = {
                // the car's player-livery veh (397_..) if it has one, else any
                let mut v: Vec<&String> = lmu
                    .vehicles
                    .iter()
                    .filter(|(_, x)| x.car == liv.import_car)
                    .map(|(k, _)| k)
                    .collect();
                v.sort_by_key(|k| (!k.starts_with("397"), (*k).clone()));
                v.first().map(|s| s.to_string())
            };
            let ok = liv.job.is_none()
                && veh.is_some()
                && std::path::Path::new(&liv.import_path).is_file();
            if ui.add_enabled(ok, egui::Button::new("⬇ Import")).clicked() {
                let name = if liv.import_name.trim().is_empty() {
                    "custom".to_string()
                } else {
                    liv.import_name.trim().to_string()
                };
                let args = vec!["import".into(), liv.import_path.clone(), veh.unwrap(), name.clone()];
                liv.run(args, &format!("importing {name}"));
            }
            if !liv.list.is_empty() {
                ui.separator();
                ui.collapsing(format!("Custom liveries ({})", liv.list.len()), |ui| {
                    for m in &liv.list {
                        let car = lmu.vehicles.get(&m.veh).map(|v| v.car.as_str()).unwrap_or(&m.veh);
                        ui.label(format!("🎨 {}  —  {car}", m.name));
                    }
                });
            }
        });
    if changed {
        liv.save_assign();
        liv.respawn = true;
    }
    if !open {
        liv.open = false;
    }
}

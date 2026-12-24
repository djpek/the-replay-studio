//! The LED panels on the cars' sides. The game draws them while it runs, so its files only have the unlit panel (32 x 24
//! LEDs). As on the real cars since WEC 2025: the car's position in its class ("14th"), in the class's colour; in the pits
//! the seconds it has been standing; and along the bottom, as in 2026, the energy it has left.

use bevy::gltf::GltfMaterialName;
use bevy::prelude::*;
use std::collections::HashMap;

use crate::dash_hud::{progress_at, CarStats};

/// (short name, LED colour) of a car's class, from its model or entry name. The colours of the ACO's number plates.
pub fn class_of(car: &str) -> (&'static str, [u8; 3]) {
    let c = car.to_uppercase();
    let has = |w: &[&str]| w.iter().any(|k| c.contains(k));
    if has(&["RSR", "GTE", "C8R"]) {
        ("gte", [255, 110, 10])
    } else if has(&["GT3", "GCHALLENGE", "720S", "296", "M4_"]) {
        ("gt3", [40, 235, 60])
    } else if has(&["992S"]) {
        ("cup", [255, 255, 255])
    } else if has(&["P325", "D09", "G61", "AD25", "LMP3"]) {
        ("lmp3", [190, 80, 255])
    } else if has(&["ORECA", "LMP2"]) {
        ("lmp2", [40, 110, 255])
    } else {
        ("hyper", [255, 30, 25])
    }
}

/// Share of the energy left since the last stop (the same estimate as on the dash screens).
fn energy_left(s: &CarStats, now: f32, t: f32) -> f32 {
    let since = s.stops.iter().rev().find(|&&x| x <= t).copied();
    let from = since.and_then(|x| progress_at(s, x)).unwrap_or_else(|| s.progress.first().map_or(0.0, |p| p.1));
    (1.0 - 0.076 * (now - from).max(0.0)).clamp(0.02, 1.0)
}

/// What every car's panel can say, worked out once per replay.
#[derive(Default)]
pub struct Boards {
    class: HashMap<u8, (&'static str, [u8; 3])>,
    /// when the car stood still in the pit lane: (from, to)
    stands: HashMap<u8, Vec<(f32, f32)>>,
}

impl Boards {
    pub fn build(replay: &vcr::Replay, class: HashMap<u8, (&'static str, [u8; 3])>) -> Self {
        let mut stands = HashMap::new();
        for (id, car) in &replay.cars {
            let mut v: Vec<(f32, f32)> = Vec::new();
            let mut open: Option<(f32, Vec3)> = None;
            for s in &car.samples {
                let p = crate::track::to_bevy(s.pos);
                let still = s.in_pit_lane() && open.is_none_or(|o| o.1.distance(p) < 0.15);
                match (&open, still) {
                    (None, true) => open = Some((s.t, p)),
                    (Some(o), false) => {
                        if s.t - o.0 > 1.0 {
                            v.push((o.0, s.t));
                        }
                        open = s.in_pit_lane().then_some((s.t, p));
                    }
                    _ => {}
                }
            }
            stands.insert(*id, v);
        }
        Self { class, stands }
    }

    /// (text, colour, LEDs of the energy bar) at a moment
    pub fn at(&self, stats: &HashMap<u8, CarStats>, id: u8, t: f32) -> (String, [u8; 3], u8) {
        let (class, colour) = self.class.get(&id).copied().unwrap_or(("hyper", [255, 30, 25]));
        if let Some(s) = self.stands.get(&id).and_then(|v| v.iter().find(|s| s.0 <= t && t < s.1)) {
            // (parked for good: the panel goes dark)
            let sec = t - s.0;
            return (if sec < 200.0 { format!("{}s", sec as u32) } else { String::new() }, [120, 225, 255], 0);
        }
        let Some(mine) = stats.get(&id).and_then(|s| progress_at(s, t)) else { return (String::new(), colour, 0) };
        let ahead = stats
            .iter()
            .filter(|(o, _)| **o != id && self.class.get(o).is_some_and(|c| c.0 == class))
            .filter(|(_, s)| progress_at(s, t).is_some_and(|p| p > mine))
            .count();
        let ve = if matches!(class, "hyper" | "gt3") { stats.get(&id).map_or(0.0, |s| energy_left(s, mine, t)) } else { 0.0 };
        (format!("{}", ahead + 1), colour, (ve * 30.0).ceil() as u8)
    }
}

/// The figures of the real panels: heavy, leaning, the 1 on a foot (8 x 14 LEDs, before they lean).
const FIGURES: [[&str; 14]; 10] = [
    ["..####..", ".######.", "###..###", "###..###", "###..###", "###..###", "###..###", "###..###", "###..###", "###..###", "###..###", "###..###", ".######.", "..####.."],
    ["...###..", "..####..", ".#####..", ".#####..", "...###..", "...###..", "...###..", "...###..", "...###..", "...###..", "...###..", "...###..", ".#######", ".#######"],
    ["..####..", ".######.", "###..###", "###..###", ".....###", ".....###", "....###.", "...###..", "..###...", ".###....", "###.....", "###.....", "########", "########"],
    ["..####..", ".######.", "###..###", ".....###", ".....###", "...####.", "...####.", ".....###", ".....###", ".....###", "###..###", "###..###", ".######.", "..####.."],
    ["....###.", "....###.", "...####.", "...####.", "..#####.", "..#####.", ".##.###.", ".##.###.", "##..###.", "########", "########", "....###.", "....###.", "....###."],
    ["########", "########", "###.....", "###.....", "###.....", "######..", "#######.", "###..###", ".....###", ".....###", "###..###", "###..###", ".######.", "..####.."],
    ["..####..", ".######.", "###..###", "###.....", "###.....", "######..", "#######.", "###..###", "###..###", "###..###", "###..###", "###..###", ".######.", "..####.."],
    ["########", "########", ".....###", ".....###", "....###.", "....###.", "...###..", "...###..", "..###...", "..###...", "..###...", ".###....", ".###....", ".###...."],
    ["..####..", ".######.", "###..###", "###..###", "###..###", ".######.", "..####..", ".######.", "###..###", "###..###", "###..###", "###..###", ".######.", "..####.."],
    ["..####..", ".######.", "###..###", "###..###", "###..###", "###..###", "###..###", ".#######", "..######", ".....###", ".....###", "###..###", ".######.", "..####.."],
];

/// The raised letters after them (4 x 7).
fn letter(c: char) -> [&'static str; 7] {
    match c {
        's' => [".###", "#...", "#...", ".##.", "...#", "...#", "###."],
        't' => [".#..", ".#..", "####", ".#..", ".#..", ".#..", "..##"],
        'n' => ["....", "....", "###.", "#..#", "#..#", "#..#", "#..#"],
        'd' => ["...#", "...#", ".###", "#..#", "#..#", "#..#", ".###"],
        'r' => ["....", "....", "#.##", "##..", "#...", "#...", "#..."],
        _ => ["#...", "#...", "###.", "#..#", "#..#", "#..#", "#..#"],
    }
}

fn ending(n: u32) -> &'static str {
    match (n % 100, n % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    }
}

/// Which LEDs are on, and in what colour. `ve` = LEDs of the energy bar along the bottom (0 = no bar).
fn board(text: &str, colour: [u8; 3], ve: u8) -> [[Option<[u8; 3]>; 32]; 24] {
    let mut out = [[None; 32]; 24];
    let Ok(n) = text.trim_end_matches("s").parse::<u32>() else { return out };
    let tail = if text.ends_with('s') { "" } else { ending(n) };
    let digits: Vec<usize> = n.to_string().bytes().map(|b| (b - b'0') as usize).collect();
    let wide = digits.len() as i32 * 9 - 1 + tail.len() as i32 * 5 + 3;
    let (mut x, top) = ((32 - wide).max(0) / 2, if ve > 0 { 1 } else { 5 });
    let mut put = |x: i32, y: i32, rows: &[&str]| {
        for (r, row) in rows.iter().enumerate() {
            // leaning: one LED to the right for every four rows up
            let lean = (13 - (y - top + r as i32)) / 4;
            for (c, ch) in row.bytes().enumerate() {
                let (cx, cy) = (x + c as i32 + lean, y + r as i32);
                if ch == b'#' && (0..32).contains(&cx) && (0..24).contains(&cy) {
                    out[cy as usize][cx as usize] = Some(colour);
                }
            }
        }
    };
    for d in digits {
        put(x, top, &FIGURES[d]);
        x += 9;
    }
    for c in tail.chars() {
        put(x, top, &letter(c));
        x += 5;
    }
    if ve > 0 {
        // ten blocks, as on the 2026 panels: the last one red-pink, two amber, the rest green. They go out from the right
        for row in &mut out[17..23] {
            for block in 0..(ve as usize).div_ceil(3).min(10) {
                let c = match block {
                    0 => [255, 45, 110],
                    1 | 2 => [255, 190, 60],
                    _ => [30, 235, 150],
                };
                row[1 + block * 3] = Some(c);
                row[2 + block * 3] = Some(c);
            }
        }
    }
    out
}

/// Asset path (under models/) of the picture of a panel: made the first time, on the game's own LED grid.
pub fn picture(text: &str, colour: [u8; 3], ve: u8) -> Option<String> {
    let rel = format!("lmu/panels/v3_{}_{:02x}{:02x}{:02x}_{ve}.png", if text.is_empty() { "off" } else { text }, colour[0], colour[1], colour[2]);
    let path = crate::models_dir().join(&rel);
    if path.exists() {
        return Some(rel);
    }
    // the unlit panel's picture has its LEDs at these places (1024 px: 54 + 29.53 k across, 147 + 31.74 k down)
    let mut img = image::RgbaImage::from_pixel(1024, 1024, image::Rgba([0, 0, 0, 255]));
    for (r, row) in board(text, colour, ve).iter().enumerate() {
        for (c, on) in row.iter().enumerate() {
            let Some(col) = on else { continue };
            let (cx, cy) = (54.0 + 29.53 * c as f32, 147.0 + 31.74 * r as f32);
            for y in (cy - 16.0) as u32..=(cy + 16.0) as u32 {
                for x in (cx - 15.0) as u32..=(cx + 15.0) as u32 {
                    let d = (x as f32 - cx).hypot(y as f32 - cy);
                    // round, white-hot in the middle, with a little light on the black around it
                    let a = (12.5 - d).clamp(0.0, 1.0).max(0.10 * (1.0 - d / 24.0).max(0.0));
                    let hot = (1.0 - d / 7.0).clamp(0.0, 1.0) * 0.45;
                    let v = |k: usize| ((col[k] as f32 * (1.0 - hot) + 255.0 * hot) * a) as u8;
                    img.put_pixel(x.min(1023), y.min(1023), image::Rgba([v(0), v(1), v(2), 255]));
                }
            }
        }
    }
    std::fs::create_dir_all(path.parent()?).ok()?;
    img.save(&path).ok()?;
    Some(rel)
}

/// Goes with each shot.json car: the pictures its panel shows and which one in each frame.
#[derive(serde::Serialize)]
pub struct ShotPanel {
    pub files: Vec<String>,
    pub frames: Vec<usize>,
}

pub fn for_shot(b: &Boards, stats: &HashMap<u8, CarStats>, id: u8, times: &[f32]) -> Option<ShotPanel> {
    let (mut files, mut frames, mut said) = (Vec::new(), Vec::new(), Vec::<(String, [u8; 3], u8)>::new());
    for &t in times {
        let s = b.at(stats, id, t);
        let i = match said.iter().position(|x| *x == s) {
            Some(i) => i,
            None => {
                files.push(crate::models_dir().join(picture(&s.0, s.1, s.2)?).to_string_lossy().into_owned());
                said.push(s);
                said.len() - 1
            }
        };
        frames.push(i);
    }
    Some(ShotPanel { files, frames })
}

/// `--panels REPLAY FROM FPS COUNT`: the panels of every car as JSON (to add them to a shot made before there were any).
/// `--laps replay`: when each car crosses the line (replay seconds), as JSON.
pub fn laps(f: &str) {
    let Ok(r) = vcr::Replay::open(std::path::Path::new(f)) else { return };
    let odo = crate::anim::Odometers::build(&r);
    let (center, lap) = crate::track::build(&r).map_or((vec![], 100.0), |t| (t.center, t.lap_time));
    let stats = crate::dash_hud::build_stats(&r, &odo, &center, lap);
    let all: std::collections::BTreeMap<u8, _> = stats.iter().map(|(id, s)| (*id, (r.driver(*id).map(|d| d.name.clone()), &s.crossings))).collect();
    println!("{}", serde_json::to_string(&all).unwrap_or_default());
}

pub fn report(a: &[String], lmu: &crate::LmuAssets) {
    let (Some(f), Some(t0), Some(fps), Some(n)) = (a.first(), a.get(1).and_then(|v| v.parse::<f32>().ok()),
        a.get(2).and_then(|v| v.parse::<f32>().ok()), a.get(3).and_then(|v| v.parse::<usize>().ok())) else { return };
    let Ok(r) = vcr::Replay::open(std::path::Path::new(f)) else { return };
    let odo = crate::anim::Odometers::build(&r);
    let (center, lap) = crate::track::build(&r).map_or((vec![], 100.0), |t| (t.center, t.lap_time));
    let stats = crate::dash_hud::build_stats(&r, &odo, &center, lap);
    let b = boards(&r, lmu);
    let times: Vec<f32> = (0..n).map(|i| t0 + i as f32 / fps).collect();
    let all: HashMap<u8, _> = r.cars.keys().filter_map(|id| Some((*id, for_shot(&b, &stats, *id, &times)?))).collect();
    println!("{}", serde_json::to_string(&all).unwrap_or_default());
}

pub fn boards(r: &vcr::Replay, lmu: &crate::LmuAssets) -> Boards {
    let class = r
        .cars
        .keys()
        .map(|id| {
            let v = r.driver(*id).map(|d| d.vehicle.as_str()).unwrap_or("");
            (*id, class_of(&lmu.vehicle(v).map_or(v.to_string(), |m| m.car.clone())))
        })
        .collect();
    Boards::build(r, class)
}

#[derive(Resource, Default)]
pub struct Panels {
    pub boards: Boards,
    of: String,
    /// panel entity -> (car, its own material)
    lit: HashMap<Entity, (u8, Handle<StandardMaterial>)>,
    said: HashMap<u8, (String, [u8; 3], u8)>,
    last: f32,
}

/// The panel's shape with the picture the right way round on both sides of the car (one side has it as in a mirror).
fn readable(m: &Mesh) -> Option<Mesh> {
    use bevy::render::mesh::VertexAttributeValues as V;
    let mut out = m.clone();
    let ix: Vec<usize> = m.indices()?.iter().collect();
    let (Some(V::Float32x2(uv)), Some(V::Float32x3(p)), Some(V::Float32x3(n))) =
        (m.attribute(Mesh::ATTRIBUTE_UV_0), m.attribute(Mesh::ATTRIBUTE_POSITION), m.attribute(Mesh::ATTRIBUTE_NORMAL)) else { return None };
    let mut turn = vec![false; uv.len()];
    for t in ix.chunks_exact(3) {
        let q = |k: usize| Vec2::from(uv[t[k]]);
        let v = |k: usize| Vec3::from(p[t[k]]);
        // (glTF pictures count downwards: seen from outside, a readable one turns the other way than the triangle)
        let out_side = (v(1) - v(0)).cross(v(2) - v(0)).dot(Vec3::from(n[t[0]]));
        if (q(1) - q(0)).perp_dot(q(2) - q(0)) * out_side > 0.0 {
            t.iter().for_each(|&k| turn[k] = true);
        }
    }
    let uv: Vec<[f32; 2]> = uv.iter().zip(turn).map(|(u, t)| if t { [1.0 - u[0], u[1]] } else { *u }).collect();
    out.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    Some(out)
}

/// Lights the panels in the studio window.
#[allow(clippy::too_many_arguments)]
pub fn panels_system(
    mut commands: Commands,
    mut p: ResMut<Panels>,
    hud: Res<crate::dash_hud::Hud>,
    playback: Res<crate::Playback>,
    loaded: Option<Res<crate::Loaded>>,
    lmu: Res<crate::LmuAssets>,
    cars: Query<(Entity, &crate::CarVis)>,
    children: Query<&Children>,
    fresh: Query<(), Added<Mesh3d>>,
    parts: Query<(&MeshMaterial3d<StandardMaterial>, &GltfMaterialName, &Mesh3d)>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<AssetServer>,
    time: Res<Time>,
) {
    let Some(l) = loaded else { return };
    if p.of != l.name {
        *p = Panels { boards: boards(&l.replay, &lmu), of: l.name.clone(), ..default() };
    }
    if !fresh.is_empty() || p.lit.is_empty() && time.elapsed_secs() - p.last > 1.0 {
        for (car, id) in &cars {
            for e in children.iter_descendants(car) {
                let Ok((m, name, mesh)) = parts.get(e) else { continue };
                let n = name.0.to_uppercase();
                if n.starts_with("DISPLAYPANEL") {
                    commands.entity(e).insert(Visibility::Hidden); // the game's empty screen in front of the LEDs
                } else if n.starts_with("DISPLAY_PANEL_EXT") && !p.lit.contains_key(&e) {
                    let Some(own) = mats.get(&m.0).cloned() else { continue };
                    if let Some(turned) = meshes.get(&mesh.0).and_then(readable) {
                        commands.entity(e).insert(Mesh3d(meshes.add(turned)));
                    }
                    let h = mats.add(own);
                    commands.entity(e).insert(MeshMaterial3d(h.clone()));
                    p.lit.insert(e, (id.0, h));
                    p.said.remove(&id.0);
                }
            }
        }
    }
    if time.elapsed_secs() - p.last < 0.2 {
        return;
    }
    p.last = time.elapsed_secs();
    let ids: std::collections::HashSet<u8> = p.lit.values().map(|v| v.0).collect();
    for id in ids {
        let s = p.boards.at(&hud.stats, id, playback.t);
        if p.said.get(&id) == Some(&s) {
            continue;
        }
        let Some(rel) = picture(&s.0, s.1, s.2) else { continue };
        let tex: Handle<Image> = assets.load(rel);
        for (c, h) in p.lit.values() {
            if *c == id {
                if let Some(m) = mats.get_mut(h) {
                    m.emissive_texture = Some(tex.clone());
                    m.emissive = LinearRgba::rgb(3.0, 3.0, 3.0);
                    m.emissive_exposure_weight = 0.0;
                }
            }
        }
        p.said.insert(id, s);
    }
}

//! The LED panels on the cars' sides. The game draws them while it runs, so its files only have the unlit panel (32 x 24
//! LEDs). As on the real cars since WEC 2025: the car's position in its class ("14th"), in the class's colour; in the pits
//! a clock from the moment it came into the pit lane ("06.9", with a red P while it rolls and a green jack while it stands);
//! on the
//! first lap out its class; and along the bottom, as in 2026, the energy it has left, now and then on a screen of its own.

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
    /// when the car was in the pit lane: (from, to, when it stood there)
    pits: HashMap<u8, Vec<(f32, f32, Vec<(f32, f32)>)>>,
}

impl Boards {
    pub fn build(replay: &vcr::Replay, class: HashMap<u8, (&'static str, [u8; 3])>) -> Self {
        let mut pits = HashMap::new();
        for (id, car) in &replay.cars {
            let mut v: Vec<(f32, f32, Vec<(f32, f32)>)> = Vec::new();
            let mut ago = 0;
            for (i, s) in car.samples.iter().enumerate() {
                while car.samples[ago].t < s.t - 0.3 {
                    ago += 1;
                }
                if !s.in_pit_lane() {
                    continue;
                }
                match v.last_mut() {
                    Some(x) if s.t - x.1 < 2.0 => x.1 = s.t,
                    _ => v.push((s.t, s.t, Vec::new())),
                }
                let (a, d) = (&car.samples[ago], s.t - car.samples[ago].t);
                // (on its jacks the game slides it into place)
                if ago < i && d < 1.5 && crate::track::to_bevy(a.pos).distance(crate::track::to_bevy(s.pos)) < 1.2 * d {
                    let on = &mut v.last_mut().unwrap().2;
                    match on.last_mut() {
                        Some(x) if s.t - x.1 < 1.0 => x.1 = s.t,
                        _ => on.push((s.t, s.t)),
                    }
                }
            }
            // (from the start in there: it never came in)
            let first = car.samples.first().map_or(0.0, |s| s.t);
            v.retain(|x| x.0 > first + 1.0 && x.1 - x.0 > 3.0);
            pits.insert(*id, v);
        }
        Self { class, pits }
    }

    /// (text, colour, LEDs of the energy bar) at a moment
    pub fn at(&self, stats: &HashMap<u8, CarStats>, id: u8, t: f32) -> (String, [u8; 3], u8) {
        let (class, colour) = self.class.get(&id).copied().unwrap_or(("hyper", [255, 30, 25]));
        if let Some(s) = self.pits.get(&id).and_then(|v| v.iter().find(|s| s.0 <= t && t < s.1 + 4.0)) {
            // it counts from the pit lane's entry to its exit and shows the total a moment longer (parked for good: the panel goes dark)
            let sec = t.min(s.1) - s.0;
            let sign = if s.2.iter().any(|x| x.0 <= t && t <= x.1 && x.1 - x.0 > 1.5) { 'j' } else { 'p' };
            let text = match sec {
                x if x < 99.95 => format!("{:04.1}{sign}", (x * 10.0).floor() / 10.0),
                x if x < 900.0 => format!("{}{sign}", x as u32),
                _ => String::new(),
            };
            return (text, [70, 200, 255], 0);
        }
        // before it has crossed the line for the first time: its class
        if matches!(class, "hyper" | "gt3" | "lmp2" | "lmp3") && stats.get(&id).is_some_and(|s| s.crossings.first().is_none_or(|c| t < *c)) {
            return (class.to_string(), colour, 0);
        }
        let Some(mine) = stats.get(&id).and_then(|s| progress_at(s, t)) else { return (String::new(), colour, 0) };
        let ahead = stats
            .iter()
            .filter(|(o, _)| **o != id && self.class.get(o).is_some_and(|c| c.0 == class))
            .filter(|(_, s)| progress_at(s, t).is_some_and(|p| p > mine))
            .count();
        let ve = if matches!(class, "hyper" | "gt3") { stats.get(&id).map_or(0.0, |s| energy_left(s, mine, t)) } else { 0.0 };
        let ve = (ve * 30.0).ceil() as u8;
        if ve > 0 && (t + id as f32 * 3.7).rem_euclid(24.0) < 3.0 {
            return ("ve".to_string(), [70, 200, 255], ve);
        }
        (format!("{}", ahead + 1), colour, ve)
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

/// The tenths of the clock (6 x 9).
const TENTHS: [[&str; 9]; 10] = [
    [".####.", "######", "##..##", "##..##", "##..##", "##..##", "##..##", "######", ".####."],
    ["..##..", ".###..", "####..", "..##..", "..##..", "..##..", "..##..", "######", "######"],
    [".####.", "######", "##..##", "....##", "...##.", "..##..", ".##...", "######", "######"],
    [".####.", "######", "....##", "....##", "..###.", "....##", "....##", "######", ".####."],
    ["...##.", "..###.", "..###.", ".####.", "##.##.", "######", "######", "...##.", "...##."],
    ["######", "######", "##....", "#####.", "######", "....##", "....##", "######", ".####."],
    [".####.", "######", "##....", "#####.", "######", "##..##", "##..##", "######", ".####."],
    ["######", "######", "....##", "...##.", "...##.", "..##..", "..##..", ".##...", ".##..."],
    [".####.", "######", "##..##", "######", ".####.", "##..##", "##..##", "######", ".####."],
    [".####.", "######", "##..##", "##..##", "######", ".#####", "....##", "######", ".####."],
];

/// In the pit lane: a P in a red disc. In its box: the green sign of a car on its jacks. (10 x 11: r, g = coloured, w = white)
const SIGN_P: [&str; 11] = ["...rrrr...", "..rrrrrr..", ".rrwwwwrr.", "rrrwwrwwrr", "rrrwwrwwrr", "rrrwwwwrrr", "rrrwwrrrrr", "rrrwwrrrrr", ".rrwwrrrr.", "..rrrrrr..", "...rrrr..."];
const SIGN_J: [&str; 11] = [".ggggggggg", ".ggggggggg", ".ggggggggg", "....ggg...", "....ggg...", "....ggg...", "....ggg...", "....ggg...", "...ggggg..", "..ggggggg.", ".ggggggggg"];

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

/// The energy left: ten blocks, as on the 2026 panels: the last one red-pink, two amber, the rest green. They go out from the right
fn energy(out: &mut [[Option<[u8; 3]>; 32]; 24], ve: u8) {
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

/// A battery cell with a bolt in it, and a drop: energy and fuel (9 x 12).
const CELL: [&str; 12] = ["..#####..", "#########", "#########", "####.####", "###..####", "###..####", "##.....##", "####..###", "####..###", "####.####", "#########", "#########"];
const DROP: [&str; 12] = ["....#....", "....#....", "...###...", "...###...", "..#####..", "..#####..", ".#######.", ".#######.", "#########", "#########", ".#######.", "..#####.."];

/// Letters of the class: small (5 x 7) and big (8 x 14).
fn small(c: char) -> [&'static str; 7] {
    match c {
        'H' => ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        'Y' => ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
        'P' => ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
        'E' => ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
        'R' => ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
        'L' => ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
        _ => ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    }
}

fn big(c: char) -> [&'static str; 14] {
    match c {
        'C' => ["..####..", ".######.", "###..###", "###..###", "###.....", "###.....", "###.....", "###.....", "###.....", "###.....", "###..###", "###..###", ".######.", "..####.."],
        'A' => ["..####..", ".######.", "###..###", "###..###", "###..###", "###..###", "###..###", "########", "########", "###..###", "###..###", "###..###", "###..###", "###..###"],
        'R' => ["######..", "#######.", "###..###", "###..###", "###..###", "###..###", "#######.", "######..", "######..", "###.##..", "###.###.", "###..##.", "###..###", "###..###"],
        'G' => ["..####..", ".######.", "###..###", "###..###", "###.....", "###.....", "###.....", "###.####", "###.####", "###..###", "###..###", "###..###", ".######.", "..####.."],
        'T' => ["########", "########", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####..", "..####.."],
        'P' => ["######..", "#######.", "###..###", "###..###", "###..###", "###..###", "#######.", "######..", "###.....", "###.....", "###.....", "###.....", "###.....", "###....."],
        '2' => FIGURES[2],
        _ => FIGURES[3],
    }
}

/// Which LEDs are on, and in what colour. `ve` = LEDs of the energy bar along the bottom (0 = no bar).
fn board(text: &str, colour: [u8; 3], ve: u8) -> [[Option<[u8; 3]>; 32]; 24] {
    let mut out = [[None; 32]; 24];
    if text.ends_with(['p', 'j']) {
        return clock(text);
    }
    if let "hyper" | "gt3" | "lmp2" | "lmp3" = text {
        let (top, low) = match text {
            "hyper" => ("HYPER", "CAR"),
            "gt3" => ("LM", "GT3"),
            "lmp2" => ("LM", "P2"),
            _ => ("LM", "P3"),
        };
        for (line, y, w) in [(top, 1, 5), (low, 9, 8)] {
            let x0 = (32 - (line.len() * (w + 1) - 1)) / 2;
            for (k, c) in line.chars().enumerate() {
                let rows: Vec<&str> = if w == 5 { small(c).to_vec() } else { big(c).to_vec() };
                for (r, row) in rows.iter().enumerate() {
                    for (q, _) in row.bytes().enumerate().filter(|q| q.1 == b'#') {
                        out[y + r][x0 + k * (w + 1) + q] = Some(colour);
                    }
                }
            }
        }
        return out;
    }
    if text == "ve" {
        for (rows, x0) in [(&CELL, 5), (&DROP, 18)] {
            for (r, row) in rows.iter().enumerate() {
                for (q, _) in row.bytes().enumerate().filter(|q| q.1 == b'#') {
                    out[3 + r][x0 + q] = Some(colour);
                }
            }
        }
        energy(&mut out, ve);
        return out;
    }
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
        energy(&mut out, ve);
    }
    out
}

/// The clock of the pits: "06.9" with the tenths small and raised, the sign under them.
fn clock(text: &str) -> [[Option<[u8; 3]>; 32]; 24] {
    let mut out = [[None; 32]; 24];
    const BLUE: [u8; 3] = [70, 200, 255];
    let mut put = |x: i32, y: i32, row: &str, lean: i32| {
        for (c, ch) in row.bytes().enumerate() {
            let col = match ch {
                b'#' => BLUE,
                b'r' => [255, 25, 45],
                b'g' => [50, 255, 150],
                b'w' => [235, 250, 255],
                _ => continue,
            };
            let cx = x + c as i32 + lean;
            if (0..32).contains(&cx) && (0..24).contains(&y) {
                out[y as usize][cx as usize] = Some(col);
            }
        }
    };
    let (time, sign) = text.split_at(text.len() - 1);
    let (whole, tenth) = time.split_once('.').unwrap_or((time, ""));
    let narrow = whole.len() > 2; // (from 100 s on there's no room for the tenths)
    for (k, b) in whole.bytes().enumerate() {
        let x = k as i32 * if narrow { 8 } else { 9 };
        for (r, row) in FIGURES[(b - b'0') as usize].iter().enumerate() {
            let row = if narrow { format!("{}{}", &row[..3], &row[4..]) } else { row.to_string() };
            put(x, 6 + r as i32, &row, (13 - r as i32) / 5);
        }
    }
    if let Some(d) = tenth.bytes().next() {
        for y in [12, 13] {
            put(18, y, "##", 1);
        }
        for (r, row) in TENTHS[(d - b'0') as usize].iter().enumerate() {
            put(23, 1 + r as i32, row, (8 - r as i32) / 4);
        }
    }
    for (r, row) in if sign == "j" { SIGN_J } else { SIGN_P }.iter().enumerate() {
        put(22, 11 + r as i32, row, 0);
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

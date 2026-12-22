//! The game's own trackside TV cameras (models/lmu/track_cams.json, written by
//! tools/track_cams.py): four sets to switch between like in LMU, plus the
//! moving "drone" shots some tracks have. A camera takes over when the car
//! drives through one of its trigger spots and keeps it until the next one's.

use crate::track::to_bevy;
use bevy::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

/// Set 5: the moving shots.
pub const DRONE: u8 = 5;

#[derive(Deserialize, Clone, Debug)]
pub struct GameCam {
    /// bit 0-3 = sets 1-4, bit 4 = drone
    g: u8,
    p: [f32; 3],
    /// widest / longest vertical field of view, degrees
    fov: f32,
    min: f32,
    act: Vec<[f32; 4]>,
    /// fixed camera: the way it looks
    #[serde(default)]
    dir: Option<[f32; 3]>,
    #[serde(default)]
    rate: f32,
    #[serde(default)]
    off: [f32; 3],
    /// moving camera: speed (m/s) and the points it travels through
    #[serde(default)]
    mv: f32,
    #[serde(default)]
    way: Vec<[f32; 3]>,
}

#[derive(Deserialize)]
struct Layout {
    cams: Vec<GameCam>,
}

static CAMS: RwLock<Vec<GameCam>> = RwLock::new(Vec::new());
/// (car, set) -> when each camera takes over: (time, index into CAMS)
type Cuts = Arc<Vec<(f32, usize)>>;
static CUTS: Mutex<Option<HashMap<(u8, u8), Cuts>>> = Mutex::new(None);

/// Load the cameras of the replay's layout ("SPAWEC.scn" -> "SpaWEC").
pub fn load(file: &std::path::Path, scene: &str) -> usize {
    let stem = scene.rsplit(['/', '\\']).next().unwrap_or(scene).split('.').next().unwrap_or("").to_uppercase();
    let cams = std::fs::read(file)
        .ok()
        .and_then(|b| serde_json::from_slice::<HashMap<String, Layout>>(&b).ok())
        .and_then(|m| m.into_iter().find(|(k, _)| k.to_uppercase() == stem))
        .map(|(_, l)| l.cams)
        .unwrap_or_default();
    let n = cams.len();
    *CAMS.write().unwrap() = cams;
    *CUTS.lock().unwrap() = None;
    n
}

/// Which sets (1-4, 5 = drone) this track has.
pub fn sets() -> Vec<u8> {
    let c = CAMS.read().unwrap();
    (1..=DRONE).filter(|s| c.iter().any(|x| x.g >> (s - 1) & 1 == 1)).collect()
}

pub fn label(set: u8) -> String {
    match set {
        0 => "Auto".into(),
        DRONE => "Drone".into(),
        n => format!("TV {n}"),
    }
}

/// The set after this one (for cycling with the key); 0 = the studio's own spots.
pub fn next(set: u8) -> u8 {
    let s = sets();
    s.iter().copied().find(|x| *x > set).or(s.first().copied()).unwrap_or(0)
}

fn car_at(replay: &vcr::Replay, car: u8, t: f32) -> Option<Vec3> {
    replay.cars.get(&car)?.state_at(t).map(|s| to_bevy(s.pos))
}

/// Where a moving camera is, `s` metres along its way.
fn travel(c: &GameCam, mut s: f32) -> Vec3 {
    let mut a = Vec3::from_array(c.p);
    for w in &c.way {
        let b = Vec3::from_array(*w);
        let d = a.distance(b);
        if s <= d {
            return if d > 0.01 { a.lerp(b, s / d) } else { b };
        }
        s -= d;
        a = b;
    }
    a
}

fn cuts(replay: &vcr::Replay, cams: &[GameCam], car: u8, set: u8) -> Cuts {
    if let Some(c) = CUTS.lock().unwrap().get_or_insert_with(HashMap::new).get(&(car, set)) {
        return c.clone();
    }
    let mine: Vec<usize> = (0..cams.len()).filter(|i| cams[*i].g >> (set - 1) & 1 == 1).collect();
    let mut out: Vec<(f32, usize)> = Vec::new();
    let (mut t, mut last) = (replay.start_time, None::<Vec3>);
    while t <= replay.end_time {
        if let Some(p) = car_at(replay, car, t) {
            let q = last.filter(|q| q.distance(p) < 60.0).unwrap_or(p);
            // how deep the car's last step went into a camera's trigger spots (0 = centre, 1 = edge)
            let depth = |i: usize| -> f32 {
                cams[i].act.iter().map(|a| {
                    let c = Vec3::new(a[0], a[1], a[2]);
                    let d = p - q;
                    let k = if d.length_squared() > 1e-4 { ((c - q).dot(d) / d.length_squared()).clamp(0.0, 1.0) } else { 1.0 };
                    let e = q + d * k - c;
                    // (the spots sit on the ideal line; cars run a few metres either side of it)
                    if e.y.abs() < 15.0 { e.with_y(0.0).length() / (a[3] + 4.0) } else { 9.9 }
                }).fold(9.9, f32::min)
            };
            let cur = out.last().map(|(t0, i)| (*t0, *i));
            let near = |i: usize| p.distance(travel(&cams[i], 0.0));
            let want = if set == DRONE || cur.is_none() {
                mine.iter().copied().min_by(|a, b| near(*a).total_cmp(&near(*b)))
            } else {
                mine.iter().copied().map(|i| (depth(i), i)).filter(|x| x.0 < 1.0).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1)
            };
            if let Some(w) = want {
                let stay = if set == DRONE { 6.0 } else { 1.0 };
                let keep = cur.is_some_and(|(t0, i)| i == w || t - t0 < stay || (set != DRONE && depth(i) < 1.0));
                if !keep {
                    out.push((t, w));
                }
            }
            last = Some(p);
        }
        t += 0.1;
    }
    let out = Arc::new(out);
    CUTS.lock().unwrap().get_or_insert_with(HashMap::new).insert((car, set), out.clone());
    out
}

/// Pose and field of view (degrees) of TV set `set` filming `car` at `t`.
pub fn pose(replay: &vcr::Replay, car: u8, set: u8, t: f32) -> Option<(Vec3, Quat, f32)> {
    if !(1..=DRONE).contains(&set) {
        return None;
    }
    let cams = CAMS.read().unwrap();
    let cuts = cuts(replay, &cams, car, set);
    let k = cuts.partition_point(|c| c.0 <= t).max(1) - 1;
    let (t0, i) = *cuts.get(k)?;
    let c = &cams[i];
    let p = car_at(replay, car, t)?;
    let eye = if c.mv > 0.0 { travel(c, (t - t0).max(0.0) * c.mv) } else { Vec3::from_array(c.p) };
    if let Some(d) = c.dir {
        return Some((eye, Transform::default().looking_to(Vec3::from_array(d), Vec3::Y).rotation, c.fov));
    }
    // the operator follows where the car was going a moment ago: on the car while it
    // runs steadily, a little off it when it brakes, turns in or gets on the power
    let lag = (4.0 / c.rate.max(8.0)).clamp(0.1, 0.4);
    let aim = match (car_at(replay, car, t - lag), car_at(replay, car, t - lag - 0.1)) {
        (Some(a), Some(b)) if a.distance(b) < 12.0 => a + (a - b) / 0.1 * lag,
        _ => p,
    };
    let aim = p + (aim - p).clamp_length_max(2.5);
    let off = Vec3::new(-c.off[0], 0.0, c.off[2]).clamp_length_max(2.5);
    let aim = aim + off + Vec3::Y * 0.55;
    // zoom: the car a good quarter of the picture's width, inside what this camera's lens does
    let dist = [0.0f32, 0.25, 0.5, 0.75].iter().filter_map(|b| car_at(replay, car, t - b)).map(|q| eye.distance(q)).sum::<f32>() / 4.0;
    let dist = if t - replay.start_time < 1.0 { eye.distance(p) } else { dist }.max(1.0);
    let want = (2.0 * (4.5 / dist).atan()).to_degrees();
    let fov = want.clamp(c.min.clamp(1.0, c.fov), c.fov.max(1.0));
    // the slight wander of a camera on a tripod, more on a long lens
    let k = (8.0 / fov).clamp(0.3, 2.0) * if c.mv > 0.0 { 2.0 } else { 1.0 };
    let yaw = 0.0008 * k * ((t * 1.3).sin() + 0.5 * (t * 3.7 + 1.0).sin());
    let pitch = 0.0006 * k * ((t * 1.1 + 0.5).sin() + 0.5 * (t * 4.1 + 2.0).sin());
    let rot = Transform::from_translation(eye).looking_at(aim, Vec3::Y).rotation;
    Some((eye, rot * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0), fov))
}

/// (seconds a set's camera changes, camera) for the timeline / tests.
#[allow(dead_code)]
pub fn cut_list(replay: &vcr::Replay, car: u8, set: u8) -> Vec<(f32, Vec3)> {
    let cams = CAMS.read().unwrap();
    cuts(replay, &cams, car, set).iter().map(|(t, i)| (*t, Vec3::from_array(cams[*i].p))).collect()
}

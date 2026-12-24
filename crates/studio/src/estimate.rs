//! How long a render will take, before it starts.
//!
//! A frame's time = what a clear frame costs at these settings on this PC, more with dust and smoke in the picture.
//! What a clear frame costs, how much smoke adds, and how long the scene and the sound take come from the last
//! renders (models/lmu/render_times.json, written by tools/render_eta.py when a render finishes).
//! While a render runs, Blender works out the time left itself (render_eta.py, STUDIO_LEFT).

use crate::export::{Engine, ExportSettings};
use crate::rot_to_bevy;
use crate::to_bevy;
use bevy::prelude::*;
use std::sync::Mutex;

/// The camera at a replay time: place, rotation, vertical field of view in degrees.
pub type CamAt<'a> = &'a dyn Fn(f32) -> Option<(Vec3, Quat, f32)>;

/// One finished render (or the defaults measured on Dec 24).
#[derive(serde::Deserialize, Clone, Copy)]
struct Past {
    cycles: bool,
    /// megapixels (of 1920x1080) times samples
    work: f32,
    /// seconds for a frame with a clear view
    clear: f32,
    /// a frame full of smoke takes 1 + this times as long
    smoke: f32,
    /// seconds before the first frame
    build: f32,
    /// seconds after the last one, and more of them per second of video
    tail: f32,
    #[serde(default)]
    tail_per_s: f32,
}

fn past() -> Vec<Past> {
    std::fs::read_to_string(crate::models_dir().join("lmu/render_times.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// A car throwing up dust (gravel) or tyre smoke (a slide): when, where, how much.
struct Puff {
    t: f32,
    at: Vec3,
    much: f32,
}

/// Share of the smoke-filled worst case in each of the frames at `times`, 0..1.
pub fn smoke(replay: &vcr::Replay, cam: CamAt, times: &[f32]) -> Vec<f32> {
    let (Some(&t0), Some(&t1)) = (times.first(), times.last()) else { return Vec::new() };
    let mut puffs: Vec<Puff> = Vec::new();
    let step = 0.1f32.max((t1 - t0) / 6000.0);
    for (id, car) in &replay.cars {
        let mut last = [f32::MIN; 2];
        let mut t = t0;
        while t <= t1 {
            let now = t;
            t += step;
            let (Some(s), Some((c, _, _))) = (car.state_at(now), cam(now)) else { continue };
            let at = to_bevy(s.pos);
            if at.distance(c) > 150.0 {
                t += 0.3; // far off: look less often
                continue;
            }
            let (Some(a), Some(b)) = (car.state_at(now - 0.05), car.state_at(now + 0.05)) else { continue };
            let v = (to_bevy(b.pos) - to_bevy(a.pos)) / 0.1;
            let speed = v.length();
            if !(6.0..130.0).contains(&speed) {
                continue;
            }
            let wheels = crate::cams::tyres_on_loose(replay, *id, now);
            let side = v.dot(rot_to_bevy(s.rot) * Vec3::X).abs();
            for (k, much) in [(0, wheels as f32 / 2.0), (1, if side > 5.0 { 0.5 } else { 0.0 })] {
                if much > 0.0 && now - last[k] > 0.4 {
                    last[k] = now;
                    puffs.push(Puff { t: now, at, much: much.min(1.0) });
                }
            }
        }
    }
    times
        .iter()
        .map(|&t| {
            let Some((c, r, fov)) = cam(t) else { return 0.0 };
            let half = (fov.to_radians() / 2.0).tan().max(0.02);
            let ahead = r * Vec3::NEG_Z;
            let mut sum = 0.0;
            for p in puffs.iter().filter(|p| p.t <= t && t - p.t < 25.0) {
                let age = t - p.t;
                let size = 2.0 + 2.5 * age.powf(0.8);
                let to = p.at + Vec3::Y * 1.5 - c;
                let dist = to.length();
                if dist > size {
                    let edge = (half * 1.8).atan() + (size / dist).asin();
                    if to.angle_between(ahead) > edge {
                        continue;
                    }
                }
                sum += p.much * (size / dist.max(size * 0.7) / half).min(1.5).powi(2) * (-age / 9.0).exp();
            }
            1.0 - (-sum * 1.2).exp()
        })
        .collect()
}

/// (seconds in total, share of the frames with a good deal of smoke)
/// `riding`: the camera is in a car the whole way (its picture is rendered smaller, see render_blender.py "rendered at")
pub fn total(settings: &ExportSettings, frames: u32, smoke: &[f32], riding: bool) -> (f32, f32) {
    let cycles = matches!(settings.engine, Engine::Cycles);
    let samples = if cycles { settings.cycles_samples } else { settings.eevee_samples };
    let (mut size, mut samples) = (1.0f32, samples as f32);
    if cycles {
        let lines = 1.3 * settings.camera_lines as f32;
        if settings.real_camera && riding && lines < settings.height as f32 {
            size = (lines / settings.height as f32).max(0.4);
        }
        if settings.speed >= 2 {
            (size, samples) = (size.min(0.6), samples.min(14.0));
        } else if settings.speed == 1 && settings.denoise && samples <= 64.0 {
            (size, samples) = (size.min(0.8), (samples * 0.8).round().max(12.0));
        }
    }
    let work = (settings.width * settings.height) as f32 / 2_073_600.0 * size * size * samples;
    let n = frames as f32;
    let hazy = smoke.iter().filter(|&&s| s > 0.3).count() as f32 / smoke.len().max(1) as f32;
    let mean = smoke.iter().sum::<f32>() / smoke.len().max(1) as f32;
    if !cycles {
        return (60.0 + n * 2.0 * (settings.width * settings.height) as f32 / 2_073_600.0, hazy);
    }
    let mut known: Vec<(f32, Past)> = Vec::new();
    for (k, p) in past().into_iter().rev().filter(|p| p.cycles && p.work > 0.0).take(12).enumerate() {
        // newer renders and ones with like settings count for more
        known.push(((-(k as f32) / 4.0).exp() / (0.15 + (work / p.work).ln().abs()), p));
    }
    if known.is_empty() {
        known.push((1.0, Past { cycles: true, work: 8.3, clear: 13.3, smoke: 1.0, build: 110.0, tail: 25.0, tail_per_s: 1.5 }));
    }
    let sum: f32 = known.iter().map(|k| k.0).sum();
    let avg = |f: &dyn Fn(&Past) -> f32| known.iter().map(|(w, p)| w * f(p)).sum::<f32>() / sum;
    // about a third of a frame's time doesn't grow with the samples (moving the scene on, noise filter)
    let clear = avg(&|p| p.clear * (0.35 + 0.65 * work / p.work));
    let k = avg(&|p| p.smoke);
    let video = n / settings.fps.max(1) as f32;
    (avg(&|p| p.build) + n * clear * (1.0 + k * mean) + avg(&|p| p.tail + p.tail_per_s * video), hazy)
}

/// The smoke along the current camera path, for the panel: worked out again when the path changes.
struct Path {
    key: String,
    when: std::time::Instant,
    smoke: Vec<f32>,
    riding: bool,
}
static PATH: Mutex<Option<Path>> = Mutex::new(None);

pub fn watch(loaded: Option<Res<crate::Loaded>>, cam_path: Res<crate::path::CamPath>) {
    let Some(l) = loaded else { return };
    let Some((t0, t1)) = cam_path.span().filter(|s| s.1 > s.0) else { return };
    let mut g = PATH.lock().unwrap();
    if g.as_ref().is_some_and(|p| p.when.elapsed().as_secs_f32() < 1.0) {
        return; // (while a keyframe is being dragged)
    }
    let key = format!("{}{}", l.name, serde_json::to_string(&cam_path.keys).unwrap_or_default());
    if g.as_ref().is_some_and(|p| p.key == key) {
        return;
    }
    let cam = |t: f32| crate::cams::path_pose(&cam_path, &l.replay, &l.odo, &l.tv_spots, &l.fan_spots, &l.onboards, t);
    let n = (((t1 - t0) * 2.0) as usize).clamp(20, 600);
    let times: Vec<f32> = (0..=n).map(|i| t0 + (t1 - t0) * i as f32 / n as f32).collect();
    let smoke = smoke(&l.replay, &cam, &times);
    *g = Some(Path { key, when: std::time::Instant::now(), smoke, riding: rides(&cam_path) });
}

/// Every key sits in a car.
pub fn rides(path: &crate::path::CamPath) -> bool {
    !path.keys.is_empty() && path.keys.iter().all(|k| matches!(k.cam, crate::path::KeyCam::Onboard { .. }))
}

/// "about 1h 05m to render, smoke or dust in 40% of it"
pub fn line(settings: &ExportSettings, frames: u32) -> String {
    let g = PATH.lock().unwrap();
    let (secs, hazy) = total(settings, frames, g.as_ref().map_or(&[], |p| &p.smoke), g.as_ref().is_some_and(|p| p.riding));
    let hazy = if hazy > 0.02 { format!(" · smoke or dust in {:.0}% of it", hazy * 100.0) } else { String::new() };
    format!("{frames} frames · about {} to render{hazy}", crate::fmt_dur((secs / 60.0).ceil() * 60.0).replace(" 00s", ""))
}

/// `--estimate shot.json`: what this would have said about a render that was made.
pub fn report(shot: &str) {
    let s: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(shot).expect("shot.json")).expect("json");
    let r = vcr::Replay::open(std::path::Path::new(s["replay_path"].as_str().unwrap_or(""))).expect("replay");
    println!("{} loose ground triangles", crate::cams::load_loose(s["track_name"].as_str().unwrap_or("")));
    let cam: Vec<Vec<f32>> = serde_json::from_value(s["camera"].clone()).expect("camera");
    let (t0, fps) = (s["start_time"].as_f64().unwrap() as f32, s["fps"].as_f64().unwrap() as f32);
    let at = |t: f32| {
        let c = cam.get((((t - t0) * fps).round() as usize).min(cam.len() - 1))?;
        Some((Vec3::new(c[0], c[1], c[2]), Quat::from_xyzw(c[3], c[4], c[5], c[6]), c[7]))
    };
    let times: Vec<f32> = (0..cam.len()).map(|i| t0 + i as f32 / fps).collect();
    let clock = std::time::Instant::now();
    let v = smoke(&r, &at, &times);
    println!("worked out in {:?}", clock.elapsed());
    if let Some(f) = std::env::args().nth(3) {
        let _ = std::fs::write(f, serde_json::to_string(&v).unwrap_or_default());
    }
    for c in v.chunks((v.len() / 12).max(1)) {
        print!("{:.2} ", c.iter().sum::<f32>() / c.len() as f32);
    }
    let set = ExportSettings {
        width: s["width"].as_u64().unwrap() as u32,
        height: s["height"].as_u64().unwrap() as u32,
        cycles_samples: s["samples"].as_u64().unwrap() as u32,
        engine: Engine::Cycles,
        fps: fps as u32,
        denoise: s["denoise"].as_bool().unwrap_or(false),
        ..default()
    };
    let (secs, hazy) = total(&set, cam.len() as u32, &v, std::env::args().any(|a| a == "onboard"));
    println!("\nestimate {} (smoke in {:.0}%)", crate::fmt_dur(secs), hazy * 100.0);
}

//! How long a render will take, before it starts.
//!
//! A frame's time = what a clear frame costs at these settings on this PC, more with dust and smoke in the picture.
//! What a clear frame costs, how much smoke adds, and how long the scene and the sound take come from the last
//! renders (models/lmu/render_times.json, written by tools/render_eta.py while a render runs and when it finishes).
//! What renders and what cleans up the noise (graphics card or processor) is noted with each: the noise filter is timed
//! by itself, and the rest is carried over from one device to the other until that one has been used too.
//! While a render runs, Blender works out the time left itself (render_eta.py, STUDIO_LEFT).

use crate::export::{Engine, ExportSettings};
use crate::rot_to_bevy;
use crate::to_bevy;
use bevy::prelude::*;
use std::sync::Mutex;

/// The camera at a replay time: place, rotation, vertical field of view in degrees.
pub type CamAt<'a> = &'a dyn Fn(f32) -> Option<(Vec3, Quat, f32)>;

/// One finished render (or the defaults measured on Dec 24).
#[derive(serde::Deserialize, Clone)]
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
    /// megapixels a frame (1 = 1920x1080)
    #[serde(default = "old_mp")]
    mp: f32,
    /// "gpu" or "cpu"; and "off" for the noise filter
    #[serde(default)]
    render: Option<String>,
    #[serde(default)]
    denoise: Option<String>,
    /// seconds the noise filter takes for a 1920x1080 picture
    #[serde(default)]
    den_s: Option<f32>,
    #[serde(default = "yes")]
    smoke_known: bool,
    #[serde(default)]
    frames: u32,
    /// the estimate before it started, and what it took
    #[serde(default)]
    said: Option<f32>,
    #[serde(default)]
    took: Option<f32>,
}

fn yes() -> bool {
    true
}
fn old_mp() -> f32 {
    0.64
}

impl Past {
    fn none() -> Self {
        Self {
            cycles: true, work: 0.0, clear: 0.0, smoke: 0.55, build: 0.0, tail: 0.0, tail_per_s: 0.0, mp: 0.64, render: None,
            denoise: None, den_s: None, smoke_known: true, frames: 200, said: None, took: None,
        }
    }
    fn render(&self) -> &str {
        self.render.as_deref().unwrap_or("gpu")
    }
    /// (the renders before this was noted had it on the processor: the card wasn't let in yet)
    fn denoise(&self) -> &str {
        self.denoise.as_deref().unwrap_or("cpu")
    }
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

/// What renders, and what cleans up the noise, as noted in render_times.json.
fn devices(settings: &ExportSettings) -> (&'static str, &'static str) {
    if !matches!(settings.engine, Engine::Cycles) {
        return ("gpu", "off");
    }
    let render = if settings.render_cpu { "cpu" } else { "gpu" };
    let denoise = match (settings.denoise || settings.speed >= 2, settings.denoise_cpu) {
        (false, _) => "off",
        (true, false) => "gpu",
        (true, true) => "cpu",
    };
    (render, denoise)
}

/// Moving the scene on to the next frame costs about as much as this many samples of a 1920x1080 picture on the card.
const SCENE: f32 = 4.5;

/// How many times longer the samples take on the processor than on the card, until both have been used here
/// (an RX 6600 with ray tracing hardware against a Ryzen 7 5800X).
const CPU_SLOWER: f32 = 7.0;

/// Seconds the noise filter takes for a 1920x1080 picture: as timed here, or as on the PC this was made on.
fn denoise_secs(past: &[Past], dev: &str) -> f32 {
    let mut t: Vec<f32> = past.iter().rev().filter(|p| p.denoise() == dev).filter_map(|p| p.den_s).take(5).collect();
    t.sort_by(f32::total_cmp);
    match (t.get(t.len() / 2), dev) {
        (Some(&s), "gpu" | "cpu") => s,
        (None, "gpu") => 1.0,
        (None, "cpu") => 4.5,
        _ => 0.0,
    }
}

/// How many times longer the samples take on the processor, from renders done on both.
fn cpu_slower(past: &[Past]) -> f32 {
    let rate = |dev: &str| {
        let mut v: Vec<f32> = past
            .iter()
            .rev()
            .filter(|p| p.cycles && p.work > 0.0 && p.render() == dev)
            .take(6)
            .map(|p| (p.clear - denoise_secs(past, p.denoise()) * p.mp).max(0.3 * p.clear) / (SCENE + p.work))
            .collect();
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied()
    };
    match (rate("cpu"), rate("gpu")) {
        (Some(c), Some(g)) => (c / g).clamp(1.0, 40.0),
        _ => CPU_SLOWER,
    }
}

/// (seconds in total, share of the frames with a good deal of smoke)
/// `riding`: the camera is in a car the whole way (its picture is rendered smaller, see render_blender.py "rendered at")
pub fn total(settings: &ExportSettings, frames: u32, smoke: &[f32], riding: bool) -> (f32, f32) {
    from(&past(), settings, frames, smoke, riding)
}

fn from(past: &[Past], settings: &ExportSettings, frames: u32, smoke: &[f32], riding: bool) -> (f32, f32) {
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
    let mp = (settings.width * settings.height) as f32 / 2_073_600.0 * size * size;
    let work = mp * samples;
    let n = frames as f32;
    let hazy = smoke.iter().filter(|&&s| s > 0.3).count() as f32 / smoke.len().max(1) as f32;
    let mean = smoke.iter().sum::<f32>() / smoke.len().max(1) as f32;
    let (render, denoise) = devices(settings);
    let slower = cpu_slower(past);
    let mut known: Vec<(f32, Past)> = Vec::new();
    for (k, p) in past.iter().rev().filter(|p| p.cycles == cycles && p.work > 0.0).take(20).enumerate() {
        // newer renders and ones with like settings count for more, ones on the same device most of all
        let mut w = (-(k as f32) / 5.0).exp() / (0.15 + (work / p.work).ln().abs()) * (p.frames as f32 / 60.0).clamp(0.3, 1.0);
        if p.render() != render {
            w *= 0.05;
        }
        if p.denoise() != denoise {
            w *= 0.4;
        }
        known.push((w, p.clone()));
    }
    if known.is_empty() {
        let first = Past { cycles, work: 8.3, clear: 13.3, smoke: 1.0, build: 110.0, tail: 25.0, tail_per_s: 1.5, ..Past::none() };
        // (EEVEE: 2 s a frame at 15 samples)
        known.push((1.0, if cycles { first } else { Past { work: 15.0, clear: 2.0, mp: 1.0, denoise: Some("off".into()), build: 60.0, ..first } }));
    }
    let sum: f32 = known.iter().map(|k| k.0).sum();
    let avg = |f: &dyn Fn(&Past) -> f32| known.iter().map(|(w, p)| w * f(p)).sum::<f32>() / sum;
    // a frame = moving the scene on (the same for a small and a large picture, the processor's work either way) + the
    // samples + the noise filter
    let clear = avg(&|p| {
        let core = (p.clear - denoise_secs(past, p.denoise()) * p.mp).max(0.3 * p.clear);
        let (was, now) = (if p.render() == "cpu" { slower } else { 1.0 }, if render == "cpu" { slower } else { 1.0 });
        core * (SCENE + now * work) / (SCENE + was * p.work)
    });
    let filter = denoise_secs(past, denoise) * mp;
    // only renders that had some smoke in them know what smoke costs
    let (ks, kw) = known.iter().filter(|k| k.1.smoke_known).fold((0.0, 0.0), |a, (w, p)| (a.0 + w * p.smoke, a.1 + w));
    let k = if kw > 0.0 { ks / kw } else { 0.55 };
    let video = n / settings.fps.max(1) as f32;
    (avg(&|p| p.build) + n * (clear * (1.0 + k * mean) + filter) + avg(&|p| p.tail + p.tail_per_s * video), hazy)
}

/// How well the time is known for these settings, for the tooltip.
pub fn learned(settings: &ExportSettings) -> String {
    let past = past();
    let (render, denoise) = devices(settings);
    let cycles = matches!(settings.engine, Engine::Cycles);
    let like = past.iter().filter(|p| p.cycles == cycles && p.render() == render && p.denoise() == denoise).count();
    let mut s = match like {
        0 if past.is_empty() => "A first guess: it learns from every render, also ones you stop.".to_string(),
        0 => "Nothing was rendered with this choice yet, so it's worked out from your other renders. It learns from every render, also ones you stop.".to_string(),
        1 => "Learned from 1 render with this choice (and your others). It gets better with every render.".to_string(),
        n => format!("Learned from {n} renders with this choice (and your others). It gets better with every render."),
    };
    if let Some((said, took)) = past.iter().rev().find_map(|p| p.said.zip(p.took)) {
        s += &format!("\nLast one: said {}, took {}.", crate::fmt_dur(said), crate::fmt_dur(took));
    }
    s + "\nWhere cars throw up dust or tyre smoke near this camera counts too."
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
        denoise_cpu: s["denoise_cpu"].as_bool().unwrap_or(false),
        render_cpu: s["cycles_cpu"].as_bool().unwrap_or(false),
        ..default()
    };
    let (secs, hazy) = total(&set, cam.len() as u32, &v, std::env::args().any(|a| a == "onboard"));
    println!("\nestimate {} (smoke in {:.0}%)", crate::fmt_dur(secs), hazy * 100.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn past(render: &str, denoise: &str, clear: f32, den_s: Option<f32>) -> Past {
        Past { cycles: true, work: 32.0, clear, mp: 0.64, frames: 300, render: Some(render.into()), denoise: Some(denoise.into()), den_s, build: 100.0, tail: 25.0, ..Past::none() }
    }
    fn set(render_cpu: bool, denoise: bool, denoise_cpu: bool) -> ExportSettings {
        ExportSettings { engine: Engine::Cycles, width: 1920, height: 1080, fps: 30, cycles_samples: 50, speed: 0, real_camera: false, render_cpu, denoise, denoise_cpu, ..default() }
    }
    fn frame(h: &[Past], s: &ExportSettings) -> f32 {
        (from(h, s, 1000, &[], false).0 - from(h, s, 0, &[], false).0) / 1000.0
    }

    #[test]
    fn devices_change_the_time() {
        let h = [past("gpu", "cpu", 9.0, Some(5.0)), past("gpu", "gpu", 6.4, Some(1.0))];
        let (off, gpu, cpu) = (frame(&h, &set(false, false, false)), frame(&h, &set(false, true, false)), frame(&h, &set(false, true, true)));
        assert!((gpu - off - 1.0).abs() < 0.05, "{off} {gpu}");
        assert!((cpu - off - 5.0).abs() < 0.05, "{off} {cpu}");
        assert!(frame(&h, &set(true, true, false)) > 3.0 * gpu);
    }

    #[test]
    fn it_learns() {
        // the processor turns out to be 3 times slower than the card, not 7
        let mut h = vec![past("gpu", "off", 6.0, None)];
        let guess = frame(&h, &set(true, false, false));
        for _ in 0..3 {
            h.push(past("cpu", "off", 18.0, None));
        }
        let known = frame(&h, &set(true, false, false));
        assert!(known < 0.65 * guess, "{guess} {known}");
        // and the card's own time hardly moves
        assert!((frame(&h, &set(false, false, false)) / frame(&h[..1], &set(false, false, false)) - 1.0).abs() < 0.35);
    }

    #[test]
    fn small_render_doesnt_mislead() {
        // a tiny test render (854x480, 24 samples) must not make a full-size one look many times slower than it is
        let mut h = vec![Past { work: 8.32, clear: 16.5, ..past("gpu", "off", 0.0, None) }];
        let big = frame(&h, &set(false, false, false));
        h.push(Past { work: 2.4, mp: 0.127, clear: 7.0, ..past("gpu", "off", 0.0, None) });
        let after = frame(&h, &set(false, false, false));
        assert!((after / big - 1.0).abs() < 0.25, "{big} {after}");
    }

    #[test]
    fn old_file_reads() {
        let h: Vec<Past> = serde_json::from_str(r#"[{"cycles": true, "work": 8.32, "clear": 16.5, "smoke": 0.54, "build": 100, "tail": 24.0, "tail_per_s": 1.5, "frames": 200, "when": "2026-12-24 12:18"}]"#).unwrap();
        assert_eq!((h[0].render(), h[0].denoise()), ("gpu", "cpu"));
    }
}

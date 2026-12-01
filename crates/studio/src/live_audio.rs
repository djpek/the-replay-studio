//! Live sound in the viewport: a light preview mix (the Blender export has
//! the full engine_audio.py mix). Each car near the camera plays short engine
//! loops rendered from its own game sound bank (tools/live_audio.py:
//! 3 engine speeds x on/off throttle), crossfaded and pitched by the replay's
//! rpm and throttle, with distance, stereo pan and Doppler; plus wind from the
//! camera's speed. Mixed here in a thread and streamed to PipeWire (pw-cat),
//! so it needs no audio libraries.

use bevy::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};

use crate::track::to_bevy;

const RATE: u32 = 48000;
const MAX_CARS: usize = 6;
const RANGE: f32 = 220.0;

#[derive(Clone)]
struct Voice {
    data: Arc<Vec<f32>>,
    pos: f64,
    rate: f32,
    gl: f32,
    gr: f32,
    cur: [f32; 3],
}

impl Voice {
    fn new(data: Arc<Vec<f32>>) -> Self {
        Self { data, pos: 0.0, rate: 1.0, gl: 0.0, gr: 0.0, cur: [0.0, 0.0, 1.0] }
    }
}

#[derive(Default)]
struct Mix {
    voices: HashMap<(u8, u8), Voice>,
}

struct Pack {
    rpms: Vec<f32>,
    on: Vec<Arc<Vec<f32>>>,
    off: Vec<Arc<Vec<f32>>>,
    /// cockpit-bank loops with the onboard mic EQ (camera riding in the car)
    on_in: Option<Vec<Arc<Vec<f32>>>>,
    off_in: Option<Vec<Arc<Vec<f32>>>>,
}

/// Throttle easing like the game's filteredThrottle (s): the replay's
/// throttle is coarse and flickers, so the sound followed every jump.
const THR_ATTACK: f32 = 0.22;
const THR_RELEASE: f32 = 0.10;
/// Onboard cameras sit left of centre: real onboard audio is ~6 dB left-heavy.
const ONBOARD_RIGHT: f32 = 0.51;

#[derive(Resource)]
pub struct LiveAudio {
    pub enabled: bool,
    pub volume: f32,
    pub wind: bool,
    /// wind loudness on its own (1 = 100%, up to 3 = 300%)
    pub wind_volume: f32,
    mix: Arc<Mutex<Mix>>,
    started: bool,
    failed: bool,
    packs: HashMap<String, Option<Arc<Pack>>>,
    wind_data: Option<Arc<Vec<f32>>>,
    last_cam: Option<Vec3>,
    cam_vel: Vec3,
    thr: HashMap<u8, f32>,
}

impl Default for LiveAudio {
    fn default() -> Self {
        Self {
            enabled: false,
            volume: 0.7,
            wind: true,
            wind_volume: 1.0,
            mix: default(),
            started: false,
            failed: false,
            packs: default(),
            wind_data: None,
            last_cam: None,
            cam_vel: Vec3::ZERO,
            thr: default(),
        }
    }
}

fn read_wav(path: &std::path::Path) -> Option<Arc<Vec<f32>>> {
    let b = std::fs::read(path).ok()?;
    // find the "data" chunk
    let mut i = 12;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32::from_le_bytes(b[i + 4..i + 8].try_into().ok()?) as usize;
        if id == b"data" {
            let d = &b[i + 8..(i + 8 + len).min(b.len())];
            return Some(Arc::new(
                d.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
            ));
        }
        i += 8 + len;
    }
    None
}

fn load_pack(car: &str) -> Option<Arc<Pack>> {
    let d = crate::models_dir().join("lmu/audio").join(car);
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("meta.json")).ok()?).ok()?;
    let rpms: Vec<f32> = meta["rpms"].as_array()?.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
    let mut on = vec![];
    let mut off = vec![];
    for r in &rpms {
        on.push(read_wav(&d.join(format!("r{}_on.wav", *r as i32)))?);
        off.push(read_wav(&d.join(format!("r{}_off.wav", *r as i32)))?);
    }
    let (mut on_in, mut off_in) = (None, None);
    if meta["inside"].as_bool() == Some(true) {
        let a: Option<Vec<_>> = rpms.iter().map(|r| read_wav(&d.join(format!("r{}_on_in.wav", *r as i32)))).collect();
        let b: Option<Vec<_>> = rpms.iter().map(|r| read_wav(&d.join(format!("r{}_off_in.wav", *r as i32)))).collect();
        if a.is_some() && b.is_some() {
            on_in = a;
            off_in = b;
        }
    }
    Some(Arc::new(Pack { rpms, on, off, on_in, off_in }))
}

/// Start the mixer thread feeding pw-cat.
fn start(mix: Arc<Mutex<Mix>>) -> std::io::Result<()> {
    let mut child = std::process::Command::new("pw-cat")
        .args(["--playback", "--format", "f32", "--rate", "48000", "--channels", "2", "--latency", "40ms", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    std::thread::spawn(move || {
        const BLOCK: usize = 480; // 10 ms
        let t0 = std::time::Instant::now();
        let mut written: u64 = 0;
        let mut buf = vec![0f32; BLOCK * 2];
        loop {
            // stay ~60 ms ahead of real time (low latency, no pipe backlog)
            let ahead = written as f64 / RATE as f64 - t0.elapsed().as_secs_f64();
            if ahead > 0.06 {
                std::thread::sleep(std::time::Duration::from_millis(3));
                continue;
            }
            buf.iter_mut().for_each(|x| *x = 0.0);
            {
                let mut m = mix.lock().unwrap();
                for v in m.voices.values_mut() {
                    let n = v.data.len();
                    if n < 2 {
                        continue;
                    }
                    let [l0, r0, k0] = v.cur;
                    let (l1, r1, k1) = (v.gl, v.gr, v.rate);
                    if l0 < 1e-5 && r0 < 1e-5 && l1 < 1e-5 && r1 < 1e-5 {
                        v.pos = (v.pos + k1 as f64 * BLOCK as f64) % n as f64;
                        v.cur = [0.0, 0.0, k1];
                        continue;
                    }
                    for i in 0..BLOCK {
                        let a = i as f32 / BLOCK as f32;
                        let (l, r, k) = (l0 + (l1 - l0) * a, r0 + (r1 - r0) * a, k0 + (k1 - k0) * a);
                        let p = v.pos as usize % n;
                        let fr = (v.pos - v.pos.floor()) as f32;
                        let s = v.data[p] * (1.0 - fr) + v.data[(p + 1) % n] * fr;
                        buf[2 * i] += s * l;
                        buf[2 * i + 1] += s * r;
                        v.pos += k as f64;
                        if v.pos >= n as f64 {
                            v.pos -= n as f64;
                        }
                    }
                    v.cur = [l1, r1, k1];
                }
            }
            for x in buf.iter_mut() {
                *x = x.tanh(); // soft limit
            }
            let bytes: Vec<u8> = buf.iter().flat_map(|x| x.to_le_bytes()).collect();
            if stdin.write_all(&bytes).is_err() {
                break;
            }
            written += BLOCK as u64;
        }
        let _ = child.kill();
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn live_audio(
    mut la: ResMut<LiveAudio>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    lmu: Res<crate::LmuAssets>,
    cam: Query<&GlobalTransform, With<crate::MainCam>>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    flags: Res<crate::UiFlags>,
    job: Res<crate::export::RenderJob>,
) {
    if keys.just_pressed(KeyCode::KeyM) && !flags.egui_keyboard {
        la.enabled = !la.enabled;
    }
    let rendering = job.0.lock().map(|s| s.running).unwrap_or(false);
    let Ok(cam) = cam.single() else { return };
    let cp = cam.translation();
    let dt = time.delta_secs().max(1e-4);
    if let Some(last) = la.last_cam {
        let v = (cp - last) / dt;
        // ignore cuts / jumps
        let v = if v.length() > 150.0 { Vec3::ZERO } else { v };
        la.cam_vel = la.cam_vel.lerp(v, (dt * 6.0).min(1.0));
    }
    la.last_cam = Some(cp);
    let active = la.enabled && !rendering && loaded.is_some();
    if active && !la.started && !la.failed {
        match start(la.mix.clone()) {
            Ok(()) => la.started = true,
            Err(e) => {
                warn!("live sound: couldn't start pw-cat: {e}");
                la.failed = true;
            }
        }
    }
    if !la.started {
        return;
    }
    if la.wind_data.is_none() {
        la.wind_data = read_wav(&crate::models_dir().join("lmu/audio/wind.wav"));
    }
    let mut targets: HashMap<(u8, u8), (f32, f32, f32)> = HashMap::new();
    let mut new_data: Vec<((u8, u8), Arc<Vec<f32>>)> = vec![];
    if let (true, Some(l)) = (active && playback.playing, loaded.as_ref()) {
        let t = playback.t;
        let right = cam.right().as_vec3();
        let mut near: Vec<(u8, f32)> = l
            .replay
            .cars
            .iter()
            .filter_map(|(id, c)| c.state_at(t).map(|s| (*id, to_bevy(s.pos).distance(cp))))
            .filter(|(_, d)| *d < RANGE)
            .collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1));
        near.truncate(MAX_CARS);
        let speed = playback.speed.max(0.05);
        for (id, dist) in near {
            let Some(car) = l.replay.cars.get(&id) else { continue };
            let Some(s) = car.state_at(t) else { continue };
            let model = l
                .replay
                .driver(id)
                .and_then(|d| lmu.vehicles.get(&d.vehicle.to_uppercase()))
                .map(|v| v.car.clone())
                .unwrap_or_default();
            let pack = la.packs.entry(model.clone()).or_insert_with(|| load_pack(&model)).clone();
            let Some(pack) = pack else { continue };
            let p = to_bevy(s.pos);
            let vcar = match (car.state_at(t - 0.05), car.state_at(t + 0.05)) {
                (Some(a), Some(b)) => (to_bevy(b.pos) - to_bevy(a.pos)) / 0.1,
                _ => Vec3::ZERO,
            };
            let vcar = if vcar.length() > 150.0 { Vec3::ZERO } else { vcar };
            let rpm = if s.rpm > 100.0 { s.rpm } else { 2500.0 + vcar.length() * 80.0 };
            let raw = s.throttle.clamp(0.0, 1.0);
            let gdt = dt * speed;
            let st = la.thr.entry(id).or_insert(raw);
            let tau = if raw > *st { THR_ATTACK } else { THR_RELEASE };
            *st += (raw - *st) * (1.0 - (-gdt / tau).exp());
            let thr = *st;
            // riding in this car: its cockpit recording, no falloff / Doppler,
            // left-heavy like a real onboard camera
            let onboard = dist < 3.0 && pack.on_in.is_some();
            let dir = (p - cp).normalize_or_zero();
            let doppler = if onboard { 1.0 } else { ((343.0 + dir.dot(la.cam_vel)) / (343.0 + dir.dot(vcar))).clamp(0.5, 2.0) };
            let att = 6.0 / dist.max(6.0);
            let side = dir.dot(right).clamp(-1.0, 1.0);
            let (pl, pr) = if onboard {
                (0.8, 0.8 * ONBOARD_RIGHT)
            } else {
                ((0.5 * (1.0 - side)).sqrt(), (0.5 * (1.0 + side)).sqrt())
            };
            // crossfade between the rpm points
            let n = pack.rpms.len();
            let mut w = vec![0f32; n];
            if rpm <= pack.rpms[0] {
                w[0] = 1.0;
            } else if rpm >= pack.rpms[n - 1] {
                w[n - 1] = 1.0;
            } else {
                for i in 0..n - 1 {
                    if rpm >= pack.rpms[i] && rpm <= pack.rpms[i + 1] {
                        let a = (rpm - pack.rpms[i]) / (pack.rpms[i + 1] - pack.rpms[i]);
                        w[i] = (1.0 - a).sqrt();
                        w[i + 1] = a.sqrt();
                    }
                }
            }
            let (on_set, off_set, base) = match (onboard, &pack.on_in, &pack.off_in) {
                (true, Some(a), Some(b)) => (a, b, 100usize),
                _ => (&pack.on, &pack.off, 0usize),
            };
            for i in 0..n {
                for (j, (data, tw)) in [(&on_set[i], thr.sqrt()), (&off_set[i], (1.0 - thr).sqrt())].into_iter().enumerate() {
                    let key = (id, (base + i * 2 + j) as u8);
                    let g = la.volume * att * w[i] * tw;
                    let rate = (rpm / pack.rpms[i] * speed * doppler).clamp(0.25, 4.0);
                    targets.insert(key, (g * pl, g * pr, rate));
                    new_data.push((key, data.clone()));
                }
            }
        }
        if la.wind {
            if let Some(wd) = la.wind_data.clone() {
                let v = la.cam_vel.length();
                let g = la.wind_volume * 0.35 * ((v / 70.0).powi(2)).min(2.0);
                targets.insert((255, 0), (g * 0.7, g * 0.7, 1.0));
                new_data.push(((255, 0), wd));
            }
        }
    }
    let mut m = la.mix.lock().unwrap();
    for (key, data) in new_data {
        m.voices.entry(key).or_insert_with(|| Voice::new(data));
    }
    // voices no longer wanted fade out, then go
    m.voices.retain(|k, v| {
        if let Some((l, r, k2)) = targets.get(k) {
            v.gl = *l;
            v.gr = *r;
            v.rate = *k2;
            true
        } else {
            let keep = v.cur[0] > 1e-4 || v.cur[1] > 1e-4;
            v.gl = 0.0;
            v.gr = 0.0;
            keep
        }
    });
}

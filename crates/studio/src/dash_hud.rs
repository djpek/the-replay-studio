//! The real dash screens. LMU draws its dash values at runtime on top of a
//! per-car background texture that carries the labels (RPM, SPEED, LAP DELTA,
//! TYRE DATA ...). This keeps that background and writes our values into the
//! same slots, from tools/dash_layouts.json, so the screen looks like the
//! game's. Cars without a layout keep the generic wheel dash (dash.rs).
//!
//! What the replay gives us: speed, rpm, throttle, brake, position on track.
//! From that: gear (speed/rpm ratio clusters), laps / last lap / best lap
//! (crossings of the track line), live delta and predicted lap, race position.
//! Fuel / virtual energy run down with distance and refill at pit stops; temps
//! and tyre temps are plausible simulations (the replay doesn't record them).

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont, VariableFont};
use bevy::asset::RenderAssetUsages;
use bevy::gltf::GltfMaterialName;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use std::collections::HashMap;
use std::sync::OnceLock;

static FONT_BYTES: &[u8] = include_bytes!("../fonts/Oxanium.ttf");

fn font() -> &'static FontRef<'static> {
    static F: OnceLock<FontRef<'static>> = OnceLock::new();
    F.get_or_init(|| {
        let mut f = FontRef::try_from_slice(FONT_BYTES).expect("dash font");
        f.set_variation(b"wght", 650.0);
        f
    })
}

#[derive(serde::Deserialize, Clone, Default)]
pub struct Field {
    /// value key, or "=TEXT" for a fixed label
    #[serde(default)]
    pub k: String,
    #[serde(default)]
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    #[serde(default)]
    pub h: f32,
    /// bar filled by a fraction ("rpm", "soc", "fuel", "ve", "thr", "brk") in `rect`
    #[serde(default)]
    pub bar: Option<String>,
    /// darken the unfilled part of art already in the texture, by a fraction
    #[serde(default)]
    pub dim: Option<String>,
    /// x0, y0, x1, y1
    #[serde(default)]
    pub rect: Option<[f32; 4]>,
    /// "h" (fills left -> right, default) or "v" (bottom -> top)
    #[serde(default)]
    pub dir: Option<String>,
    /// shift-light segments, lit in order with rpm
    #[serde(default)]
    pub shift: Option<Vec<[f32; 4]>>,
    /// shift segments: "light" paints them (default), "dim" darkens unlit art
    #[serde(default)]
    pub mode: Option<String>,
    /// only shown when: "pit" (in the pit lane); darkened otherwise
    #[serde(default)]
    pub when: Option<String>,
    #[serde(default = "centre")]
    pub a: String,
    #[serde(default)]
    pub c: String,
}

fn centre() -> String {
    "c".into()
}

#[derive(serde::Deserialize, Clone)]
pub struct Layout {
    pub fields: Vec<Field>,
    /// the live screen area; everything else in the texture (banners, LED
    /// sprites) is drawn as an unlit black LCD
    #[serde(default)]
    pub screen: Option<[f32; 4]>,
    /// overlay screen materials on the same surface to switch off
    #[serde(default)]
    pub hide: Vec<String>,
}

pub fn layouts() -> HashMap<String, Layout> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/dash_layouts.json");
    let Ok(s) = std::fs::read_to_string(&p) else { return default() };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else { return default() };
    v.as_object()
        .map(|o| {
            o.iter()
                .filter(|(k, _)| !k.starts_with('_'))
                .filter_map(|(k, v)| serde_json::from_value(v.clone()).ok().map(|l| (k.clone(), l)))
                .collect()
        })
        .unwrap_or_default()
}

// ------------------------------------------------------------------ stats

/// Per-car figures worked out once per replay.
#[derive(Default, Clone)]
pub struct CarStats {
    /// lap-line crossing times
    pub crossings: Vec<f32>,
    /// (time, laps driven as a float) per sample
    pub progress: Vec<(f32, f32)>,
    /// speed / rpm per gear, ascending
    pub gears: Vec<f32>,
    /// pit stop times (stationary in the pit lane)
    pub stops: Vec<f32>,
    /// plausible lap range
    pub lap_ok: (f32, f32),
    /// gears below the lowest cluster that this track never used
    pub gear_offset: usize,
    pub max_rpm: f32,
    /// typical lap time here (for gaps)
    pub ref_lap: f32,
}

pub fn build_stats(replay: &vcr::Replay, odo: &crate::anim::Odometers, center: &[Vec3], ref_lap: f32) -> HashMap<u8, CarStats> {
    let n = center.len();
    let mut out = HashMap::new();
    if n < 10 {
        return out;
    }
    let nearest_all = |p: Vec3| -> usize {
        let mut best = (f32::MAX, 0);
        for (i, c) in center.iter().enumerate().step_by(2) {
            let d = c.distance_squared(p);
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    };
    let cars: Vec<_> = replay.cars.iter().collect();
    let made = crate::track::each(&cars, |(id, car)| {
        let s = &car.samples;
        let o = odo.0.get(id)?;
        if s.len() < 10 || o.len() != s.len() {
            return None;
        }
        let mut st = CarStats { lap_ok: (ref_lap * 0.85, ref_lap * 1.6), ref_lap, ..default() };
        st.max_rpm = s.iter().map(|x| x.rpm).fold(1.0f32, f32::max);
        let mut idx = nearest_all(crate::track::to_bevy(s[0].pos));
        let mut laps = 0i32;
        let mut stopped_since: Option<f32> = None;
        let mut ratios = Vec::new();
        for i in 0..s.len() {
            let p = crate::track::to_bevy(s[i].pos);
            let jump = i > 0 && (s[i].t - s[i - 1].t > 1.0 || p.distance(crate::track::to_bevy(s[i - 1].pos)) > 40.0);
            let prev = idx;
            idx = if i == 0 || jump {
                nearest_all(p)
            } else {
                let mut best = (f32::MAX, idx);
                for k in -80i32..=80 {
                    let j = (idx as i32 + k).rem_euclid(n as i32) as usize;
                    let d = center[j].distance_squared(p);
                    if d < best.0 {
                        best = (d, j);
                    }
                }
                best.1
            };
            if !jump && i > 0 {
                if prev > n * 8 / 10 && idx < n * 2 / 10 {
                    laps += 1;
                    st.crossings.push(s[i].t);
                } else if prev < n * 2 / 10 && idx > n * 8 / 10 {
                    laps -= 1;
                }
            }
            st.progress.push((s[i].t, laps as f32 + idx as f32 / n as f32));
            // speed for gear ratios / pit stops
            if i > 0 && i + 1 < s.len() {
                let dt = s[i + 1].t - s[i - 1].t;
                if dt > 0.0 && dt < 1.0 {
                    let v = (o[i + 1] - o[i - 1]) / dt;
                    if s[i].rpm > 2500.0 && v > 12.0 && s[i].throttle > 0.5 {
                        ratios.push((v / s[i].rpm).ln());
                    }
                    if s[i].in_pit_lane() && v < 0.5 {
                        let t0 = *stopped_since.get_or_insert(s[i].t);
                        if s[i].t - t0 > 3.0 && st.stops.last().map_or(true, |&l| s[i].t - l > 60.0) {
                            st.stops.push(s[i].t);
                        }
                    } else {
                        stopped_since = None;
                    }
                }
            }
        }
        st.gears = gear_peaks(&ratios);
        // a real 1st gear tops out below ~105 km/h; if the lowest cluster is
        // faster than that, the bottom gear(s) were never used here
        let max_rpm = s.iter().map(|x| x.rpm).fold(0.0f32, f32::max);
        if let (Some(&low), true) = (st.gears.first(), st.gears.len() >= 2 && max_rpm > 3000.0) {
            let steps: Vec<f32> = st.gears.windows(2).map(|w| w[1] / w[0]).collect();
            let mut sorted = steps.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let q = sorted[sorted.len() / 2].max(1.08);
            let first_top = low * max_rpm; // m/s at the limiter in the lowest used gear
            if first_top > 29.0 && st.gears.len() < 7 {
                let k = ((first_top / 26.0).ln() / q.ln()).round() as usize;
                st.gear_offset = k.clamp(1, 7 - st.gears.len());
            }
        }
        Some((**id, st))
    });
    out.extend(made.into_iter().flatten());
    out
}

/// Clusters of ln(speed/rpm): one peak per gear.
fn gear_peaks(r: &[f32]) -> Vec<f32> {
    if r.len() < 200 {
        return vec![];
    }
    let (lo, hi) = r.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let bins = 240;
    let mut h = vec![0f32; bins];
    for &x in r {
        let b = (((x - lo) / (hi - lo + 1e-6)) * bins as f32) as usize;
        h[b.min(bins - 1)] += 1.0;
    }
    let sm: Vec<f32> = (0..bins)
        .map(|i| (i.saturating_sub(2)..(i + 3).min(bins)).map(|j| h[j]).sum::<f32>() / 5.0)
        .collect();
    let floor = r.len() as f32 * 0.004;
    let mut peaks: Vec<(f32, f32)> = Vec::new();
    for i in 1..bins - 1 {
        if sm[i] > floor && sm[i] >= sm[i - 1] && sm[i] > sm[i + 1] {
            let x = lo + (i as f32 + 0.5) / bins as f32 * (hi - lo);
            match peaks.last_mut() {
                // same gear if within ~7 %
                Some(last) if x - last.0 < 0.07 => {
                    if sm[i] > last.1 {
                        *last = (x, sm[i]);
                    }
                }
                _ => peaks.push((x, sm[i])),
            }
        }
    }
    peaks.into_iter().map(|p| p.0.exp()).take(8).collect()
}

pub fn progress_at(st: &CarStats, t: f32) -> Option<f32> {
    let p = &st.progress;
    if p.is_empty() || t < p[0].0 || t > p[p.len() - 1].0 {
        return None;
    }
    let i = p.partition_point(|x| x.0 <= t).clamp(1, p.len() - 1);
    let (a, b) = (p[i - 1], p[i]);
    let f = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
    // don't interpolate across a lap wrap glitch
    Some(if (b.1 - a.1).abs() > 0.5 { a.1 } else { a.1 + (b.1 - a.1) * f })
}

pub struct Values(pub HashMap<&'static str, (String, [u8; 3])>);

fn fmt_lap(t: f32) -> String {
    let ms = (t * 1000.0).round() as i64;
    format!("{}:{:02}.{:03}", ms / 60000, (ms / 1000) % 60, ms % 1000)
}

fn tyre_col(c: f32) -> [u8; 3] {
    if c < 70.0 {
        [90, 160, 255]
    } else if c > 98.0 {
        [255, 80, 60]
    } else {
        [90, 230, 110]
    }
}

pub fn values(
    replay: &vcr::Replay,
    odo: &crate::anim::Odometers,
    stats: &HashMap<u8, CarStats>,
    car: u8,
    t: f32,
) -> Option<Values> {
    let track = replay.cars.get(&car)?;
    let s = track.state_at(t)?;
    let (v, yaw_rate) = crate::anim::motion(track, odo, t);
    let st = stats.get(&car);
    let white = [242, 242, 242];
    let mut m: HashMap<&'static str, (String, [u8; 3])> = HashMap::new();
    let kmh = v * 3.6;
    m.insert("speed", (format!("{:.0}", kmh.max(0.0)), white));
    m.insert("rpm", (format!("{:.0}", (s.rpm / 10.0).round() * 10.0), white));
    // gear
    let gear = match st {
        Some(st) if !st.gears.is_empty() && v > 2.0 && s.rpm > 600.0 => {
            let r = (v / s.rpm).ln();
            let g = st
                .gears
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1.ln() - r).abs().total_cmp(&(b.1.ln() - r).abs()))
                .map(|x| x.0 + 1 + st.gear_offset)
                .unwrap_or(1);
            g.to_string()
        }
        _ if v > 2.0 => "-".into(),
        _ => "N".into(),
    };
    m.insert("gear", (gear, [255, 255, 255]));
    m.insert("map", ("1".into(), white));
    // lit while they work (held 0.15 s so a single cut can be seen)
    let (from, to) = (track.samples.partition_point(|x| x.t < t - 0.15), track.samples.partition_point(|x| x.t <= t));
    let aids = track.samples[from..to].iter().fold(0, |a, x| a | x.aids);
    let lit = [255, 200, 40];
    m.insert("tc", ("3".into(), if aids & 2 != 0 { lit } else { white }));
    m.insert("abs", ("5".into(), if aids & 1 != 0 { lit } else { white }));
    if let Some(st) = st {
        // laps, last / best valid lap before t
        let done: Vec<f32> = st.crossings.iter().copied().filter(|&c| c <= t).collect();
        let laps: Vec<f32> = done.windows(2).map(|w| w[1] - w[0]).collect();
        let valid: Vec<f32> = laps.iter().copied().filter(|&x| x >= st.lap_ok.0 && x <= st.lap_ok.1).collect();
        m.insert("laps", (format!("{}", done.len()), white));
        m.insert("last", (laps.last().map_or("-:--.---".into(), |&x| fmt_lap(x)), white));
        let best = valid.iter().copied().fold(None, |a: Option<f32>, x| Some(a.map_or(x, |a| a.min(x))));
        let prog = progress_at(st, t).unwrap_or(0.0);
        let flying = !s.in_pit_lane() && v > 8.0;
        let delta = match (best, done.last()) {
            (Some(best), Some(&start)) if flying => {
                let frac = prog - prog.floor();
                Some((best, (t - start) - best * frac))
            }
            _ => None,
        };
        if let Some((best, delta)) = delta.filter(|d| d.1.abs() < 9.99) {
            let col = if delta <= 0.0 { [80, 235, 100] } else { [255, 70, 60] };
            m.insert("delta", (format!("{:+.2}", delta), col));
            m.insert("pred", (fmt_lap(best + delta), white));
        } else {
            m.insert("delta", ("--.--".into(), white));
            m.insert("pred", ("-:--.---".into(), white));
        }
        // position by distance driven
        let mut ahead = 0;
        for (id, o) in stats {
            if *id != car {
                if let Some(p) = progress_at(o, t) {
                    if p > prog {
                        ahead += 1;
                    }
                }
            }
        }
        m.insert("plac", (format!("{}", ahead + 1), white));
        // fuel / virtual energy since the last stop
        let since = st.stops.iter().rev().find(|&&x| x <= t).copied();
        let base = since.and_then(|x| progress_at(st, x)).unwrap_or_else(|| st.progress.first().map_or(0.0, |p| p.1));
        let run = (prog - base).max(0.0);
        m.insert("fuel", (format!("{:.1}", (100.0 - 3.1 * run).max(1.5)), white));
        m.insert("ve", (format!("{:.1}%", (100.0 - 7.6 * run).max(0.8)), white));
        let seed = (done.len() as f32 * 12.9898).sin() * 43758.545;
        m.insert("ve_last", (format!("{:.1}%", 7.3 + (seed - seed.floor()) * 0.7), white));
    }
    // ---- more readouts (fractions for bars go in as "#name")
    let num = |m: &mut HashMap<&'static str, (String, [u8; 3])>, k: &'static str, v: f32| {
        m.insert(k, (format!("{v:.4}"), [0, 0, 0]));
    };
    let carf = car as f32;
    num(&mut m, "#thr", s.throttle);
    num(&mut m, "#brk", s.brake);
    num(&mut m, "#pit", if s.in_pit_lane() { 1.0 } else { 0.0 });
    m.insert("bias", (format!("{:.1}", 53.0 + (carf * 0.37).fract() * 4.0), white));
    if let Some(st) = st {
        num(&mut m, "#rpm", (s.rpm / st.max_rpm).clamp(0.0, 1.0));
        let prog = progress_at(st, t).unwrap_or(0.0);
        let done: Vec<f32> = st.crossings.iter().copied().filter(|&c| c <= t).collect();
        let valid: Vec<f32> = done
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&x| x >= st.lap_ok.0 && x <= st.lap_ok.1)
            .collect();
        let best = valid.iter().copied().fold(None, |a: Option<f32>, x| Some(a.map_or(x, |a| a.min(x))));
        m.insert("best", (best.map_or("-:--.---".into(), fmt_lap), white));
        m.insert(
            "cur",
            (done.last().map_or("-:--.---".into(), |&c| fmt_lap((t - c).max(0.0))), white),
        );
        let since = st.stops.iter().rev().find(|&&x| x <= t).copied();
        let base = since.and_then(|x| progress_at(st, x)).unwrap_or_else(|| st.progress.first().map_or(0.0, |p| p.1));
        let run = (prog - base).max(0.0);
        let frac = prog - prog.floor();
        let fuel = (100.0 - 3.1 * run).max(1.5);
        m.insert("stint", (format!("{}", run.floor() as i32), white));
        m.insert("fuel_lap", ("3.1".into(), white));
        m.insert("fuel_now", (format!("{:.1}", 3.1 * frac), white));
        m.insert("fuel_used", (format!("{:.1}", 3.1 * run), white));
        m.insert("fuel_pct", (format!("{:.0}", fuel), white));
        m.insert("fuel_laps", (format!("{:.1}", fuel / 3.1), white));
        num(&mut m, "#fuel", fuel / 100.0);
        let ve = (100.0 - 7.6 * run).max(0.8);
        m.insert("ve_n", (format!("{:.1}", ve), white));
        m.insert("ve_now", (format!("{:.1}", 7.6 * frac), white));
        num(&mut m, "#ve", ve / 100.0);
        // hybrid state of charge: harvested under braking, spent on throttle
        let soc = 52.0 + 22.0 * (frac * std::f32::consts::TAU * 3.0 + carf).sin() + 6.0 * (s.brake - s.throttle * 0.5);
        m.insert("soc", (format!("{:.0}", soc.clamp(5.0, 98.0)), white));
        num(&mut m, "#soc", soc.clamp(5.0, 98.0) / 100.0);
        // gap to the car ahead on the road
        let mut ahead: Option<f32> = None;
        for (id, o) in stats {
            if *id != car {
                if let Some(p) = progress_at(o, t) {
                    if p > prog {
                        ahead = Some(ahead.map_or(p, |a: f32| a.min(p)));
                    }
                }
            }
        }
        m.insert(
            "gap",
            (ahead.map_or("--".into(), |p| format!("{:+.1}", ((p - prog) * st.ref_lap).min(99.9))), white),
        );
    }
    // brake temps (simulated): heat on braking, cool with speed
    let bt = 320.0 + s.brake * 380.0 + (kmh / 300.0) * 60.0;
    for (k, off) in [("bt_fl", 25.0), ("bt_fr", 30.0), ("bt_rl", -60.0), ("bt_rr", -55.0)] {
        m.insert(k, (format!("{:.0}", bt + off), white));
    }
    // temps (simulated)
    let water = 86.0 + 3.0 * (t / 97.0).sin() + 2.0 * s.throttle;
    let oil = 102.0 + 2.5 * (t / 131.0).sin() + 1.5 * s.throttle;
    m.insert("water", (format!("{:.0}", water), white));
    m.insert("oil", (format!("{:.0}", oil), white));
    let base = 74.0 + (kmh / 220.0).clamp(0.0, 1.0) * 14.0 + s.brake * 3.0;
    let side = (yaw_rate * 6.0).clamp(-6.0, 6.0); // turning left loads the right tyres
    for (k, off) in [("tyre_fl", -side + 1.5), ("tyre_fr", side + 2.0), ("tyre_rl", -side * 0.6), ("tyre_rr", side * 0.6 + 0.5)] {
        let c = base + off;
        m.insert(k, (format!("{:.0}", c), tyre_col(c)));
        // pressures follow temperature (hot ~1.85 bar)
        let bar = 1.62 + (c - 70.0) * 0.011;
        let tp: &'static str = match k { "tyre_fl" => "tp_fl", "tyre_fr" => "tp_fr", "tyre_rl" => "tp_rl", _ => "tp_rr" };
        let tpk: &'static str = match k { "tyre_fl" => "tpk_fl", "tyre_fr" => "tpk_fr", "tyre_rl" => "tpk_rl", _ => "tpk_rr" };
        m.insert(tp, (format!("{:.2}", bar), white));
        m.insert(tpk, (format!("{:.0}", bar * 100.0), white));
    }
    apply_telemetry(&mut m, car, t);
    Some(Values(m))
}


// ------------------------------------------------------------------ telemetry

/// LMU's own telemetry of the player's car (tools/telemetry.py), on the
/// replay's session clock. When present it replaces the estimates for that car.
pub struct Telem {
    pub car: u8,
    t: Vec<f32>,
    ch: HashMap<String, Vec<serde_json::Value>>,
    rev: f32,
    /// (WeatherConditions, time of day in hours at session time `.2`)
    weather: Option<(String, Option<(f32, f32)>)>,
    replay: std::path::PathBuf,
}

/// LMU's recorded weather name and (hour of day, at session time) from the
/// player's telemetry, once it has loaded.
pub fn telemetry_weather(replay: &std::path::Path) -> Option<(String, Option<(f32, f32)>)> {
    TELEM.lock().ok()?.as_ref().filter(|t| t.replay == replay)?.weather.clone()
}

static TELEM: std::sync::Mutex<Option<Telem>> = std::sync::Mutex::new(None);

/// (car, session time) where the player's lap distance wraps: start/finish.
pub fn telemetry_sf_time() -> Option<(u8, f32)> {
    let g = TELEM.lock().ok()?;
    let tel = g.as_ref()?;
    let ld = tel.ch.get("lapdist")?;
    for i in 1..ld.len() {
        let (a, b) = (ld[i - 1].as_f64()?, ld[i].as_f64()?);
        if a > 500.0 && b < a - 500.0 {
            return Some((tel.car, tel.t[i]));
        }
    }
    None
}

/// Track wetness 0..1 (water on the racing line) at session time `t`, from the
/// player's telemetry; None without telemetry or outside its time range.
pub fn telemetry_wetness(t: f32) -> Option<f32> {
    let g = TELEM.lock().ok()?;
    let tel = g.as_ref()?;
    let w = tel.ch.get("wetness")?;
    if tel.t.is_empty() || w.is_empty() {
        return None;
    }
    let i = tel.t.partition_point(|x| *x <= t).saturating_sub(1).min(w.len() - 1);
    // events are held: walk back to the last real value
    w[..=i].iter().rev().find_map(|v| v.as_f64()).or_else(|| w.iter().find_map(|v| v.as_f64())).map(|v| (v as f32 / 100.0).clamp(0.0, 1.0))
}

pub fn telemetry_car() -> Option<u8> {
    TELEM.lock().ok().and_then(|g| g.as_ref().map(|t| t.car))
}

/// One telemetry channel of the player car sampled at `times` (held value):
/// (car id, values). None without telemetry or without that channel.
pub fn telemetry_channel(name: &str, times: &[f32]) -> Option<(u8, Vec<f32>)> {
    let g = TELEM.lock().ok()?;
    let tel = g.as_ref()?;
    let ch = tel.ch.get(name)?;
    if tel.t.is_empty() {
        return None;
    }
    let vals = times
        .iter()
        .map(|&time| {
            let i = tel.t.partition_point(|&t| t <= time).saturating_sub(1).min(tel.t.len() - 1);
            ch.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32
        })
        .collect();
    Some((tel.car, vals))
}

/// Values for the screen-space HUD baked into rendered video frames.
/// Units/order: speed km/h, rpm, gear, throttle %, brake %, steering %, lap, elapsed lap seconds.
pub fn telemetry_hud_frames(times: &[f32]) -> Option<Vec<[f32; 8]>> {
    let g = TELEM.lock().ok()?;
    let tel = g.as_ref()?;
    if tel.t.is_empty() {
        return None;
    }
    let channel = |name: &str, i: usize| -> f32 {
        tel.ch.get(name)
            .and_then(|v| v.get(i))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32
    };
    let frames: Vec<[f32; 8]> = times.iter().map(|&time| {
        let lap_values = tel.ch.get("lap");
        let mut i = tel.t.partition_point(|&t| t <= time).saturating_sub(1).min(tel.t.len() - 1);
        if i + 1 < tel.t.len() && tel.t[i + 1] - time <= 0.05 {
            let here = lap_values.and_then(|v| v.get(i)).and_then(|v| v.as_f64());
            let next = lap_values.and_then(|v| v.get(i + 1)).and_then(|v| v.as_f64());
            if here != next { i += 1; }
        }
        let lap = lap_values.and_then(|v| v.get(i)).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let mut lap_start = i;
        while lap_start > 0 {
            let prev = lap_values.and_then(|v| v.get(lap_start - 1)).and_then(|v| v.as_f64());
            if prev == Some(lap as f64) { lap_start -= 1; } else { break; }
        }
        let lap_time = (time - tel.t[lap_start]).max(0.0);
        [
            channel("speed", i),
            channel("rpm", i),
            channel("gear", i),
            channel("throttle", i),
            channel("brake", i),
            channel("steer", i),
            lap,
            lap_time,
        ]
    }).collect();
    Some(frames)
}

fn telem_file(replay_path: &std::path::Path) -> std::path::PathBuf {
    let stem = replay_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/telemetry/{stem}.json"))
}

/// Import (if needed) and load the telemetry for this replay, in the background.
pub fn start_telemetry(replay_path: std::path::PathBuf, drivers: Vec<(u8, String)>) {
    if let Ok(mut g) = TELEM.lock() {
        *g = None;
    }
    std::thread::spawn(move || {
        let file = telem_file(&replay_path);
        if !file.exists() {
            let tool = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/telemetry.py");
            let _ = std::process::Command::new("python3").arg(tool).arg(&replay_path).output();
        }
        let Ok(text) = std::fs::read_to_string(&file) else {
            info!("telemetry: none for this replay");
            return;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return };
        let who = v["driver"].as_str().unwrap_or("").split('#').next().unwrap_or("").trim().to_lowercase();
        let Some(car) = drivers
            .iter()
            .find(|(_, n)| {
                let n = n.split('#').next().unwrap_or("").trim().to_lowercase();
                !who.is_empty() && !n.is_empty() && (n == who || n.contains(&who) || who.contains(&n))
            })
            .map(|d| d.0)
        else {
            info!("telemetry: driver {who:?} not in this replay");
            return;
        };
        let t: Vec<f32> = v["t"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default();
        let mut ch = HashMap::new();
        if let Some(o) = v.as_object() {
            for (k, val) in o {
                if let Some(a) = val.as_array() {
                    if a.len() == t.len() && k != "t" {
                        ch.insert(k.clone(), a.clone());
                    }
                }
            }
        }
        let rev = v["rev_limit"].as_f64().unwrap_or(0.0) as f32;
        let tod = v["session_time"].as_str().and_then(|s| {
            let p: Vec<f32> = s.split(':').filter_map(|x| x.trim().parse().ok()).collect();
            (p.len() >= 2).then(|| p[0] + p[1] / 60.0 + p.get(2).copied().unwrap_or(0.0) / 3600.0)
        });
        let weather = v["weather"].as_str().filter(|w| !w.is_empty()).map(|w| {
            (w.to_string(), tod.zip(v["session_time_at"].as_f64().map(|x| x as f32)))
        });
        info!("telemetry: {} channels for car {car} ({})", ch.len(), v["file"].as_str().unwrap_or(""));
        if let Ok(mut g) = TELEM.lock() {
            *g = Some(Telem { car, t, ch, rev, weather, replay: replay_path });
        }
    });
}

const WHEELS: [[&str; 4]; 4] = [
    ["tyre_fl", "tp_fl", "tpk_fl", "bt_fl"],
    ["tyre_fr", "tp_fr", "tpk_fr", "bt_fr"],
    ["tyre_rl", "tp_rl", "tpk_rl", "bt_rl"],
    ["tyre_rr", "tp_rr", "tpk_rr", "bt_rr"],
];

fn apply_telemetry(m: &mut HashMap<&'static str, (String, [u8; 3])>, car: u8, t: f32) {
    let Ok(g) = TELEM.lock() else { return };
    let Some(tel) = g.as_ref().filter(|x| x.car == car) else { return };
    if tel.t.is_empty() || t < tel.t[0] || t > tel.t[tel.t.len() - 1] {
        return;
    }
    let i = tel.t.partition_point(|x| *x <= t).saturating_sub(1).min(tel.t.len() - 1);
    let f = |k: &str| tel.ch.get(k).and_then(|a| a[i].as_f64()).map(|x| x as f32);
    let w = |k: &str, j: usize| {
        tel.ch.get(k).and_then(|a| a[i].as_array().and_then(|x| x.get(j)).and_then(|x| x.as_f64())).map(|x| x as f32)
    };
    let white = [242, 242, 242];
    let num = |m: &mut HashMap<&'static str, (String, [u8; 3])>, k: &'static str, v: f32| {
        m.insert(k, (format!("{v:.4}"), [0, 0, 0]));
    };
    if let Some(g) = f("gear") {
        let s = match g.round() as i32 {
            0 => "N".to_string(),
            x if x < 0 => "R".to_string(),
            x => x.to_string(),
        };
        m.insert("gear", (s, [255, 255, 255]));
    }
    if let Some(r) = f("rpm") {
        m.insert("rpm", (format!("{:.0}", (r / 10.0).round() * 10.0), white));
        if tel.rev > 0.0 {
            num(m, "#rpm", (r / tel.rev).clamp(0.0, 1.0));
        }
    }
    if let Some(v) = f("speed") {
        m.insert("speed", (format!("{:.0}", v.max(0.0)), white));
    }
    if let Some(v) = f("throttle") {
        num(m, "#thr", (v / 100.0).clamp(0.0, 1.0));
    }
    if let Some(v) = f("brake") {
        num(m, "#brk", (v / 100.0).clamp(0.0, 1.0));
    }
    for (k, name) in [("tc", "tc"), ("abs", "abs"), ("map", "map")] {
        if let Some(v) = f(k) {
            m.insert(name, (format!("{v:.0}"), white));
        }
    }
    if let Some(v) = f("bias_rear") {
        m.insert("bias", (format!("{:.1}", (1.0 - v) * 100.0), white));
    }
    if let Some(v) = f("fuel") {
        m.insert("fuel", (format!("{v:.1}"), white));
    }
    if let Some(v) = f("ve") {
        m.insert("ve", (format!("{v:.1}%"), white));
        m.insert("ve_n", (format!("{v:.1}"), white));
        num(m, "#ve", (v / 100.0).clamp(0.0, 1.0));
    }
    if let Some(v) = f("soc").filter(|v| *v > 0.0) {
        let pct = if v <= 1.0 { v * 100.0 } else { v };
        m.insert("soc", (format!("{pct:.0}"), white));
        num(m, "#soc", pct / 100.0);
    }
    if let Some(v) = f("water") {
        m.insert("water", (format!("{v:.0}"), white));
    }
    if let Some(v) = f("oil") {
        m.insert("oil", (format!("{v:.0}"), white));
    }
    for (j, keys) in WHEELS.iter().enumerate() {
        if let Some(v) = w("tyre", j) {
            m.insert(keys[0], (format!("{v:.0}"), tyre_col(v)));
        }
        if let Some(v) = w("tp", j) {
            m.insert(keys[1], (format!("{:.2}", v / 100.0), white));
            m.insert(keys[2], (format!("{v:.0}"), white));
        }
        if let Some(v) = w("bt", j) {
            m.insert(keys[3], (format!("{v:.0}"), white));
        }
    }
}

// ------------------------------------------------------------------ drawing

fn hex(c: &str) -> Option<[u8; 3]> {
    if c.len() != 6 {
        return None;
    }
    let p = |i: usize| u8::from_str_radix(&c[i..i + 2], 16).ok();
    Some([p(0)?, p(2)?, p(4)?])
}

/// Draw `s` centred vertically on y with digit height `size` px.
pub fn text(px: &mut [u8], w: usize, h: usize, s: &str, x: f32, y: f32, size: f32, align: &str, col: [u8; 3]) {
    let f = font();
    let probe = f.glyph_id('0').with_scale(PxScale::from(100.0));
    let dh = f.outline_glyph(probe).map(|o| o.px_bounds().height()).unwrap_or(70.0).max(1.0);
    let scale = PxScale::from(100.0 * size / dh);
    let sf = f.as_scaled(scale);
    let mut width = 0.0;
    let mut prev = None;
    for ch in s.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            width += sf.kern(p, id);
        }
        width += sf.h_advance(id);
        prev = Some(id);
    }
    let mut pen = match align {
        "l" => x,
        "r" => x - width,
        _ => x - width / 2.0,
    };
    let baseline = y + size / 2.0;
    let mut prev = None;
    for ch in s.chars() {
        let id = sf.glyph_id(ch);
        if let Some(p) = prev {
            pen += sf.kern(p, id);
        }
        let g = id.with_scale_and_position(scale, point(pen, baseline));
        pen += sf.h_advance(id);
        prev = Some(id);
        let Some(o) = f.outline_glyph(g) else { continue };
        let b = o.px_bounds();
        o.draw(|gx, gy, c| {
            let xx = b.min.x as i32 + gx as i32;
            let yy = b.min.y as i32 + gy as i32;
            if xx < 0 || yy < 0 || xx as usize >= w || yy as usize >= h {
                return;
            }
            let i = (yy as usize * w + xx as usize) * 4;
            for k in 0..3 {
                px[i + k] = (px[i + k] as f32 * (1.0 - c) + col[k] as f32 * c) as u8;
            }
        });
    }
}

fn frac_of(vals: &Values, key: &str) -> f32 {
    vals.0
        .get(format!("#{key}").as_str())
        .and_then(|v| v.0.parse::<f32>().ok())
        .unwrap_or(0.0)
}

fn fill(px: &mut [u8], w: usize, h: usize, r: [f32; 4], c: [u8; 3]) {
    let (x0, y0) = (r[0].max(0.0) as usize, r[1].max(0.0) as usize);
    let (x1, y1) = ((r[2] as usize).min(w), (r[3] as usize).min(h));
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            px[i..i + 3].copy_from_slice(&c);
        }
    }
}

fn darken(px: &mut [u8], w: usize, h: usize, r: [f32; 4], k: f32) {
    let (x0, y0) = (r[0].max(0.0) as usize, r[1].max(0.0) as usize);
    let (x1, y1) = ((r[2] as usize).min(w), (r[3] as usize).min(h));
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            for c in 0..3 {
                px[i + c] = (px[i + c] as f32 * k) as u8;
            }
        }
    }
}

/// part of `r` beyond fraction `f` (h: right part, v: top part)
fn beyond(r: [f32; 4], f: f32, vertical: bool) -> ([f32; 4], [f32; 4]) {
    let f = f.clamp(0.0, 1.0);
    if vertical {
        let y = r[3] - (r[3] - r[1]) * f;
        ([r[0], y, r[2], r[3]], [r[0], r[1], r[2], y])
    } else {
        let x = r[0] + (r[2] - r[0]) * f;
        ([r[0], r[1], x, r[3]], [x, r[1], r[2], r[3]])
    }
}

fn shift_col(i: usize, n: usize) -> [u8; 3] {
    let p = i as f32 / n.max(1) as f32;
    if p < 0.4 {
        [40, 220, 60]
    } else if p < 0.75 {
        [255, 200, 30]
    } else {
        [255, 40, 40]
    }
}

/// Black out everything outside the live screen (done once on the background).
pub fn blackout(px: &mut [u8], w: usize, h: usize, layout: &Layout) {
    let Some(r) = layout.screen else { return };
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            if fx < r[0] || fy < r[1] || fx >= r[2] || fy >= r[3] {
                let i = (y * w + x) * 4;
                px[i..i + 3].copy_from_slice(&[6, 7, 9]);
            }
        }
    }
}

pub fn draw_layout(px: &mut [u8], w: usize, h: usize, layout: &Layout, vals: &Values) {
    for f in &layout.fields {
        let vertical = f.dir.as_deref() == Some("v");
        if let Some(segs) = &f.shift {
            let rpm = frac_of(vals, "rpm");
            let n = segs.len();
            for (i, r) in segs.iter().enumerate() {
                let thr = 0.6 + 0.36 * i as f32 / (n.max(2) - 1) as f32;
                let lit = rpm >= thr;
                if f.mode.as_deref() == Some("dim") {
                    if !lit {
                        darken(px, w, h, *r, 0.18);
                    }
                } else if lit {
                    let c = if rpm > 0.97 { [40, 120, 255] } else { shift_col(i, n) };
                    fill(px, w, h, *r, c);
                }
            }
            continue;
        }
        if let (Some(key), Some(r)) = (&f.bar, f.rect) {
            let c = hex(&f.c).unwrap_or(if key == "rpm" {
                let v = frac_of(vals, key);
                if v > 0.92 { [255, 50, 40] } else if v > 0.8 { [255, 200, 30] } else { [60, 220, 90] }
            } else {
                [235, 235, 235]
            });
            let (on, _) = beyond(r, frac_of(vals, key), vertical);
            fill(px, w, h, on, c);
            continue;
        }
        if let (Some(key), Some(r)) = (&f.dim, f.rect) {
            let (_, off) = beyond(r, frac_of(vals, key), vertical);
            darken(px, w, h, off, 0.22);
            continue;
        }
        if let (Some(cond), Some(r)) = (&f.when, f.rect) {
            if frac_of(vals, cond) < 0.5 {
                darken(px, w, h, r, 0.15);
            }
            continue;
        }
        let (s, auto) = if let Some(lit) = f.k.strip_prefix('=') {
            (lit.to_string(), [150, 150, 150])
        } else {
            match vals.0.get(f.k.as_str()) {
                Some(v) => v.clone(),
                None => continue,
            }
        };
        let col = hex(&f.c).unwrap_or(auto);
        text(px, w, h, &s, f.x, f.y, f.h, &f.a, col);
    }
}

/// Append a box-filtered mip chain (matches what mips.rs gave the image).
fn with_mips(base: Vec<u8>, w0: usize, h0: usize, levels: u32) -> Vec<u8> {
    let mut out = base.clone();
    let mut prev = base;
    let (mut w, mut h) = (w0, h0);
    for _ in 1..levels {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut s = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        s += prev[((y * 2 + dy).min(h - 1) * w + (x * 2 + dx).min(w - 1)) * 4 + c] as u32;
                    }
                    next[(y * nw + x) * 4 + c] = (s / 4) as u8;
                }
            }
        }
        out.extend_from_slice(&next);
        prev = next;
        w = nw;
        h = nh;
    }
    out
}

// ------------------------------------------------------------------ system

struct Target {
    image: Handle<Image>,
    layout: String,
    bg: Vec<u8>,
    size: (usize, usize),
}

/// A screen found on the car, waiting for its background image to load.
#[derive(Clone)]
struct Pending {
    ents: Vec<Entity>,
    key: String,
    tex: Handle<Image>,
}

#[derive(Resource, Default)]
pub struct Hud {
    layouts: HashMap<String, Layout>,
    stats_for: String,
    pub stats: HashMap<u8, CarStats>,
    car: Option<u8>,
    /// every laid-out screen of the car we ride in (some cars have two pages)
    targets: Vec<Target>,
    pending: Vec<Pending>,
    searched_ok: bool,
    last: f32,
    searched: f32,
    /// car id -> its dash layouts (screen materials), for renders
    pub car_keys: HashMap<u8, Vec<String>>,
    scanned: f32,
}

impl Hud {
    pub fn load() -> Self {
        Hud { layouts: layouts(), ..default() }
    }
}

fn base(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if name[i + 1..].chars().all(|c| c.is_ascii_digit()) => &name[..i],
        _ => name,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hud_system(
    mut commands: Commands,
    mut hud: ResMut<Hud>,
    cam: Res<crate::CamState>,
    playback: Res<crate::Playback>,
    loaded: Option<Res<crate::Loaded>>,
    cars: Query<(Entity, &crate::CarVis)>,
    children: Query<&Children>,
    named: Query<(&MeshMaterial3d<StandardMaterial>, &GltfMaterialName)>,
    mut images: ResMut<Assets<Image>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
    time: Res<Time>,
) {
    let Some(l) = loaded else { return };
    if hud.layouts.is_empty() {
        return;
    }
    if hud.stats_for != l.name {
        hud.stats_for = l.name.clone();
        let (center, lap) = l.track.as_ref().map_or((vec![], 100.0), |t| (t.center.clone(), t.lap_time));
        hud.stats = build_stats(&l.replay, &l.odo, &center, lap);
        start_telemetry(
            l.path.clone(),
            l.replay.drivers.iter().map(|d| (d.id, d.name.clone())).collect(),
        );
        hud.targets.clear();
        hud.pending.clear();
        hud.searched_ok = false;
        hud.car_keys.clear();
        info!("dash: lap/gear stats for {} cars", hud.stats.len());
    }
    // which cars carry laid-out dash screens (for renders); models stream in, so rescan
    let now = time.elapsed_secs();
    if now - hud.scanned > 3.0 {
        hud.scanned = now;
        for (root, cv) in &cars {
            if hud.car_keys.contains_key(&cv.0) {
                continue;
            }
            let mut keys: Vec<String> = Vec::new();
            for e in children.iter_descendants(root) {
                if let Ok((_, name)) = named.get(e) {
                    let key = base(&name.0);
                    if hud.layouts.contains_key(key) && !keys.iter().any(|k| k == key) {
                        keys.push(key.to_string());
                    }
                }
            }
            if !keys.is_empty() {
                hud.car_keys.insert(cv.0, keys);
            }
        }
    }
    let want = (cam.mode == crate::CamMode::Onboard).then_some(cam.car).flatten();
    if want != hud.car {
        hud.car = want;
        hud.targets.clear();
        hud.pending.clear();
        hud.searched_ok = false;
    }
    let Some(car) = want else { return };
    if !hud.searched_ok && hud.pending.is_empty() && now - hud.searched > 0.5 {
        hud.searched = now;
        if let Some((root, _)) = cars.iter().find(|(_, c)| c.0 == car) {
            let mut found: Vec<Pending> = Vec::new();
            for e in children.iter_descendants(root) {
                let Ok((_, name)) = named.get(e) else { continue };
                let key = base(&name.0);
                if !hud.layouts.contains_key(key) {
                    continue;
                }
                if let Some(p) = found.iter_mut().find(|p| p.key == key) {
                    p.ents.push(e);
                } else {
                    // glTF textures live only on the GPU: load the extracted
                    // background (tools/dash_bg.py) with CPU access kept
                    let tex = assets.load_with_settings(
                        format!("lmu/dash/{key}.png"),
                        |s: &mut bevy::image::ImageLoaderSettings| {
                            s.asset_usage = RenderAssetUsages::all();
                        },
                    );
                    found.push(Pending { ents: vec![e], key: key.to_string(), tex });
                }
            }
            if found.is_empty() && std::env::var("LMU_DASH_DEBUG").is_ok() {
                let seen: Vec<String> = children
                    .iter_descendants(root)
                    .filter_map(|e| named.get(e).ok())
                    .filter(|(_, n)| n.0.to_uppercase().contains("HUD"))
                    .map(|(_, n)| n.0.clone())
                    .collect();
                info!("dash debug: car {car} hud materials: {:?}", seen);
            }
            hud.searched_ok = !found.is_empty();
            hud.pending = found;
        }
    }
    // backgrounds that have loaded -> live screens
    let pending = std::mem::take(&mut hud.pending);
    for p in pending {
        let Some(src) = images.get(&p.tex) else {
            hud.pending.push(p);
            continue;
        };
        let Some(conv) = src.convert(TextureFormat::Rgba8UnormSrgb) else { continue };
        let (w, h) = (conv.width() as usize, conv.height() as usize);
        let Some(mut bg) = conv.data.clone() else {
            hud.pending.push(p);
            continue;
        };
        bg.truncate(w * h * 4); // base level only (mips.rs may have added a chain)
        let Some(lay) = hud.layouts.get(&p.key).cloned() else { continue };
        blackout(&mut bg, w, h, &lay);
        let image = images.add(Image::new(
            Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            TextureDimension::D2,
            bg.clone(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        ));
        let mat = mats.add(StandardMaterial {
            base_color_texture: Some(image.clone()),
            unlit: true,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        for e in &p.ents {
            commands.entity(*e).insert(MeshMaterial3d(mat.clone()));
        }
        // data / overlay layers stacked on the screen: hide them (they clip)
        if let Some((root, _)) = cars.iter().find(|(_, c)| c.0 == car) {
            for e in children.iter_descendants(root) {
                if let Ok((_, name)) = named.get(e) {
                    if lay.hide.iter().any(|h| h == base(&name.0)) {
                        commands.entity(e).insert(Visibility::Hidden);
                    }
                }
            }
        }
        info!("dash: {} on {} mesh(es), {}x{}", p.key, p.ents.len(), w, h);
        hud.targets.push(Target { image, layout: p.key, bg, size: (w, h) });
    }
    if hud.targets.is_empty() || now - hud.last < 0.05 {
        return;
    }
    hud.last = now;
    let Some(vals) = values(&l.replay, &l.odo, &hud.stats, car, playback.t) else { return };
    for tg in &hud.targets {
        let Some(layout) = hud.layouts.get(&tg.layout) else { continue };
        let mut px = tg.bg.clone();
        draw_layout(&mut px, tg.size.0, tg.size.1, layout, &vals);
        if let Some(img) = images.get_mut(&tg.image) {
            let levels = img.texture_descriptor.mip_level_count;
            if levels > 1 {
                px = with_mips(px, tg.size.0, tg.size.1, levels);
            }
            img.data = Some(px);
        }
    }
}

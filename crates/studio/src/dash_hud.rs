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

#[derive(serde::Deserialize, Clone)]
pub struct Field {
    pub k: String,
    pub x: f32,
    pub y: f32,
    pub h: f32,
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
    for (id, car) in &replay.cars {
        let s = &car.samples;
        let Some(o) = odo.0.get(id) else { continue };
        if s.len() < 10 || o.len() != s.len() {
            continue;
        }
        let mut st = CarStats { lap_ok: (ref_lap * 0.85, ref_lap * 1.6), ..default() };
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
        out.insert(*id, st);
    }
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

fn progress_at(st: &CarStats, t: f32) -> Option<f32> {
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
    m.insert("tc", ("3".into(), white));
    m.insert("abs", ("5".into(), white));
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
    }
    Some(Values(m))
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

pub fn draw_layout(px: &mut [u8], w: usize, h: usize, layout: &Layout, vals: &Values) {
    for f in &layout.fields {
        let Some((s, auto)) = vals.0.get(f.k.as_str()) else { continue };
        let col = hex(&f.c).unwrap_or(*auto);
        text(px, w, h, s, f.x, f.y, f.h, &f.a, col);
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

#[derive(Resource, Default)]
pub struct Hud {
    layouts: HashMap<String, Layout>,
    stats_for: String,
    pub stats: HashMap<u8, CarStats>,
    car: Option<u8>,
    target: Option<Target>,
    pending: Option<(Vec<Entity>, String, Handle<Image>)>,
    last: f32,
    searched: f32,
    /// car id -> its dash layout (screen material), for renders
    pub car_keys: HashMap<u8, String>,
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
        hud.target = None;
        hud.car_keys.clear();
        info!("dash: lap/gear stats for {} cars", hud.stats.len());
        let mut ids: Vec<_> = hud.stats.keys().copied().collect();
        ids.sort();
        for id in ids.iter().take(6) {
            let st = &hud.stats[id];
            let laps: Vec<String> = st.crossings.windows(2).map(|w| format!("{:.1}", w[1] - w[0])).take(6).collect();
            info!("dash: car {id}: {} gears (+{}) {:?}, laps {:?}, stops {}", st.gears.len(), st.gear_offset,
                st.gears.iter().map(|g| (g * 1000.0).round() / 1000.0).collect::<Vec<_>>(), laps, st.stops.len());
        }
    }
    // which cars carry a laid-out dash screen (for renders); models stream in, so rescan
    let now0 = time.elapsed_secs();
    if now0 - hud.scanned > 3.0 {
        hud.scanned = now0;
        for (root, cv) in &cars {
            if hud.car_keys.contains_key(&cv.0) {
                continue;
            }
            for e in children.iter_descendants(root) {
                if let Ok((_, name)) = named.get(e) {
                    let key = base(&name.0);
                    if hud.layouts.contains_key(key) {
                        hud.car_keys.insert(cv.0, key.to_string());
                        break;
                    }
                }
            }
        }
    }
    let want = (cam.mode == crate::CamMode::Onboard).then_some(cam.car).flatten();
    if want != hud.car {
        hud.car = want;
        hud.target = None;
        hud.pending = None;
    }
    let Some(car) = want else { return };
    let now = time.elapsed_secs();
    if hud.target.is_none() && hud.pending.is_none() && now - hud.searched > 0.5 {
        hud.searched = now;
        if let Some((root, _)) = cars.iter().find(|(_, c)| c.0 == car) {
            let mut hit: Option<(Vec<Entity>, String, Handle<Image>)> = None;
            for e in children.iter_descendants(root) {
                let Ok((mm, name)) = named.get(e) else { continue };
                let key = base(&name.0);
                if !hud.layouts.contains_key(key) {
                    continue;
                }
                let _ = mm;
                match &mut hit {
                    Some(h) if h.1 == key => h.0.push(e),
                    None => {
                        // glTF textures live only on the GPU: load the extracted
                        // background (tools/dash_bg.py) with CPU access kept
                        let tex = assets.load_with_settings(
                            format!("lmu/dash/{key}.png"),
                            |s: &mut bevy::image::ImageLoaderSettings| {
                                s.asset_usage = RenderAssetUsages::all();
                            },
                        );
                        hit = Some((vec![e], key.to_string(), tex))
                    }
                    _ => {}
                }
            }
            if hit.is_none() && std::env::var("LMU_DASH_DEBUG").is_ok() {
                let mut seen = Vec::new();
                for e in children.iter_descendants(root) {
                    if let Ok((mm, name)) = named.get(e) {
                        if name.0.to_uppercase().contains("HUD") {
                            seen.push(format!("{} tex={}", name.0, mats.get(&mm.0).map_or(false, |m| m.base_color_texture.is_some())));
                        }
                    }
                }
                info!("dash debug: car {car} hud materials: {:?}", seen);
            }
            hud.pending = hit;
        }
    }
    if let Some((ents, key, tex)) = hud.pending.clone() {
        let Some(src) = images.get(&tex) else { return };
        let Some(conv) = src.convert(TextureFormat::Rgba8UnormSrgb) else {
            hud.pending = None;
            return;
        };
        let (w, h) = (conv.width() as usize, conv.height() as usize);
        let Some(mut bg) = conv.data.clone() else { return };
        bg.truncate(w * h * 4); // base level only (mips.rs may have added a chain)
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
        for e in &ents {
            commands.entity(*e).insert(MeshMaterial3d(mat.clone()));
        }
        // overlay layers (flags / bg) stacked on the screen: hide them
        if let (Some(lay), Some((root, _))) = (hud.layouts.get(&key), cars.iter().find(|(_, c)| c.0 == car)) {
            for e in children.iter_descendants(root) {
                if let Ok((_, name)) = named.get(e) {
                    if lay.hide.iter().any(|h| h == base(&name.0)) {
                        commands.entity(e).insert(Visibility::Hidden);
                    }
                }
            }
        }
        info!("dash: {} on {} mesh(es), {}x{}", key, ents.len(), w, h);
        hud.target = Some(Target { image, layout: key, bg, size: (w, h) });
        hud.pending = None;
    }
    if now - hud.last < 0.05 {
        return;
    }
    hud.last = now;
    let Some(vals) = values(&l.replay, &l.odo, &hud.stats, car, playback.t) else { return };
    let Some(tg) = hud.target.as_ref() else { return };
    let Some(layout) = hud.layouts.get(&tg.layout) else { return };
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

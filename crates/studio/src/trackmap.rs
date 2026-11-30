//! The track-map sticker in the cockpit (material WCSWHEEL). The car models
//! ship with a placeholder map (Le Mans) that the game replaces at runtime;
//! this draws the replay's own track in the same style: dark chalkboard,
//! three coloured sectors, numbered corners, chequered start/finish.
//! The texture goes on the WCSWHEEL materials in the viewport and is saved to
//! models/lmu/trackmaps/<replay>.png for renders.

use crate::dash_hud;
use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};
use bevy::asset::RenderAssetUsages;
use bevy::gltf::GltfMaterialName;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use std::collections::HashSet;

const W: usize = 256;
const H: usize = 512;
static FONT: &[u8] = include_bytes!("../fonts/Oxanium.ttf");

#[derive(Resource, Default)]
pub struct TrackMap {
    built_for: String,
    with_sf: bool,
    image: Option<Handle<Image>>,
    done: HashSet<AssetId<StandardMaterial>>,
}

fn hash(x: i32, y: i32) -> f32 {
    let n = (x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263)) as u32;
    let n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    (n ^ (n >> 16)) as f32 / u32::MAX as f32
}

fn blend(px: &mut [u8], x: i32, y: i32, c: [u8; 3], a: f32) {
    if x < 0 || y < 0 || x as usize >= W || y as usize >= H || a <= 0.0 {
        return;
    }
    let i = (y as usize * W + x as usize) * 4;
    for k in 0..3 {
        px[i + k] = (px[i + k] as f32 * (1.0 - a) + c[k] as f32 * a) as u8;
    }
}

fn disc(px: &mut [u8], cx: f32, cy: f32, r: f32, c: [u8; 3]) {
    let (x0, x1, y0, y1) = ((cx - r - 1.0) as i32, (cx + r + 1.0) as i32, (cy - r - 1.0) as i32, (cy + r + 1.0) as i32);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            blend(px, x, y, c, (r + 0.5 - d).clamp(0.0, 1.0));
        }
    }
}

fn text(px: &mut [u8], s: &str, cx: f32, cy: f32, size: f32, c: [u8; 3]) {
    let Ok(f) = FontRef::try_from_slice(FONT) else { return };
    let scale = PxScale::from(size * 1.4);
    let sf = f.as_scaled(scale);
    let width: f32 = s.chars().map(|ch| sf.h_advance(sf.glyph_id(ch))).sum();
    let mut pen = cx - width / 2.0;
    for ch in s.chars() {
        let id = sf.glyph_id(ch);
        let g = id.with_scale_and_position(scale, point(pen, cy + size / 2.0));
        pen += sf.h_advance(id);
        if let Some(o) = f.outline_glyph(g) {
            let b = o.px_bounds();
            o.draw(|gx, gy, a| blend(px, b.min.x as i32 + gx as i32, b.min.y as i32 + gy as i32, c, a));
        }
    }
}

/// Render the map. `sf` = index of the start/finish point on `center`.
pub fn render(center: &[Vec3], sf: usize) -> Vec<u8> {
    let mut px = vec![0u8; W * H * 4];
    // chalkboard
    for y in 0..H {
        for x in 0..W {
            let n = 0.6 * hash(x as i32, y as i32) + 0.4 * hash(x as i32 / 7, y as i32 / 7);
            let v = (38.0 + 10.0 * n) as u8;
            let i = (y * W + x) * 4;
            px[i..i + 4].copy_from_slice(&[v, v, v.saturating_add(1), 255]);
        }
    }
    let n = center.len();
    if n < 20 {
        return px;
    }
    // 2D, rotated so the long axis is vertical (PCA)
    let pts: Vec<Vec2> = center.iter().map(|p| Vec2::new(p.x, p.z)).collect();
    let mean = pts.iter().copied().sum::<Vec2>() / n as f32;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in &pts {
        let d = *p - mean;
        sxx += d.x * d.x;
        syy += d.y * d.y;
        sxy += d.x * d.y;
    }
    let ang = 0.5 * (2.0 * sxy).atan2(sxx - syy); // major axis angle
    let rot = Vec2::from_angle(std::f32::consts::FRAC_PI_2 - ang);
    let q: Vec<Vec2> = pts.iter().map(|p| -rot.rotate(*p - mean)).collect();
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in &q {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let margin = 26.0;
    let s = ((W as f32 - 2.0 * margin) / (hi.x - lo.x).max(1.0)).min((H as f32 - 2.0 * margin) / (hi.y - lo.y).max(1.0));
    let off = Vec2::new(W as f32, H as f32) * 0.5 - (lo + hi) * 0.5 * s;
    let to_px = |p: Vec2| p * s + off;
    // arc length from start/finish
    let mut dist = vec![0.0f32; n];
    let mut total = 0.0;
    for k in 1..=n {
        let a = pts[(sf + k - 1) % n];
        let b = pts[(sf + k) % n];
        total += a.distance(b);
        if k < n {
            dist[(sf + k) % n] = total;
        }
    }
    let sector_col = [[205, 45, 45], [212, 200, 70], [236, 236, 236]];
    // track line, sector coloured
    for k in 0..n {
        let i = (sf + k) % n;
        let j = (i + 1) % n;
        let col = sector_col[((dist[i] / total * 3.0) as usize).min(2)];
        let (a, b) = (to_px(q[i]), to_px(q[j]));
        let steps = (a.distance(b).ceil() as usize).max(1);
        for t in 0..=steps {
            let p = a.lerp(b, t as f32 / steps as f32);
            disc(&mut px, p.x, p.y, 2.2, col);
        }
    }
    // corners at two scales: tight ones (chicanes, hairpins) over +-12 m and
    // long bends over +-45 m; non-maximum suppression 70 m apart
    let step = (total / n as f32).max(0.5);
    let heading = |i: usize| {
        let d = pts[(i + 1) % n] - pts[i];
        d.y.atan2(d.x)
    };
    let turn_over = |metres: f32| -> Vec<f32> {
        let win = ((metres / step) as usize).max(2);
        (0..n)
            .map(|i| {
                let mut d = heading((i + win) % n) - heading((i + n - win) % n);
                while d > std::f32::consts::PI {
                    d -= std::f32::consts::TAU;
                }
                while d < -std::f32::consts::PI {
                    d += std::f32::consts::TAU;
                }
                d
            })
            .collect()
    };
    let (t_short, t_long) = (turn_over(12.0), turn_over(45.0));
    let score: Vec<f32> = (0..n)
        .map(|i| (t_short[i].abs() / 19f32.to_radians()).max(t_long[i].abs() / 42f32.to_radians()))
        .collect();
    let turn: Vec<f32> = (0..n)
        .map(|i| if t_short[i].abs() / 19f32.to_radians() >= t_long[i].abs() / 42f32.to_radians() { t_short[i] } else { t_long[i] })
        .collect();
    let mut corners: Vec<usize> = Vec::new();
    let min_gap = (70.0 / step) as usize;
    let mut order: Vec<usize> = (0..n).filter(|&i| score[i] > 1.0).collect();
    order.sort_by(|a, b| score[*b].total_cmp(&score[*a]));
    for i in order {
        if corners.iter().all(|&c| {
            let d = (c as i32 - i as i32).unsigned_abs() as usize;
            d.min(n - d) > min_gap
        }) {
            corners.push(i);
        }
    }
    corners.sort_by(|a, b| dist[*a].total_cmp(&dist[*b]));
    for (num, &i) in corners.iter().enumerate() {
        let a = to_px(q[(i + n - 2) % n]);
        let b = to_px(q[(i + 2) % n]);
        let dir = (b - a).normalize_or_zero();
        // outside of the corner: away from the turn direction (screen y is flipped)
        let side = if turn[i] > 0.0 { 1.0 } else { -1.0 };
        let normal = Vec2::new(-dir.y, dir.x) * side;
        let c = to_px(q[i]) + normal * 13.0;
        disc(&mut px, c.x, c.y, 7.5, [235, 235, 235]);
        disc(&mut px, c.x, c.y, 6.5, [14, 14, 16]);
        text(&mut px, &format!("{}", num + 1), c.x, c.y, 6.5, [240, 240, 240]);
    }
    // chequered flag at start/finish
    let p = to_px(q[sf]);
    let d = (to_px(q[(sf + 2) % n]) - p).normalize_or_zero();
    let nrm = Vec2::new(-d.y, d.x);
    let base = p + nrm * 12.0;
    for gy in 0..3 {
        for gx in 0..4 {
            let col = if (gx + gy) % 2 == 0 { [245, 245, 245] } else { [15, 15, 15] };
            for yy in 0..3 {
                for xx in 0..3 {
                    blend(&mut px, (base.x - 6.0) as i32 + gx * 3 + xx, (base.y - 4.0) as i32 + gy * 3 + yy, col, 1.0);
                }
            }
        }
    }
    px
}

fn out_path(replay: &std::path::Path) -> std::path::PathBuf {
    let stem = replay.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/lmu/trackmaps/{stem}.png"))
}

/// Path of the saved map for renders (if built).
pub fn file_for(replay: &std::path::Path) -> Option<String> {
    let p = out_path(replay);
    p.exists().then(|| p.to_string_lossy().into_owned())
}

#[allow(clippy::too_many_arguments)]
pub fn trackmap_system(
    mut tm: ResMut<TrackMap>,
    loaded: Option<Res<crate::Loaded>>,
    q: Query<(&MeshMaterial3d<StandardMaterial>, &GltfMaterialName)>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(l) = loaded else { return };
    let Some(track) = l.track.as_ref() else { return };
    let sf_known = dash_hud::telemetry_sf_time().is_some();
    if tm.built_for != l.name || (sf_known && !tm.with_sf) {
        // start/finish: where the player's lap distance wraps (telemetry), else the lap start
        let n = track.center.len();
        let mut sf = 0;
        if let Some((car, t)) = dash_hud::telemetry_sf_time() {
            if let Some(s) = l.replay.cars.get(&car).and_then(|c| c.state_at(t)) {
                let p = crate::track::to_bevy(s.pos);
                sf = (0..n).min_by(|a, b| track.center[*a].distance_squared(p).total_cmp(&track.center[*b].distance_squared(p))).unwrap_or(0);
            }
        }
        let px = render(&track.center, sf);
        let path = out_path(&l.path);
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        let _ = image::save_buffer(&path, &px, W as u32, H as u32, image::ExtendedColorType::Rgba8);
        let img = images.add(Image::new(
            Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
            TextureDimension::D2,
            px,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        ));
        tm.image = Some(img);
        tm.done.clear();
        tm.built_for = l.name.clone();
        tm.with_sf = sf_known;
        info!("track map drawn, start/finish {}", if sf_known { "from telemetry" } else { "estimated" });
    }
    let Some(img) = tm.image.clone() else { return };
    for (h, name) in &q {
        let id = h.0.id();
        if tm.done.contains(&id) {
            continue;
        }
        let b = name.0.split('.').next().unwrap_or("");
        if b != "WCSWHEEL" {
            continue;
        }
        if let Some(m) = mats.get_mut(&h.0) {
            m.base_color_texture = Some(img.clone());
        }
        tm.done.insert(id);
    }
}

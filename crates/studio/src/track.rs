//! Builds a drivable-looking track from nothing but the cars' recorded paths.
//!
//! 1. Pick the cleanest full lap any car drove → centerline.
//! 2. Project every car's samples onto that centerline to measure how far left
//!    and right cars actually went → per-point track edges.
//! 3. Extrude asphalt, edge lines, kerbs on corners, grass run-off and barriers.

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use vcr::Replay;

/// LMU (rFactor 2) world space → Bevy world space. LMU is left-handed, so we
/// mirror Z to get the real-world layout in Bevy's right-handed space.
pub fn to_bevy(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0], p[1], -p[2])
}

/// LMU rotation (x = pitch, y = yaw, z = roll, radians) → Bevy rotation for a
/// car mesh whose nose points down +Z.
pub fn rot_to_bevy(r: [f32; 3]) -> Quat {
    Quat::from_euler(EulerRot::YXZ, -r[1], -r[0], r[2])
}

#[allow(dead_code)]
pub struct TrackModel {
    pub center: Vec<Vec3>,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub lap_car: u8,
    pub lap_time: f32,
}

impl TrackModel {
    pub fn length(&self) -> f32 {
        self.center.windows(2).map(|w| w[0].distance(w[1])).sum()
    }

    /// Unit vector pointing to the right of the driving direction at point `i`.
    pub fn right_dir(&self, i: usize) -> Vec3 {
        let n = self.center.len();
        let a = self.center[(i + n - 1) % n];
        let b = self.center[(i + 1) % n];
        let fwd = (b - a).with_y(0.0).normalize_or(Vec3::Z);
        fwd.cross(Vec3::Y).normalize()
    }
}

/// `f` for every item on all the cores, answers in order.
pub fn each<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(4, |c| c.get());
    let mut got: Vec<(usize, R)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..cores.min(items.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(x) = items.get(i) else { return mine };
                        mine.push((i, f(x)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
    });
    got.sort_by_key(|g| g.0);
    got.into_iter().map(|g| g.1).collect()
}

/// Finds the fastest clean lap in the replay and turns it into a track model.
pub fn build(replay: &Replay) -> Option<TrackModel> {
    let cars: Vec<_> = replay.cars.iter().collect();
    let laps = each(&cars, |(id, car)| {
        let mut best: Option<(f32, u8, usize, usize)> = None;
        if !car.moved() {
            return None;
        }
        let s = &car.samples;
        let step = (s.len() / 400).max(1);
        let mut i = 0;
        while i < s.len() {
            if let Some((end, time)) = lap_from(s, i) {
                if best.map_or(true, |b| time < b.0) {
                    best = Some((time, **id, i, end));
                }
            }
            i += step;
        }
        best
    });
    let mut best: Option<(f32, u8, usize, usize)> = None;
    for l in laps.into_iter().flatten() {
        if best.map_or(true, |b| l.0 < b.0) {
            best = Some(l);
        }
    }
    let (lap_time, lap_car, a, b) = best?;
    let raw: Vec<Vec3> = replay.cars[&lap_car].samples[a..=b]
        .iter()
        .map(|s| to_bevy(s.pos))
        .collect();
    let center = smooth_closed(&resample(&raw, 2.0), 4);
    let (left, right) = measure_edges(replay, &center);
    Some(TrackModel {
        center,
        left,
        right,
        lap_car,
        lap_time,
    })
}

/// From sample `start`, follow the car until it comes back to the same spot
/// after driving at least 1.5 km without teleporting. Returns (end index, lap time).
fn lap_from(s: &[vcr::Sample], start: usize) -> Option<(usize, f32)> {
    let p0 = to_bevy(s[start].pos);
    let mut dist = 0.0;
    let mut prev = p0;
    for (j, smp) in s.iter().enumerate().skip(start + 1) {
        let p = to_bevy(smp.pos);
        let step = p.distance(prev);
        let dt = smp.t - s[j - 1].t;
        if step > 40.0 || dt > 1.0 {
            return None;
        }
        // Must be properly at speed at the start, or it's a pit exit.
        if j == start + 5 && dist / (smp.t - s[start].t).max(0.01) < 30.0 {
            return None;
        }
        dist += step;
        prev = p;
        if dist > 1500.0 && p.distance(p0) < 6.0 {
            return Some((j, smp.t - s[start].t));
        }
        if dist > 30_000.0 {
            return None;
        }
    }
    None
}

fn resample(pts: &[Vec3], spacing: f32) -> Vec<Vec3> {
    let mut out = vec![pts[0]];
    let mut carry = 0.0;
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let len = a.distance(b);
        if len < 1e-4 {
            continue;
        }
        let mut d = spacing - carry;
        while d <= len {
            out.push(a.lerp(b, d / len));
            d += spacing;
        }
        carry = len - (d - spacing);
    }
    out
}

fn smooth_closed(pts: &[Vec3], radius: usize) -> Vec<Vec3> {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let mut acc = Vec3::ZERO;
            for k in 0..=2 * radius {
                acc += pts[(i + n + k - radius) % n];
            }
            acc / (2 * radius + 1) as f32
        })
        .collect()
}

/// Spatial hash over the centerline so projecting ~100k samples is fast.
struct Grid {
    cell: f32,
    map: std::collections::HashMap<(i32, i32), Vec<usize>>,
}

impl Grid {
    fn new(pts: &[Vec3], cell: f32) -> Self {
        let mut map: std::collections::HashMap<(i32, i32), Vec<usize>> = Default::default();
        for (i, p) in pts.iter().enumerate() {
            map.entry(((p.x / cell).floor() as i32, (p.z / cell).floor() as i32))
                .or_default()
                .push(i);
        }
        Self { cell, map }
    }
    fn nearest(&self, pts: &[Vec3], p: Vec3) -> Option<(usize, f32)> {
        let (cx, cz) = (
            (p.x / self.cell).floor() as i32,
            (p.z / self.cell).floor() as i32,
        );
        let mut best: Option<(usize, f32)> = None;
        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(v) = self.map.get(&(cx + dx, cz + dz)) {
                    for &i in v {
                        let d = pts[i].with_y(0.0).distance_squared(p.with_y(0.0));
                        if best.map_or(true, |b| d < b.1) {
                            best = Some((i, d));
                        }
                    }
                }
            }
        }
        best
    }
}

fn measure_edges(replay: &Replay, center: &[Vec3]) -> (Vec<f32>, Vec<f32>) {
    let n = center.len();
    let grid = Grid::new(center, 25.0);
    let tm = TrackModel {
        center: center.to_vec(),
        left: vec![],
        right: vec![],
        lap_car: 0,
        lap_time: 0.0,
    };
    let mut offsets: Vec<Vec<f32>> = vec![Vec::new(); n];
    let cars: Vec<_> = replay.cars.values().collect();
    let found = each(&cars, |car| {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for s in car.samples.iter().step_by(3) {
            let p = to_bevy(s.pos);
            if let Some((i, d2)) = grid.nearest(center, p) {
                if d2 > 20.0 * 20.0 || (p.y - center[i].y).abs() > 4.0 {
                    continue; // pit lane, garage, off on a different road
                }
                out.push((i as u32, (p - center[i]).dot(tm.right_dir(i))));
            }
        }
        out
    });
    for (i, d) in found.into_iter().flatten() {
        offsets[i as usize].push(d);
    }
    // Pool neighbours: one car on track only ever covers a thin line.
    let bucket = 12;
    let points: Vec<usize> = (0..n).collect();
    let edges = each(&points, |&i| {
        let mut v: Vec<f32> = Vec::new();
        for k in 0..=2 * bucket {
            v.extend_from_slice(&offsets[(i + n + k - bucket) % n]);
        }
        let mut pick = |q: f32| {
            if v.is_empty() {
                0.0
            } else {
                let k = ((v.len() - 1) as f32 * q) as usize;
                *v.select_nth_unstable_by(k, f32::total_cmp).1
            }
        };
        // Cars sit ~1 m inside the edge; keep a sane width when data is thin.
        ((-pick(0.02) + 2.0).clamp(5.0, 14.0), (pick(0.98) + 2.0).clamp(5.0, 14.0))
    });
    let (left, right): (Vec<f32>, Vec<f32>) = edges.into_iter().unzip();
    (smooth_scalar(&left, 15), smooth_scalar(&right, 15))
}

fn smooth_scalar(v: &[f32], r: usize) -> Vec<f32> {
    let n = v.len();
    (0..n)
        .map(|i| (0..=2 * r).map(|k| v[(i + n + k - r) % n]).sum::<f32>() / (2 * r + 1) as f32)
        .collect()
}

/// Curvature (1/m) at each point, signed: positive = turning right.
fn curvature(c: &[Vec3]) -> Vec<f32> {
    let n = c.len();
    let k = 4;
    (0..n)
        .map(|i| {
            let a = c[(i + n - k) % n].with_y(0.0);
            let b = c[i].with_y(0.0);
            let d = c[(i + k) % n].with_y(0.0);
            let t1 = (b - a).normalize_or_zero();
            let t2 = (d - b).normalize_or_zero();
            let turn = t1.cross(t2).y; // >0 left in right-handed Y-up
            -turn.asin() / (a.distance(d) * 0.5).max(0.1)
        })
        .collect()
}

/// A strip between two offset curves (offsets measured to the right, metres).
/// `y_in` / `y_out` lift each side; `color` picks a vertex colour per point.
fn strip(
    tm: &TrackModel,
    inner: impl Fn(usize) -> f32,
    outer: impl Fn(usize) -> f32,
    y_in: impl Fn(usize) -> f32,
    y_out: impl Fn(usize) -> f32,
    color: impl Fn(usize) -> [f32; 4],
    v_scale: f32,
) -> Mesh {
    let n = tm.center.len();
    let mut pos = Vec::with_capacity(2 * (n + 1));
    let mut nrm = Vec::with_capacity(2 * (n + 1));
    let mut uv = Vec::with_capacity(2 * (n + 1));
    let mut col = Vec::with_capacity(2 * (n + 1));
    let mut dist = 0.0;
    for j in 0..=n {
        let i = j % n;
        if j > 0 {
            dist += tm.center[i].distance(tm.center[j - 1]);
        }
        let r = tm.right_dir(i);
        let c = tm.center[i];
        pos.push((c + r * inner(i) + Vec3::Y * y_in(i)).to_array());
        pos.push((c + r * outer(i) + Vec3::Y * y_out(i)).to_array());
        nrm.push([0.0, 1.0, 0.0]);
        nrm.push([0.0, 1.0, 0.0]);
        uv.push([0.0, dist * v_scale]);
        uv.push([1.0, dist * v_scale]);
        let cc = color(i);
        col.push(cc);
        col.push(cc);
    }
    let mut idx = Vec::with_capacity(6 * n);
    for j in 0..n as u32 {
        let (a, b, c, d) = (2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 3);
        idx.extend_from_slice(&[a, c, b, b, c, d]);
    }
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
    .with_inserted_indices(Indices::U32(idx));
    m.compute_smooth_normals();
    fix_up_normals(&mut m);
    m
}

/// Make sure normals of mostly-flat strips point up (winding differs per side).
fn fix_up_normals(m: &mut Mesh) {
    if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(n)) =
        m.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for v in n.iter_mut() {
            if v[1] < 0.0 {
                *v = [-v[0], -v[1], -v[2]];
            }
        }
    }
}

pub struct TrackMeshes {
    pub asphalt: Mesh,
    pub lines: Vec<Mesh>,
    pub kerbs: Vec<Mesh>,
    pub grass: Vec<Mesh>,
    pub barriers: Vec<Mesh>,
    pub start_line: Mesh,
}

pub fn meshes(tm: &TrackModel) -> TrackMeshes {
    let curv = curvature(&tm.center);
    let flat = |_| 0.0;
    let white = |_| [1.0, 1.0, 1.0, 1.0];
    let asphalt = strip(tm, |i| -tm.left[i], |i| tm.right[i], flat, flat, white, 0.1);

    let lines = vec![
        strip(
            tm,
            |i| -tm.left[i] + 0.15,
            |i| -tm.left[i] + 0.45,
            |_| 0.01,
            |_| 0.01,
            white,
            1.0,
        ),
        strip(
            tm,
            |i| tm.right[i] - 0.45,
            |i| tm.right[i] - 0.15,
            |_| 0.01,
            |_| 0.01,
            white,
            1.0,
        ),
    ];

    // Kerbs on the inside and outside of real corners, red/white every ~4 m.
    let kerb_col = |i: usize| {
        if (i / 2) % 2 == 0 {
            [0.85, 0.08, 0.06, 1.0]
        } else {
            [0.95, 0.95, 0.95, 1.0]
        }
    };
    let corner = |i: usize| curv[i].abs() > 1.0 / 220.0;
    let kerb_w = |i: usize| if corner(i) { 1.4 } else { 0.0 };
    let kerbs = vec![
        strip(
            tm,
            |i| -tm.left[i] - kerb_w(i),
            |i| -tm.left[i],
            |_| 0.04,
            |_| 0.02,
            kerb_col,
            1.0,
        ),
        strip(
            tm,
            |i| tm.right[i],
            |i| tm.right[i] + kerb_w(i),
            |_| 0.02,
            |_| 0.04,
            kerb_col,
            1.0,
        ),
    ];

    let grass_w = |i: usize| if corner(i) { 28.0 } else { 16.0 };
    let green = |_| [1.0, 1.0, 1.0, 1.0];
    let grass = vec![
        strip(
            tm,
            |i| -tm.left[i] - kerb_w(i) - grass_w(i),
            |i| -tm.left[i] - kerb_w(i),
            |_| -0.6,
            |_| 0.0,
            green,
            0.05,
        ),
        strip(
            tm,
            |i| tm.right[i] + kerb_w(i),
            |i| tm.right[i] + kerb_w(i) + grass_w(i),
            |_| 0.0,
            |_| -0.6,
            green,
            0.05,
        ),
    ];

    // Barriers: vertical walls at the edge of the run-off.
    let wall = |side: f32| {
        let off = move |i: usize| {
            side * ((if side < 0.0 { tm.left[i] } else { tm.right[i] }) + kerb_w(i) + grass_w(i))
        };
        strip(
            tm,
            off,
            off,
            |_| -1.5,
            |_| 0.4,
            |_| [0.75, 0.77, 0.8, 1.0],
            0.5,
        )
    };
    let barriers = vec![wall(-1.0), wall(1.0)];

    // Start/finish line across the track at point 0.
    let r = tm.right_dir(0);
    let c = tm.center[0] + Vec3::Y * 0.015;
    let f = (tm.center[1] - tm.center[0]).normalize() * 0.6;
    let a = c - r * tm.left[0];
    let b = c + r * tm.right[0];
    let start_line = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            a.to_array(),
            b.to_array(),
            (a + f).to_array(),
            (b + f).to_array(),
        ],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; 4])
    .with_inserted_indices(Indices::U32(vec![0, 2, 1, 1, 2, 3, 0, 1, 2, 1, 3, 2]));

    TrackMeshes {
        asphalt,
        lines,
        kerbs,
        grass,
        barriers,
        start_line,
    }
}

/// Rolling ground that follows the track's elevation, so hilly circuits don't
/// float above a flat plane. Height = inverse-distance blend of nearby
/// centerline heights, sunk a little so it stays under the run-off.
pub fn terrain(tm: &TrackModel, margin: f32, cell: f32) -> Mesh {
    let pts: Vec<Vec3> = tm.center.iter().step_by(8).copied().collect();
    let (mut min, mut max) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for p in &pts {
        min = min.min(p.xz());
        max = max.max(p.xz());
    }
    min -= Vec2::splat(margin);
    max += Vec2::splat(margin);
    let nx = ((max.x - min.x) / cell).ceil() as usize + 1;
    let nz = ((max.y - min.y) / cell).ceil() as usize + 1;
    let mut pos = Vec::with_capacity(nx * nz);
    let mut uv = Vec::with_capacity(nx * nz);
    let rows: Vec<usize> = (0..nz).collect();
    for (p_, u_) in each(&rows, |&iz| {
        let (mut pos, mut uv) = (Vec::with_capacity(nx), Vec::with_capacity(nx));
        for ix in 0..nx {
            let x = min.x + ix as f32 * cell;
            let z = min.y + iz as f32 * cell;
            let (mut wsum, mut hsum, mut nearest) = (0.0f32, 0.0f32, f32::MAX);
            for p in &pts {
                let d2 = (p.x - x).powi(2) + (p.z - z).powi(2);
                nearest = nearest.min(d2);
                let w = 1.0 / (d2 + 25.0).powi(2);
                wsum += w;
                hsum += w * p.y;
            }
            // Close to the track: just under it. Far away: drop a bit more.
            let sink = 1.2 + (nearest.sqrt() / 60.0).min(6.0);
            pos.push([x, hsum / wsum - sink, z]);
            uv.push([x / 50.0, z / 50.0]);
        }
        (pos, uv)
    }) {
        pos.extend(p_);
        uv.extend(u_);
    }
    let mut idx = Vec::with_capacity((nx - 1) * (nz - 1) * 6);
    for iz in 0..nz as u32 - 1 {
        for ix in 0..nx as u32 - 1 {
            let a = iz * nx as u32 + ix;
            let b = a + 1;
            let c = a + nx as u32;
            let d = c + 1;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(idx));
    m.compute_smooth_normals();
    fix_up_normals(&mut m);
    m
}

/// Offset (metres from centerline, + = right) of the outer barrier at point `i`.
pub fn barrier_offset(tm: &TrackModel, i: usize, side: f32) -> f32 {
    let curv = 1.0 / 220.0;
    let n = tm.center.len();
    let k = 4;
    let a = tm.center[(i + n - k) % n].with_y(0.0);
    let b = tm.center[i].with_y(0.0);
    let d = tm.center[(i + k) % n].with_y(0.0);
    let turn = (b - a)
        .normalize_or_zero()
        .cross((d - b).normalize_or_zero())
        .y
        .asin()
        / (a.distance(d) * 0.5).max(0.1);
    let corner = turn.abs() > curv;
    let (kerb, grass) = if corner { (1.4, 28.0) } else { (0.0, 16.0) };
    let edge = if side < 0.0 { tm.left[i] } else { tm.right[i] };
    side * (edge + kerb + grass)
}

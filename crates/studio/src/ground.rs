//! Snap cars onto a track model's road surface.
//!
//! Third-party track models never match LMU's laser-scanned elevation
//! exactly (an old AC scan can be ±2 m off in places), so once the model is
//! loaded we build a height lookup from its road triangles and move every
//! replay sample vertically onto that surface. Done once per replay, in
//! place, so the live view, name tags and Blender export all agree.

use bevy::prelude::*;
use bevy::render::mesh::{Indices, VertexAttributeValues};
use std::collections::HashMap;

use crate::track::to_bevy;

const ROAD: [&str; 10] = [
    "asph", "apsh", "road", "pit", "curb", "kerb", "track", "tarmac", "groove", "rmbl",
];
const CELL: f32 = 4.0;
/// Only move a sample if a road surface is within this vertical distance.
const MAX_SHIFT: f32 = 4.0;

pub struct HeightField {
    tris: Vec<[Vec3; 3]>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

impl HeightField {
    pub fn new(tris: Vec<[Vec3; 3]>) -> Self {
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, t) in tris.iter().enumerate() {
            let (mut lo, mut hi) = (t[0].xz(), t[0].xz());
            for v in t {
                lo = lo.min(v.xz());
                hi = hi.max(v.xz());
            }
            let (x0, z0) = ((lo.x / CELL).floor() as i32, (lo.y / CELL).floor() as i32);
            let (x1, z1) = ((hi.x / CELL).floor() as i32, (hi.y / CELL).floor() as i32);
            if (x1 - x0) * (z1 - z0) > 400 {
                continue; // huge triangle: not a road surface piece
            }
            for x in x0..=x1 {
                for z in z0..=z1 {
                    grid.entry((x, z)).or_default().push(i as u32);
                }
            }
        }
        Self { tris, grid }
    }

    /// Height of the road surface under (x, z) closest to `near_y`.
    pub fn height(&self, x: f32, z: f32, near_y: f32) -> Option<f32> {
        let key = ((x / CELL).floor() as i32, (z / CELL).floor() as i32);
        let mut best: Option<f32> = None;
        for &i in self.grid.get(&key)? {
            let [a, b, c] = self.tris[i as usize];
            let v0 = c.xz() - a.xz();
            let v1 = b.xz() - a.xz();
            let v2 = Vec2::new(x, z) - a.xz();
            let d = v0.x * v1.y - v1.x * v0.y;
            if d.abs() < 1e-8 {
                continue;
            }
            let u = (v2.x * v1.y - v1.x * v2.y) / d;
            let v = (v0.x * v2.y - v2.x * v0.y) / d;
            if u < -1e-4 || v < -1e-4 || u + v > 1.0001 {
                continue;
            }
            let y = a.y + u * (c.y - a.y) + v * (b.y - a.y);
            if best.is_none_or(|b| (y - near_y).abs() < (b - near_y).abs()) {
                best = Some(y);
            }
        }
        best
    }
}

#[derive(Resource, Default)]
pub struct GroundState {
    /// Frames since the track model spawned (meshes need a moment to load).
    pub frames: u32,
    pub done: bool,
}

/// Collect road triangles from the spawned track model (world space).
pub fn road_triangles(
    roots: &Query<Entity, With<crate::TrackRoot>>,
    children: &Query<&Children>,
    meshes_q: &Query<(
        &Mesh3d,
        &GlobalTransform,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    meshes: &Assets<Mesh>,
) -> Vec<[Vec3; 3]> {
    named_triangles(roots, children, meshes_q, meshes, &ROAD)
}

/// Kerb surfaces (for kerb camera shake).
pub const KERB: [&str; 4] = ["curb", "kerb", "rmbl", "rumbl"];

/// World triangles of the track meshes whose material name contains one of `keys`.
pub fn named_triangles(
    roots: &Query<Entity, With<crate::TrackRoot>>,
    children: &Query<&Children>,
    meshes_q: &Query<(
        &Mesh3d,
        &GlobalTransform,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    meshes: &Assets<Mesh>,
    keys: &[&str],
) -> Vec<[Vec3; 3]> {
    let mut out = Vec::new();
    for root in roots.iter() {
        for e in children.iter_descendants(root) {
            let Ok((m, gt, name)) = meshes_q.get(e) else {
                continue;
            };
            let lower = name.map(|n| n.0.to_lowercase()).unwrap_or_default();
            if !keys.iter().any(|k| lower.contains(k)) {
                continue;
            }
            let Some(mesh) = meshes.get(&m.0) else {
                continue;
            };
            let Some(VertexAttributeValues::Float32x3(pos)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            let mat = gt.compute_matrix();
            let w: Vec<Vec3> = pos
                .iter()
                .map(|p| mat.transform_point3(Vec3::from(*p)))
                .collect();
            let idx: Vec<usize> = match mesh.indices() {
                Some(Indices::U32(i)) => i.iter().map(|&v| v as usize).collect(),
                Some(Indices::U16(i)) => i.iter().map(|&v| v as usize).collect(),
                None => (0..w.len()).collect(),
            };
            for t in idx.chunks_exact(3) {
                out.push([w[t[0]], w[t[1]], w[t[2]]]);
            }
        }
    }
    out
}

/// Move every car sample onto the road surface. Returns (moved, total).
///
/// The raw per-sample correction jumps a few cm wherever the model has seams,
/// kerbs or decal layers, which makes the car (and any camera following it)
/// shake. So the correction is smoothed over ~0.6 s before it is applied.
pub fn snap(replay: &mut vcr::Replay, hf: &HeightField) -> (usize, usize) {
    const HALF: usize = 15; // samples each side (50 Hz)
    let (mut moved, mut total) = (0, 0);
    for car in replay.cars.values_mut() {
        let n = car.samples.len();
        let mut delta = vec![0.0f32; n];
        let mut valid = vec![false; n];
        for (i, s) in car.samples.iter().enumerate() {
            total += 1;
            let p = to_bevy(s.pos);
            if let Some(y) = hf.height(p.x, p.z, p.y) {
                if (y - p.y).abs() < MAX_SHIFT {
                    delta[i] = y - p.y;
                    valid[i] = true;
                    moved += 1;
                }
            }
        }
        // moving average of the valid corrections (prefix sums)
        let mut sum = vec![0.0f64; n + 1];
        let mut cnt = vec![0u32; n + 1];
        for i in 0..n {
            sum[i + 1] = sum[i] + if valid[i] { delta[i] as f64 } else { 0.0 };
            cnt[i + 1] = cnt[i] + valid[i] as u32;
        }
        for i in 0..n {
            let lo = i.saturating_sub(HALF);
            let hi = (i + HALF + 1).min(n);
            let c = cnt[hi] - cnt[lo];
            if c > 0 {
                car.samples[i].pos[1] += ((sum[hi] - sum[lo]) / c as f64) as f32;
            }
        }
    }
    (moved, total)
}

/// Every triangle of the track model (world space), for line-of-sight checks.
pub fn all_triangles(
    roots: &Query<Entity, With<crate::TrackRoot>>,
    children: &Query<&Children>,
    meshes_q: &Query<(
        &Mesh3d,
        &GlobalTransform,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    meshes: &Assets<Mesh>,
) -> Vec<[Vec3; 3]> {
    let mut out = Vec::new();
    for root in roots.iter() {
        for e in children.iter_descendants(root) {
            let Ok((m, gt, _)) = meshes_q.get(e) else {
                continue;
            };
            let Some(mesh) = meshes.get(&m.0) else {
                continue;
            };
            let Some(VertexAttributeValues::Float32x3(pos)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            let mat = gt.compute_matrix();
            let w: Vec<Vec3> = pos
                .iter()
                .map(|p| mat.transform_point3(Vec3::from(*p)))
                .collect();
            match mesh.indices() {
                Some(Indices::U32(i)) => out.extend(
                    i.chunks_exact(3)
                        .map(|t| [w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]]),
                ),
                Some(Indices::U16(i)) => out.extend(
                    i.chunks_exact(3)
                        .map(|t| [w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]]),
                ),
                None => out.extend(w.chunks_exact(3).map(|t| [t[0], t[1], t[2]])),
            }
        }
    }
    out
}

/// Möller–Trumbore: distance along `dir` (unit) to the triangle, if hit.
fn ray_tri(o: Vec3, dir: Vec3, t: &[Vec3; 3]) -> Option<f32> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - t[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let d = e2.dot(q) * inv;
    (d > 0.0).then_some(d)
}

/// Pull each camera spot back towards its target until nothing in the track
/// model is between them. Returns how many spots moved.
pub fn clear_spots(spots: &mut [Vec3], targets: &[Vec3], tris: &[[Vec3; 3]]) -> usize {
    let mut moved = 0;
    for (spot, &target) in spots.iter_mut().zip(targets) {
        let lo = spot.min(target) - Vec3::splat(1.0);
        let hi = spot.max(target) + Vec3::splat(1.0);
        let len = spot.distance(target);
        let dir = (*spot - target) / len.max(1e-3);
        let mut nearest = len;
        for t in tris {
            let tlo = t[0].min(t[1]).min(t[2]);
            let thi = t[0].max(t[1]).max(t[2]);
            if thi.cmplt(lo).any() || tlo.cmpgt(hi).any() {
                continue;
            }
            if let Some(d) = ray_tri(target, dir, t) {
                nearest = nearest.min(d);
            }
        }
        if nearest < len - 0.5 {
            *spot = target + dir * (nearest - 1.5).max(3.0);
            moved += 1;
        }
    }
    moved
}

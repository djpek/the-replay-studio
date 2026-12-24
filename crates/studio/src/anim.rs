//! Moving parts on real car models: wheels roll with distance travelled, front
//! wheels and the steering wheel turn with the car's turn rate, and rims swap
//! to their motion-blurred version at speed.
//!
//! Works with models that split parts into named nodes the way sim cars do:
//! `WHEEL_LF..`, `DISC_LF..`, `SUSP_LF..`, `RIM_LF..`, `RIM_BLUR_LF..`, `STEER_HR..`.
//! Everything is computed from replay time, so scrubbing backwards stays consistent.

use bevy::prelude::*;
use bevy::render::mesh::MeshAabb;
use std::collections::HashMap;

use crate::track::{rot_to_bevy, to_bevy};

/// The game shows its backfire mesh (the Camaro has one) only for the moment of a pop; here it stood beside the car
/// as a grey block.
pub fn hide_backfire(mut new: Query<(&Name, &mut Visibility), Added<Name>>) {
    for (name, mut vis) in &mut new {
        if name.as_str().to_ascii_lowercase().contains("backfire") {
            *vis = Visibility::Hidden;
        }
    }
}

/// Marks a car drawn with a real model (rig gets set up once the scene spawns).
#[derive(Component)]
pub struct HasModel;

/// How a car model stands on its springs and steers (models/lmu/susp.json, tools/susp_table.py).
#[derive(Component, Clone, Copy, Debug, serde::Deserialize)]
#[serde(default)]
pub struct Susp {
    /// the replay's travel numbers of a car standing still, front and rear
    pub still: [f32; 2],
    /// ... and at a typical moment of a lap
    pub run: [f32; 2],
    /// metres the model's wheels move up to stand at the car's ride height
    pub rest: [f32; 2],
    /// the modelled tyres' lowest points
    pub bottom: Option<[f32; 2]>,
    /// half the steering wheel's range and the front wheels' angle there, degrees
    pub lock: [f32; 2],
}

impl Default for Susp {
    fn default() -> Self {
        Self { still: [-38.0, -66.0], run: [-24.0, -40.0], rest: [0.0; 2], bottom: None, lock: [250.0, 17.5] }
    }
}

impl Susp {
    /// How far a wheel sits above where it was modelled (metres), for the replay's travel number.
    pub fn wheel_up(&self, front: bool, travel: f32) -> f32 {
        let k = if front { 0 } else { 1 };
        let run = self.rest[k] + (self.run[k] - self.still[k]) * vcr::SUSP_M;
        let d = (travel - self.run[k]) * vcr::SUSP_M;
        // the game lets a hard hit push the wheel through the arch: from 2 cm on it gives less and less
        let d = if d > 0.0 { 0.024 * (d / 0.024).tanh() } else { d.max(-0.10) };
        run + d
    }

    /// Typical height of the tyres' lowest points in the model while driving.
    pub fn road(&self) -> Option<f32> {
        let b = self.bottom?;
        Some((0..2).map(|k| b[k] + self.wheel_up(k == 0, self.run[k])).sum::<f32>() / 2.0)
    }
}

/// Which of the replay's four wheels a place in the car belongs to (left = +X, nose = +Z).
pub fn corner(p: Vec3) -> usize {
    (if p.z > 0.0 { 0 } else { 2 }) + (if p.x > 0.0 { 0 } else { 1 })
}

/// Height of each wheel over its modelled place (left front, right front, left rear, right rear; metres).
pub fn wheels_up(susp: &Susp, s: &vcr::Sample) -> [f32; 4] {
    if s.susp == [0; 4] {
        return std::array::from_fn(|k| susp.wheel_up(k < 2, susp.run[k / 2])); // no data
    }
    std::array::from_fn(|k| susp.wheel_up(k < 2, s.susp[k] as f32))
}

#[derive(Clone, Copy, Debug)]
pub enum Part {
    /// Rolls and (front only) steers.
    Wheel { front: bool },
    /// Steers only (upright / caliper).
    Upright,
    /// Steering wheel.
    SteeringWheel,
}

#[derive(Clone)]
pub struct RigNode {
    pub entity: Entity,
    /// glTF node name, so exporters can find the same part.
    pub name: String,
    pub part: Part,
    pub base: Transform,
    /// Rotation centre in the node's own space (centre of its meshes), since
    /// some exports put every wheel's origin at the middle of the car.
    pub pivot: Vec3,
    /// Node rotation relative to the car root, to turn car-space rotations into local ones.
    pub rel: Quat,
    /// Wheels: the real axle direction in car space (camber/toe baked into
    /// the mesh tilt it off the car's X axis; spinning about X made the
    /// wheel wobble).
    pub axis: Vec3,
    /// Rotation centre in car space (for suspension travel).
    pub car_pos: Vec3,
}

/// Direction of least spread of a set of points (a wheel's axle).
fn thin_axis(pts: &[Vec3], prefer: Vec3) -> Option<Vec3> {
    if pts.len() < 12 {
        return None;
    }
    let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let mut m = Mat3::ZERO;
    for p in pts {
        let d = *p - c;
        m += Mat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    m *= 1.0 / pts.len() as f32;
    // power iteration on (trace*I - C): its largest eigenvector is C's smallest
    let tr = m.x_axis.x + m.y_axis.y + m.z_axis.z;
    let a = Mat3::from_diagonal(Vec3::splat(tr)) - m;
    let mut v = prefer;
    for _ in 0..40 {
        v = (a * v).normalize_or_zero();
        if v == Vec3::ZERO {
            return None;
        }
    }
    let v = if v.dot(prefer) < 0.0 { -v } else { v };
    // only accept an axis close to the expected one (a few degrees of camber /
    // toe for wheels, the column rake for steering wheels)
    (v.dot(prefer) > 0.75).then_some(v)
}

#[derive(Component, Default)]
pub struct Rig {
    /// how this car model stands and steers
    pub susp: Susp,
    pub nodes: Vec<RigNode>,
    pub sharp_rims: Vec<Entity>,
    pub blur_rims: Vec<Entity>,
    pub sharp_names: Vec<String>,
    pub blur_names: Vec<String>,
    /// Game cars: the driver's helmet (hidden in the cockpit view), the
    /// detailed interior (only needed onboard) and the low-detail one.
    pub helmet: Vec<Entity>,
    pub cockpit_in: Vec<Entity>,
    pub cockpit_out: Vec<Entity>,
    /// the driver's body mesh (arms + hands deformed with the steering)
    pub driver: Vec<Entity>,
    pub driver_names: Vec<String>,
}

/// Steering-wheel angle (radians about its column) at time `t`: the driver's own, out of the replay.
pub fn steer_wheel_angle(susp: &Susp, car: &vcr::CarTrack, t: f32) -> f32 {
    car.state_at(t).map_or(0.0, |s| s.steer * susp.lock[0].to_radians())
}

/// Distance driven by each car at each sample (metres), for wheel rotation.
#[derive(Default)]
pub struct Odometers(pub HashMap<u8, Vec<f32>>, HashMap<u8, Vec<[u16; 4]>>);

/// One turn in the wheel phases below.
const PHASE: f64 = 65536.0;

impl Odometers {
    pub fn build(replay: &vcr::Replay) -> Self {
        let cars: Vec<_> = replay.cars.iter().collect();
        let odos = crate::track::each(&cars, |(id, car)| {
            let mut odo = Vec::with_capacity(car.samples.len());
            let mut d = 0.0;
            for (i, s) in car.samples.iter().enumerate() {
                if i > 0 {
                    let step = to_bevy(s.pos).distance(to_bevy(car.samples[i - 1].pos));
                    if step < 60.0 {
                        d += step; // ignore teleports to the garage
                    }
                }
                odo.push(d);
            }
            // how far round each wheel has turned, from the replay's own wheel speeds
            let mut turned = Vec::with_capacity(car.samples.len());
            let mut a = [0f64; 4];
            for (i, s) in car.samples.iter().enumerate() {
                if i > 0 {
                    let p = &car.samples[i - 1];
                    let dt = (s.t - p.t).clamp(0.0, 1.0) as f64;
                    for k in 0..4 {
                        a[k] += (p.wheel[k] as f64 + s.wheel[k] as f64) / 32.0 * dt / std::f64::consts::TAU;
                        a[k] = a[k].rem_euclid(1.0);
                    }
                }
                turned.push(a.map(|x| (x * PHASE) as u16));
            }
            (**id, odo, turned)
        });
        let (mut m, mut w) = (HashMap::new(), HashMap::new());
        for (id, odo, turned) in odos {
            m.insert(id, odo);
            w.insert(id, turned);
        }
        Self(m, w)
    }

    /// How far round each wheel stands (radians) at time `t`.
    pub fn wheels(&self, car: &vcr::CarTrack, t: f32) -> [f32; 4] {
        let s = &car.samples;
        let Some(w) = self.1.get(&car.id).filter(|w| w.len() == s.len() && !w.is_empty()) else {
            return [0.0; 4];
        };
        let i = s.partition_point(|x| x.t <= t).clamp(1, s.len()) - 1;
        let dt = (t - s[i].t).clamp(0.0, 1.0);
        let next = s.get(i + 1).unwrap_or(&s[i]);
        let f = if next.t > s[i].t { dt / (next.t - s[i].t) } else { 0.0 };
        std::array::from_fn(|k| {
            let (a, b) = (s[i].wheel[k] as f32 / 16.0, next.wheel[k] as f32 / 16.0);
            w[i][k] as f32 / PHASE as f32 * std::f32::consts::TAU + (a + (b - a) * f * 0.5) * dt
        })
    }

    pub fn at(&self, car: &vcr::CarTrack, t: f32) -> f32 {
        let Some(odo) = self.0.get(&car.id) else {
            return 0.0;
        };
        let s = &car.samples;
        if s.is_empty() {
            return 0.0;
        }
        let i = s.partition_point(|x| x.t <= t);
        if i == 0 {
            return odo[0];
        }
        if i >= s.len() {
            return odo[s.len() - 1];
        }
        let (a, b) = (&s[i - 1], &s[i]);
        let f = if b.t > a.t {
            ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        odo[i - 1] + (odo[i] - odo[i - 1]) * f
    }
}

const BLUR_SPEED: f32 = 18.0; // m/s

/// Find the named parts once a model's scene has spawned under a car.
pub fn rig_models(
    mut commands: Commands,
    cars: Query<(Entity, &Transform, Option<&Susp>), (With<HasModel>, Without<Rig>)>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    parents: Query<&ChildOf>,
    mesh3d: Query<&Mesh3d>,
    meshes: Res<Assets<Mesh>>,
    extras: Query<&bevy::gltf::GltfExtras>,
    mut waited: Local<HashMap<Entity, u32>>,
) {
    for (car, car_tf, susp) in &cars {
        // wait until every mesh of the car has loaded: rigging a half-loaded
        // car missed most wheel parts and the steering wheel
        let pending = children
            .iter_descendants(car)
            .filter_map(|d| mesh3d.get(d).ok())
            .any(|m| meshes.get(&m.0).is_none());
        // (give up waiting after ~10 s so a mesh that never loads can't stop it)
        let w = waited.entry(car).or_default();
        *w += 1;
        if pending && *w < 600 {
            continue;
        }
        let mut rig = Rig { susp: susp.copied().unwrap_or_default(), ..default() };
        // Pass 1: classify nodes by name. Sim-style exports use WHEEL_LF etc;
        // other exports use "Tyre LF", "3DWheel Front L", "Rim Part72" ...
        let mut cands: Vec<(Entity, String, Option<Part>, Option<bool>)> = Vec::new();
        // game-car wheel parts: origin already on the tyre centre
        let mut tagged: std::collections::HashSet<Entity> = default();
        for e in children.iter_descendants(car) {
            let Ok(name) = names.get(e) else { continue };
            let raw = name.as_str().to_string();
            let n = raw.to_uppercase();
            // Extracted LMU cars tag their wheel parts:
            // {"lmu_wheel": "LF", "lmu_rim_variant": "sharp"|"blur", "lmu_default_visible": bool}
            if let Some(x) = extras
                .get(e)
                .ok()
                .and_then(|x| serde_json::from_str::<serde_json::Value>(&x.value).ok())
            {
                if let Some(inst) = x.get("lmu_instance").and_then(|v| v.as_str()) {
                    let slot = inst.rsplit('/').next().unwrap_or("").to_uppercase();
                    match slot.as_str() {
                        "HELMET" => rig.helmet.push(e),
                        "COCKPIT" => rig.cockpit_in.push(e),
                        "COCKPIT_OUT" => rig.cockpit_out.push(e),
                        "DRIVER" if n.contains("DRIVER") => {
                            rig.driver.push(e);
                            rig.driver_names.push(raw.clone());
                        }
                        _ => {}
                    }
                }
                // steering wheel: lmu_instance ".../WHEEL" (the steering column slot)
                if x.get("lmu_instance").and_then(|v| v.as_str()).is_some_and(|s| s.ends_with("/WHEEL")) {
                    tagged.insert(e);
                    cands.push((e, raw, Some(Part::SteeringWheel), None));
                    continue;
                }
                if let Some(wheel) = x.get("lmu_wheel").and_then(|v| v.as_str()) {
                    // brake calipers stay put (they steer but don't spin): leave them
                    if n.contains("_CAL_") || n.contains("CALIPER") {
                        continue;
                    }
                    // spindles / uprights steer (front) but don't spin: spinning
                    // the Alpine's off-centre spindle made its wheels a mess
                    if n.contains("SPINDLE") || n.contains("UPRIGHT") {
                        if wheel.ends_with('F') {
                            tagged.insert(e);
                            cands.push((e, raw, Some(Part::Upright), Some(true)));
                        }
                        continue;
                    }
                    tagged.insert(e);
                    let variant = x.get("lmu_rim_variant").and_then(|v| v.as_str()).unwrap_or("");
                    match variant {
                        "blur" => {
                            // Extracted blur rims currently have no transparency
                            // (solid black disc): keep them hidden and always show
                            // the sharp rim. Set LMU_BLUR_RIMS=1 once that's fixed.
                            if std::env::var("LMU_BLUR_RIMS").is_ok() {
                                rig.blur_rims.push(e);
                                rig.blur_names.push(raw.clone());
                            } else {
                                commands.entity(e).insert(Visibility::Hidden);
                                continue;
                            }
                        }
                        "sharp" => {
                            rig.sharp_rims.push(e);
                            rig.sharp_names.push(raw.clone());
                        }
                        _ => {}
                    }
                    if x.get("lmu_default_visible").and_then(|v| v.as_bool()) == Some(false) {
                        commands.entity(e).insert(Visibility::Hidden);
                    }
                    // every tagged part (tyre, rims, disc) spins and steers as one wheel
                    cands.push((
                        e,
                        raw,
                        Some(Part::Wheel { front: false }),
                        Some(wheel.ends_with('F')),
                    ));
                    continue;
                }
            }
            if n.starts_with("RIM_BLUR_") {
                rig.blur_rims.push(e);
                rig.blur_names.push(raw.clone());
                continue;
            }
            if n.starts_with("RIM_") {
                rig.sharp_rims.push(e);
                rig.sharp_names.push(raw.clone());
            }
            let corner = corner_of(&n);
            let part = if n.starts_with("STEER_HR")
                || n.contains("STEERING WHEEL")
                || n.contains("STEERING_WHEEL")
            {
                if n.contains("DISPLAY") || n.contains("SCREEN") {
                    None
                } else {
                    Some(Part::SteeringWheel)
                }
            } else if n.starts_with("SUSP_") {
                Some(Part::Upright)
            } else if n == "WHEEL"
                || n == "STEERING"
                || (n.len() <= 10 && (n.ends_with("TIRE") || n.ends_with("SPINDLE"))
                    && ["LF", "RF", "LR", "RR"].iter().any(|c| n.starts_with(c)))
            {
                // Slot group nodes (LFTIRE, RRSPINDLE...): their children are
                // the tagged parts. Spinning the whole group about the average of
                // its meshes (decals, spindle included) made wheels wobble.
                // (the steering-column slot group too: matching it as a road
                // wheel hid the steering wheel)
                None
            } else if is_wheel_name(&n) {
                Some(Part::Wheel { front: false })
            } else {
                None
            };
            if part.is_some() {
                cands.push((e, raw, part, corner));
            }
        }
        // Skip nodes inside another matched wheel node (would spin twice).
        let matched: std::collections::HashSet<Entity> = cands.iter().map(|c| c.0).collect();
        for (e, raw, part, corner) in cands {
            let mut anc = parents.get(e).ok().map(|c| c.parent());
            let mut nested = false;
            while let Some(p) = anc {
                if p == car {
                    break;
                }
                if matched.contains(&p) {
                    nested = true;
                    break;
                }
                anc = parents.get(p).ok().map(|c| c.parent());
            }
            if nested {
                continue;
            }
            let Ok(base) = transforms.get(e) else {
                continue;
            };
            // Matrix from this node's parent space up to the car root.
            let mut up = Mat4::IDENTITY;
            let mut cur = parents.get(e).ok().map(|c| c.parent());
            while let Some(p) = cur {
                if p == car {
                    break;
                }
                if let Ok(tf) = transforms.get(p) {
                    up = tf.compute_matrix() * up;
                }
                cur = parents.get(p).ok().map(|c| c.parent());
            }
            let rel = Quat::from_mat4(&Mat4::from_quat(up.to_scale_rotation_translation().1))
                * base.rotation;
            // Pivot: average centre of the meshes under this node, in node space.
            let (mut sum, mut n) = (Vec3::ZERO, 0.0);
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            let mut axle_pts: Vec<Vec3> = Vec::new();
            for d in std::iter::once(e).chain(children.iter_descendants(e)) {
                let Some(aabb) = mesh3d
                    .get(d)
                    .ok()
                    .and_then(|m| meshes.get(&m.0))
                    .and_then(|m| m.compute_aabb())
                else {
                    continue;
                };
                let mut m = Mat4::IDENTITY;
                let mut c = d;
                while c != e {
                    if let Ok(tf) = transforms.get(c) {
                        m = tf.compute_matrix() * m;
                    }
                    match parents.get(c) {
                        Ok(pp) => c = pp.parent(),
                        Err(_) => break,
                    }
                }
                let ctr = m.transform_point3(Vec3::from(aabb.center));
                if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(ps)) = mesh3d
                    .get(d)
                    .ok()
                    .and_then(|mm| meshes.get(&mm.0))
                    .and_then(|mm| mm.attribute(Mesh::ATTRIBUTE_POSITION))
                {
                    let to_car = up * base.compute_matrix() * m;
                    let step = (ps.len() / 400).max(1);
                    axle_pts.extend(ps.iter().step_by(step).map(|p| to_car.transform_point3(Vec3::from_array(*p))));
                }
                sum += ctr;
                n += 1.0;
                let car_pt = (up * base.compute_matrix()).transform_point3(ctr);
                lo = lo.min(car_pt);
                hi = hi.max(car_pt);
            }
            if n == 0.0 {
                continue;
            }
            let pivot = if tagged.contains(&e) { Vec3::ZERO } else { sum / n };
            let car_pos = (up * base.compute_matrix()).transform_point3(pivot);
            let mut part = part.unwrap();
            if let Part::Wheel { .. } = part {
                // A node holding several wheels sits on the centre line / spans
                // the car: leave it alone.
                if car_pos.x.abs() < 0.3 || (hi.x - lo.x) > 1.2 || (hi.z - lo.z) > 1.5 {
                    continue;
                }
                let front = corner.unwrap_or(car_pos.z > 0.0);
                part = Part::Wheel { front };
            }
            if let Part::Upright = part {
                if !corner.unwrap_or(car_pos.z > 0.0) {
                    continue;
                }
            }
            if std::env::var("LMU_DEBUG_RIG").is_ok() {
                info!("rig part {raw} {part:?} pivot {pivot:?} car_pos {car_pos:?} axis {:?} pts {}", thin_axis(&axle_pts, Vec3::X), axle_pts.len());
            }
            rig.nodes.push(RigNode {
                entity: e,
                name: raw,
                part,
                base: *base,
                pivot,
                rel,
                car_pos,
                axis: match part {
                    Part::Wheel { .. } => thin_axis(&axle_pts, Vec3::X).unwrap_or(Vec3::X),
                    Part::SteeringWheel => thin_axis(&axle_pts, Vec3::Z).unwrap_or(Vec3::Z),
                    _ => Vec3::X,
                },
            });
        }
        let _ = car_tf;
        // One spin axis per wheel: the tyre's (a big symmetric ring). Small
        // parts like rim decals gave tilted axes of their own and wobbled.
        let refs: Vec<(Vec3, Vec3)> = rig
            .nodes
            .iter()
            .filter(|n| matches!(n.part, Part::Wheel { .. }))
            .filter(|n| {
                let u = n.name.to_uppercase();
                u.contains("TIRE") || u.contains("TYRE")
            })
            .map(|n| (n.car_pos, n.axis))
            .collect();
        for n in rig.nodes.iter_mut() {
            if let Part::Wheel { .. } = n.part {
                if let Some((_, ax)) = refs.iter().find(|(p, _)| p.distance(n.car_pos) < 0.15) {
                    n.axis = *ax;
                }
            }
        }
        // Scene not spawned yet: try again next frame.
        if rig.nodes.is_empty() {
            continue;
        }
        let wheels = rig.nodes.iter().filter(|n| matches!(n.part, Part::Wheel { .. })).count();
        let fronts = rig.nodes.iter().filter(|n| matches!(n.part, Part::Wheel { front: true })).count();
        info!("rigged car entity {car:?}: {wheels} wheel parts ({fronts} front), {} other", rig.nodes.len() - wheels);
        // Exterior parts some models hang under the detailed cockpit (the BMW
        // M4's rear wing is a child of COCKPIT): that cockpit is hidden outside
        // the onboard view, which hid the wing too. Move them up beside the
        // cockpit (same place in the car), so they always show with the car.
        if !rig.cockpit_out.is_empty() {
            for &ck in &rig.cockpit_in {
                let Some(up) = parents.get(ck).ok().map(|c| c.parent()) else { continue };
                let ext: Vec<Entity> = children
                    .iter_descendants(ck)
                    .filter(|d| {
                        names.get(*d).is_ok_and(|n| {
                            let u = n.as_str().to_uppercase();
                            ["WING", "SPOIL", "MIRROR", "SPLITTER", "DIFFUS", "CANARD"].iter().any(|k| u.contains(k))
                        })
                    })
                    .collect();
                for d in ext {
                    // skip one whose ancestor is already being moved (it goes with it)
                    let mut tf = transforms.get(d).copied().unwrap_or_default();
                    let mut p = parents.get(d).ok().map(|c| c.parent());
                    let mut nested = false;
                    while let Some(pp) = p {
                        if pp == ck {
                            break;
                        }
                        if names.get(pp).is_ok_and(|n| {
                            let u = n.as_str().to_uppercase();
                            ["WING", "SPOIL", "MIRROR", "SPLITTER", "DIFFUS", "CANARD"].iter().any(|k| u.contains(k))
                        }) {
                            nested = true;
                            break;
                        }
                        tf = transforms.get(pp).copied().unwrap_or_default().mul_transform(tf);
                        p = parents.get(pp).ok().map(|c| c.parent());
                    }
                    if nested || p != Some(ck) {
                        continue;
                    }
                    let tf = transforms.get(ck).copied().unwrap_or_default().mul_transform(tf);
                    if let Ok(n) = names.get(d) {
                        info!("car {car:?}: {} moved out of the cockpit node (exterior part)", n.as_str());
                    }
                    commands.entity(d).insert((ChildOf(up), tf));
                }
            }
        }
        commands.entity(car).insert(rig);
    }
}

/// Body pitch/roll from braking, acceleration and cornering, like a car on
/// its suspension (the replay only records the chassis pose on the road).
/// Returned as a car-space rotation to apply after the replay rotation.
pub fn body_tilt(car: &vcr::CarTrack, odo: &Odometers, t: f32) -> Quat {
    // The replay rotation already carries the body's pitch and roll (about
    // +-1 to 3 degrees from the game's physics); adding our own on top made
    // cars lean twice as much. Off unless asked for.
    if std::env::var("LMU_EXTRA_TILT").is_err() {
        return Quat::IDENTITY;
    }
    let h = 0.15;
    let (v0, _) = motion(car, odo, t - h);
    let (v1, _) = motion(car, odo, t + h);
    let (v, yaw_rate) = motion(car, odo, t);
    let a_long = (v1 - v0) / (2.0 * h);
    let a_lat = v * yaw_rate; // + = turning left
    let max = 2.0f32.to_radians();
    // braking (a_long < 0) dips the nose (+X rotation); turning left rolls
    // the body to the right (+Z rotation)
    let pitch = (-a_long * 0.12f32.to_radians()).clamp(-max, max);
    let roll = (a_lat * 0.09f32.to_radians()).clamp(-max, max);
    if !pitch.is_finite() || !roll.is_finite() {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll)
}

fn is_wheel_name(n: &str) -> bool {
    let n = n.replace(['_', '-', '.'], " ");
    if [
        "COVER", "ARCH", "FENDER", "WELL", "NUT", "BOLT", "VALVE", "GUN", "SPARE", "LOGO",
        "DISPLAY",
    ]
    .iter()
    .any(|k| n.contains(k))
    {
        return false;
    }
    n.starts_with("WHEEL ")
        || n.starts_with("DISC ")
        || n.starts_with("WHEEL_")
        || ["WHEEL", "TYRE", "TIRE", "RIM", "BRAKE DISC", "DISC "]
            .iter()
            .any(|k| n.contains(k))
            && !n.contains("STEERING")
}

/// Front (true) / rear (false) from tokens like LF, RR, FL, "FRONT LEFT".
fn corner_of(n: &str) -> Option<bool> {
    let t = n.replace(['_', '-', '.'], " ");
    let words: Vec<&str> = t.split_whitespace().collect();
    if t.contains("FRONT") {
        return Some(true);
    }
    if t.contains("REAR") || t.contains("BACK") {
        return Some(false);
    }
    for w in words {
        match w {
            "LF" | "RF" | "FL" | "FR" => return Some(true),
            "LR" | "RR" | "RL" => return Some(false),
            _ => {}
        }
    }
    None
}

/// Speed (m/s) and turn rate (rad/s, + = left) of a car around time `t`.
pub fn motion(car: &vcr::CarTrack, odo: &Odometers, t: f32) -> (f32, f32) {
    let h = 0.08;
    let (Some(a), Some(b)) = (car.state_at(t - h), car.state_at(t + h)) else {
        return (0.0, 0.0);
    };
    let v = (odo.at(car, t + h) - odo.at(car, t - h)) / (2.0 * h);
    let heading = |s: &vcr::Sample| {
        let f = rot_to_bevy(s.rot) * Vec3::Z;
        f.x.atan2(f.z)
    };
    let mut dyaw = heading(&b) - heading(&a);
    while dyaw > std::f32::consts::PI {
        dyaw -= std::f32::consts::TAU;
    }
    while dyaw < -std::f32::consts::PI {
        dyaw += std::f32::consts::TAU;
    }
    (v, dyaw / (2.0 * h))
}

/// Local transform of every rig node at time `t`, plus whether the rims
/// should show their motion-blurred version.
pub fn pose(rig: &Rig, car: &vcr::CarTrack, odo: &Odometers, t: f32) -> (Vec<Transform>, bool) {
    let (v, _) = motion(car, odo, t);
    let (hand, up) = car.state_at(t).map_or((0.0, [0.0; 4]), |s| (s.steer, wheels_up(&rig.susp, &s)));
    let turned = odo.wheels(car, t);
    let steer = -hand * rig.susp.lock[1].to_radians(); // + = left
    let tfs = rig
        .nodes
        .iter()
        .map(|n| {
            // Rotation wanted in car space (nose +Z, left +X, up +Y).
            let k = corner(n.car_pos);
            let roll = turned[k];
            let car_rot = match n.part {
                Part::Wheel { front: true } => {
                    Quat::from_rotation_y(steer) * Quat::from_axis_angle(n.axis, roll)
                }
                Part::Wheel { front: false } => Quat::from_axis_angle(n.axis, roll),
                Part::Upright => Quat::from_rotation_y(steer),
                Part::SteeringWheel => Quat::from_axis_angle(n.axis, hand * rig.susp.lock[0].to_radians()),
            };
            let local = n.rel.inverse() * car_rot * n.rel;
            // Suspension: every wheel's own travel, as the game recorded it.
            let mut lift = Vec3::ZERO;
            if !matches!(n.part, Part::SteeringWheel) {
                let parent = n.rel * n.base.rotation.inverse();
                lift = parent.inverse() * Vec3::new(0.0, up[k], 0.0);
            }
            let m = Mat4::from_translation(lift)
                * n.base.compute_matrix()
                * Mat4::from_translation(n.pivot)
                * Mat4::from_quat(local)
                * Mat4::from_translation(-n.pivot);
            Transform::from_matrix(m)
        })
        .collect();
    (tfs, v.abs() > BLUR_SPEED)
}

/// Pose every rigged part for the current replay time.
pub fn animate(
    rigs: &Query<(&crate::CarVis, &Rig)>,
    tfs: &mut Query<&mut Transform, Without<crate::CarVis>>,
    vis: &mut Query<&mut Visibility, Without<crate::CarVis>>,
    replay: &vcr::Replay,
    odo: &Odometers,
    t: f32,
) {
    for (cv, rig) in rigs.iter() {
        let Some(car) = replay.cars.get(&cv.0) else {
            continue;
        };
        let (poses, fast) = pose(rig, car, odo, t);
        for (n, p) in rig.nodes.iter().zip(poses) {
            if let Ok(mut tf) = tfs.get_mut(n.entity) {
                *tf = p;
            }
        }
        // no blur rims to swap in: keep the sharp ones
        let fast = fast && !rig.blur_rims.is_empty();
        for (list, show) in [(&rig.sharp_rims, !fast), (&rig.blur_rims, fast)] {
            for e in list {
                if let Ok(mut vv) = vis.get_mut(*e) {
                    *vv = if show {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    };
                }
            }
        }
    }
}

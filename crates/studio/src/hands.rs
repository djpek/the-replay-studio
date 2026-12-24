//! The driver's hands follow the steering wheel.
//!
//! The game animates the arms with a skinned biped (STEER.ANM), but the
//! extracted driver is a single static mesh. So the arms are bent by hand:
//! every vertex gets a weight from where it sits relative to the steering
//! wheel (1 on the rim, fading out along the forearms, 0 for the body and
//! legs) and turns with the wheel by that share of its angle.

use bevy::prelude::*;
use bevy::render::mesh::VertexAttributeValues;
use std::collections::HashMap;

use crate::anim::{self, Part, Rig};

/// The same rules in Blender (tools/render_blender.py: driver_hand_weights).
pub fn hand_weight(p: Vec3, hub: Vec3, axis: Vec3, rim: f32) -> f32 {
    let d = p - hub;
    // along the column: + towards the nose, - towards the driver
    let along = d.dot(axis);
    let radial = (d - axis * along).length();
    if along > 0.10 || along < -0.55 {
        return 0.0;
    }
    // full weight at the rim, fading out towards the elbows
    let back = (-along - 0.06).max(0.0);
    // hands and most of the forearm turn rigidly; the bend is near the elbow
    let w_along = 1.0 - smooth(0.12, 0.40, back);
    // the arms spread out as they go back; legs / torso are further out
    let lim = rim + 0.07 + 0.45 * back;
    let w_rad = 1.0 - smooth(lim - 0.05, lim + 0.06, radial);
    (w_along * w_rad).clamp(0.0, 1.0)
}

/// Arm model: the hands hold the rim at ~9 and 3 and turn with the wheel; the
/// forearms swing from a fixed elbow to keep reaching the wrist (they don't
/// roll with the wheel), so the bend happens at the wrist like a real driver.
/// Per vertex: (hand share, forearm share, side +1 left / -1 right).
pub fn arm_weights(p: Vec3, hub: Vec3, axis: Vec3, rim: f32) -> (f32, f32, f32) {
    let total = hand_weight(p, hub, axis, rim);
    let d = p - hub;
    if total <= 0.001 {
        // outside the hand / forearm zone: only the elbow field can move it
        return (0.0, 0.0, if d.dot(lateral(axis)) >= 0.0 { 1.0 } else { -1.0 });
    }
    let along = d.dot(axis);
    let back = (-along).max(0.0);
    // gloves sit within ~7 cm behind the rim; the wrist bend is 6-12 cm back
    let hand = 1.0 - smooth(0.06, 0.12, back);
    let lat = lateral(axis);
    let x = d.dot(lat);
    let side = if x >= 0.0 { 1.0 } else { -1.0 };
    // near the column's centre line a vertex can't tell which arm it's on:
    // leave it still rather than tear it across
    let total = total * smooth(0.03, 0.09, x.abs());
    (total * hand, total * (1.0 - hand), side)
}

/// Car-left direction across the column.
pub fn lateral(axis: Vec3) -> Vec3 {
    let l = Vec3::Y.cross(axis);
    if l.length_squared() < 1e-6 { Vec3::X } else { l.normalize() }
}

/// Rest wrist and elbow for one side (car space).
pub fn wrist_elbow(hub: Vec3, axis: Vec3, rim: f32, side: f32) -> (Vec3, Vec3) {
    let lat = lateral(axis) * side;
    let up = axis.cross(lateral(axis)).normalize_or(Vec3::Y);
    let wrist = hub + lat * rim - axis * 0.05;
    let elbow = wrist - axis * 0.30 + lat * 0.10 - up * 0.10;
    (wrist, elbow)
}

/// Where a rest point moves with the wheel at `angle`.
pub fn arm_deform(p: Vec3, w: (f32, f32, f32), hub: Vec3, axis: Vec3, rim: f32, angle: f32) -> Vec3 {
    let (wh, wf, side) = w;
    if side == 0.0 {
        return p;
    }
    // past ~100 degrees drivers let the rim slide through their hands
    let turn = Quat::from_axis_angle(axis, angle.clamp(-1.75, 1.75));
    let hand_p = hub + turn * (p - hub);
    let (w0, e) = wrist_elbow(hub, axis, rim, side);
    let w1 = hub + turn * (w0 - hub);
    // the elbow isn't fixed: it follows the hand part of the way and flares
    // out as the hand climbs the rim (the shoulder does the rest)
    let up = axis.cross(lateral(axis)).normalize_or(Vec3::Y);
    let disp = w1 - w0;
    let e1 = e + disp * 0.72 + lateral(axis) * side * disp.dot(up).max(0.0) * 0.25 - axis * disp.dot(up).max(0.0) * 0.15;
    let aim = Quat::from_rotation_arc((w0 - e).normalize_or(axis), (w1 - e1).normalize_or(axis));
    let stretch = (w1 - e1).length() / (w0 - e).length().max(1e-3);
    let rel = p - e;
    // forearm: aimed from the elbow, stretched a touch so it stays on the wrist
    let t = (rel.dot((w0 - e).normalize_or(axis)) / (w0 - e).length().max(1e-3)).clamp(0.0, 1.0);
    // the forearm swings rigidly from the elbow; at the elbow itself it stays put
    let fore_p = e1 + aim * rel * (1.0 + (stretch - 1.0) * t).clamp(0.85, 1.2);
    let wf = wf * smooth(0.08, 0.45, t);
    let total = wh + wf;
    // elbow and lower upper arm ride along with the moving elbow (outboard
    // of the torso only, so the ribs stay put)
    let near_elbow = 1.0 - smooth(0.06, 0.24, (p - e).length());
    let outboard = smooth(rim * 0.55, rim * 0.85, (p - hub).dot(lateral(axis)) * side);
    let elbow_shift = (e1 - e) * near_elbow * outboard * (1.0 - total.min(1.0));
    if total <= 0.001 {
        return p + elbow_shift;
    }
    let mixed = fore_p.lerp(hand_p, wh / total);
    p.lerp(mixed, total.min(1.0)) + elbow_shift
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Per driver primitive: its own mesh copy, rest positions/normals in car
/// space, weights.
struct Deform {
    mesh: Handle<Mesh>,
    to_car: Mat4,
    rest: Vec<Vec3>,
    rest_n: Vec<Vec3>,
    w: Vec<(f32, f32, f32)>,
    hub: Vec3,
    axis: Vec3,
    last: f32,
}

#[derive(Default)]
pub struct HandState {
    map: HashMap<Entity, Option<Deform>>,
}

/// Bend the arms of cars near the camera (within ~40 m: it's CPU work).
#[allow(clippy::too_many_arguments)]
pub fn animate_hands(
    mut state: Local<HandState>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    rigs: Query<(Entity, &crate::CarVis, &Rig, &GlobalTransform)>,
    children: Query<&Children>,
    mut prims: Query<(&mut Mesh3d, &GlobalTransform)>,
    mut meshes: ResMut<Assets<Mesh>>,
    cam: Query<&GlobalTransform, With<crate::MainCam>>,
) {
    if std::env::var("LMU_NO_HANDS").is_ok() {
        return;
    }
    let Some(l) = loaded else {
        state.map.clear();
        return;
    };
    let Ok(cam) = cam.single() else { return };
    // forget entities that are gone (respawned cars)
    state.map.retain(|e, _| prims.contains(*e));
    for (car_e, cv, rig, car_gt) in &rigs {
        if rig.driver.is_empty() || car_gt.translation().distance(cam.translation()) > 40.0 {
            continue;
        }
        let Some(wheel) = rig.nodes.iter().find(|n| matches!(n.part, Part::SteeringWheel)) else {
            continue;
        };
        let Some(track) = l.replay.cars.get(&cv.0) else { continue };
        let angle = anim::steer_wheel_angle(&rig.susp, track, playback.t);
        let car_inv = car_gt.affine().inverse();
        for d in &rig.driver {
            let mut list = vec![*d];
            list.extend(children.iter_descendants(*d));
            for e in list {
                let Ok((mut m3d, gt)) = prims.get_mut(e) else { continue };
                let entry = state.map.entry(e).or_insert_with(|| {
                    let mesh = meshes.get(&m3d.0)?.clone();
                    let to_car = Mat4::from(car_inv) * gt.compute_matrix();
                    let pos: Vec<Vec3> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
                        VertexAttributeValues::Float32x3(v) => {
                            v.iter().map(|p| to_car.transform_point3(Vec3::from_array(*p))).collect()
                        }
                        _ => return None,
                    };
                    let nrm: Vec<Vec3> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
                        Some(VertexAttributeValues::Float32x3(v)) => v
                            .iter()
                            .map(|n| to_car.transform_vector3(Vec3::from_array(*n)).normalize_or_zero())
                            .collect(),
                        _ => vec![Vec3::Y; pos.len()],
                    };
                    let hub = wheel.car_pos;
                    let axis = wheel.axis.normalize_or(Vec3::Z);
                    let w: Vec<(f32, f32, f32)> = pos.iter().map(|p| arm_weights(*p, hub, axis, 0.16)).collect();
                    let moving = w.iter().filter(|x| x.0 + x.1 > 0.01).count();
                    // (the elbow field also moves a few vertices outside this count)
                    info!("hands: car {car_e:?} {moving}/{} driver vertices follow the wheel", pos.len());
                    if moving == 0 {
                        return None;
                    }
                    let h = meshes.add(mesh);
                    m3d.0 = h.clone();
                    Some(Deform { mesh: h, to_car, rest: pos, rest_n: nrm, w, hub, axis, last: f32::NAN })
                });
                let Some(df) = entry else { continue };
                if (df.last - angle).abs() < 1e-4 {
                    continue;
                }
                df.last = angle;
                let from_car = df.to_car.inverse();
                let Some(mesh) = meshes.get_mut(&df.mesh) else { continue };
                let mut p_out = Vec::with_capacity(df.rest.len());
                let mut n_out = Vec::with_capacity(df.rest.len());
                for i in 0..df.rest.len() {
                    let w = df.w[i];
                    let (p, n) = if w.2 != 0.0 {
                        let p = arm_deform(df.rest[i], w, df.hub, df.axis, 0.16, angle);
                        // normals: turn with the wheel by the hand share (close enough)
                        let q = Quat::from_axis_angle(df.axis, angle * w.0);
                        (p, q * df.rest_n[i])
                    } else {
                        (df.rest[i], df.rest_n[i])
                    };
                    p_out.push(from_car.transform_point3(p).to_array());
                    n_out.push(from_car.transform_vector3(n).normalize_or_zero().to_array());
                }
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, p_out);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n_out);
            }
        }
    }
}

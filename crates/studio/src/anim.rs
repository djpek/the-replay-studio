//! Moving parts on real car models: wheels roll with distance travelled, front
//! wheels and the steering wheel turn with the car's turn rate, and rims swap
//! to their motion-blurred version at speed.
//!
//! Works with models that split parts into named nodes the way sim cars do:
//! `WHEEL_LF..`, `DISC_LF..`, `SUSP_LF..`, `RIM_LF..`, `RIM_BLUR_LF..`, `STEER_HR..`.
//! Everything is computed from replay time, so scrubbing backwards stays consistent.

use bevy::prelude::*;
use std::collections::HashMap;

use crate::track::{rot_to_bevy, to_bevy};

/// Marks a car drawn with a real model (rig gets set up once the scene spawns).
#[derive(Component)]
pub struct HasModel;

#[derive(Clone, Copy)]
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
    pub part: Part,
    pub base: Transform,
    /// Node rotation relative to the car root, to turn car-space rotations into local ones.
    pub rel: Quat,
}

#[derive(Component, Default)]
pub struct Rig {
    pub nodes: Vec<RigNode>,
    pub sharp_rims: Vec<Entity>,
    pub blur_rims: Vec<Entity>,
}

/// Distance driven by each car at each sample (metres), for wheel rotation.
#[derive(Default)]
pub struct Odometers(pub HashMap<u8, Vec<f32>>);

impl Odometers {
    pub fn build(replay: &vcr::Replay) -> Self {
        let mut map = HashMap::new();
        for (id, car) in &replay.cars {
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
            map.insert(*id, odo);
        }
        Self(map)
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

const WHEEL_RADIUS: f32 = 0.36;
const WHEELBASE: f32 = 3.1;
const STEER_RATIO: f32 = 9.0;
const BLUR_SPEED: f32 = 18.0; // m/s

/// Find the named parts once a model's scene has spawned under a car.
pub fn rig_models(
    mut commands: Commands,
    cars: Query<(Entity, &Transform), (With<HasModel>, Without<Rig>)>,
    children: Query<&Children>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    parents: Query<&ChildOf>,
) {
    for (car, car_tf) in &cars {
        let mut rig = Rig::default();
        for e in children.iter_descendants(car) {
            let Ok(name) = names.get(e) else { continue };
            let n = name.as_str().to_uppercase();
            let front = n.contains("_LF") || n.contains("_RF");
            let part = if n.starts_with("WHEEL_") || n.starts_with("DISC_") {
                Some(Part::Wheel { front })
            } else if n.starts_with("SUSP_") {
                front.then_some(Part::Upright)
            } else if n.starts_with("STEER_HR") {
                Some(Part::SteeringWheel)
            } else {
                None
            };
            if n.starts_with("RIM_BLUR_") {
                rig.blur_rims.push(e);
            } else if n.starts_with("RIM_") {
                rig.sharp_rims.push(e);
            }
            let Some(part) = part else { continue };
            let Ok(base) = transforms.get(e) else {
                continue;
            };
            // Rotation of this node relative to the car root.
            let mut rel = Quat::IDENTITY;
            let mut cur = parents.get(e).ok().map(|c| c.parent());
            while let Some(p) = cur {
                if p == car {
                    break;
                }
                if let Ok(tf) = transforms.get(p) {
                    rel = tf.rotation * rel;
                }
                cur = parents.get(p).ok().map(|c| c.parent());
            }
            rel *= base.rotation;
            let _ = car_tf;
            rig.nodes.push(RigNode {
                entity: e,
                part,
                base: *base,
                rel,
            });
        }
        // Scene not spawned yet: try again next frame.
        if rig.nodes.is_empty() {
            continue;
        }
        commands.entity(car).insert(rig);
    }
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
        let (v, yaw_rate) = motion(car, odo, t);
        let roll = odo.at(car, t) / WHEEL_RADIUS;
        let steer = if v.abs() > 2.0 {
            (WHEELBASE * yaw_rate / v).atan().clamp(-0.45, 0.45)
        } else {
            0.0
        };

        for n in &rig.nodes {
            // Rotation wanted in car space (nose +Z, left +X, up +Y).
            let car_rot = match n.part {
                Part::Wheel { front: true } => {
                    Quat::from_rotation_y(steer) * Quat::from_rotation_x(roll)
                }
                Part::Wheel { front: false } => Quat::from_rotation_x(roll),
                Part::Upright => Quat::from_rotation_y(steer),
                Part::SteeringWheel => Quat::from_rotation_z(-steer * STEER_RATIO),
            };
            if let Ok(mut tf) = tfs.get_mut(n.entity) {
                let local = n.rel.inverse() * car_rot * n.rel;
                tf.rotation = n.base.rotation * local;
            }
        }
        let fast = v.abs() > BLUR_SPEED;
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

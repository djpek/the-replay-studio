//! The driver's head moves: the helmet leans against the g-forces and turns
//! to look into corners (same physics as the onboard camera, cams::head_pose).
//! The helmet is its own object; it turns about a neck pivot under its centre.

use bevy::math::Affine3A;
use bevy::prelude::*;
use bevy::render::primitives::Aabb;
use std::collections::HashMap;

use crate::anim::Rig;

/// how far the visible head turns into corners, vs the camera's look setting
pub const LOOK: f32 = 1.0;

struct Helmet {
    rest: Transform,
    /// neck pivot, car space
    pivot: Vec3,
}

#[derive(Default)]
pub struct HeadState {
    map: HashMap<Entity, Option<Helmet>>,
}

/// Neck pivot of a helmet in car space: below the centre of its meshes.
fn pivot(h: Entity, car_inv: &Affine3A, children: &Query<&Children>, boxes: &Query<(&Aabb, &GlobalTransform)>) -> Option<Vec3> {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    let mut list = vec![h];
    list.extend(children.iter_descendants(h));
    for e in list {
        let Ok((bb, gt)) = boxes.get(e) else { continue };
        let m = *car_inv * gt.affine();
        let (c, he) = (Vec3::from(bb.center), Vec3::from(bb.half_extents));
        for i in 0..8 {
            let s = Vec3::new(
                if i & 1 == 0 { -1.0 } else { 1.0 },
                if i & 2 == 0 { -1.0 } else { 1.0 },
                if i & 4 == 0 { -1.0 } else { 1.0 },
            );
            let p = m.transform_point3(c + he * s);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    (lo.x <= hi.x).then(|| {
        let c = (lo + hi) * 0.5;
        // neck: ~28 cm under the top of the helmet (the object can reach
        // further down: visor strap, HANS) and a little behind its centre
        Vec3::new(c.x, (hi.y - 0.28).max(lo.y), c.z - 0.03)
    })
}

#[allow(clippy::too_many_arguments)]
pub fn animate_heads(
    mut state: Local<HeadState>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    rigs: Query<(&crate::CarVis, &Rig, &GlobalTransform)>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    boxes: Query<(&Aabb, &GlobalTransform)>,
    globals: Query<&GlobalTransform>,
    mut tfs: Query<&mut Transform>,
    cam: Query<&GlobalTransform, With<crate::MainCam>>,
) {
    if std::env::var("LMU_NO_HEAD").is_ok() {
        return;
    }
    let Some(l) = loaded else {
        state.map.clear();
        return;
    };
    let Ok(cam) = cam.single() else { return };
    state.map.retain(|e, _| tfs.contains(*e));
    for (cv, rig, car_gt) in &rigs {
        if rig.helmet.is_empty() || car_gt.translation().distance(cam.translation()) > 80.0 {
            continue;
        }
        let car_inv = car_gt.affine().inverse();
        let (off, rot) = crate::cams::head_pose(&l.replay, cv.0, playback.t, 1.0, LOOK, Some(cv.0));
        let m_car = Affine3A::from_translation(off) * head_about(rot, Vec3::ZERO);
        for &h in &rig.helmet {
            let Ok(tf) = tfs.get(h) else { continue };
            let entry = state.map.entry(h).or_insert_with(|| {
                pivot(h, &car_inv, &children, &boxes).map(|p| Helmet { rest: *tf, pivot: p })
            });
            let Some(hm) = entry else { continue };
            // parent's pose in car space (constant: it rides on the car)
            let Ok(parent) = parents.get(h) else { continue };
            let Ok(pg) = globals.get(parent.parent()) else { continue };
            let a = car_inv * pg.affine();
            let m = Affine3A::from_translation(hm.pivot) * m_car * Affine3A::from_translation(-hm.pivot);
            let local = a.inverse() * m * a * hm.rest.compute_affine();
            let (s, r, t) = local.to_scale_rotation_translation();
            if std::env::var("LMU_HEAD_DEBUG").is_ok() {
                let (ax, ang) = rot.to_axis_angle();
                info!("head car {} pivot {:.2?} off {:.3?} turn {:.1}deg about {:.2?} rest {:.2?} -> {:.2?}", cv.0, hm.pivot, off, ang.to_degrees(), ax, hm.rest.translation, t);
            }
            if let Ok(mut tf) = tfs.get_mut(h) {
                *tf = Transform { translation: t, rotation: r, scale: s };
            }
        }
    }
}

fn head_about(rot: Quat, p: Vec3) -> Affine3A {
    Affine3A::from_translation(p) * Affine3A::from_quat(rot) * Affine3A::from_translation(-p)
}

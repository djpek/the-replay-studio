//! Mirrors and the rear-view screen of the car the camera rides in. LMU
//! renders one wide (~10:1, ~120 deg) rear view from the driver's eye with the
//! own car left out, and every MIRROR surface samples its strip of it (centre
//! screen u 0.43-0.58, side mirrors 0.36-0.46 / 0.54-0.64). Same here: a
//! second camera renders into a texture that the MIRROR materials show.
//! (tools/render_blender.py: render_mirrors does it for renders.)

use bevy::asset::RenderAssetUsages;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::gltf::GltfMaterialName;
use bevy::math::Affine2;
use bevy::prelude::*;
use bevy::render::camera::RenderTarget;
use bevy::render::primitives::Aabb;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};

use crate::anim::{Part, Rig};

const W: u32 = 1024;
const H: u32 = 102;

#[derive(Resource, Default)]
pub struct Mirrors {
    image: Handle<Image>,
    material: Handle<StandardMaterial>,
    cam: Option<Entity>,
    /// the car whose mirrors show the feed, and its eye / near clip (car space)
    car: Option<u8>,
    eye: Vec3,
    near: f32,
    applied: bool,
    tried: f32,
}

#[derive(Component)]
pub struct MirrorCam;

pub fn setup_mirrors(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    let mut img = Image::new_fill(
        Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    img.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    let image = images.add(img);
    let material = mats.add(StandardMaterial {
        base_color_texture: Some(image.clone()),
        unlit: true,
        double_sided: true,
        cull_mode: None,
        // a mirror image: u flipped
        uv_transform: Affine2::from_scale_angle_translation(Vec2::new(-1.0, 1.0), 0.0, Vec2::new(1.0, 0.0)),
        ..default()
    });
    let cam = commands
        .spawn((
            Camera3d::default(),
            Camera {
                target: RenderTarget::Image(image.clone().into()),
                order: -1,
                is_active: false,
                ..default()
            },
            Projection::Perspective(PerspectiveProjection {
                // 120 deg across a 10:1 frame
                fov: 2.0 * ((60f32).to_radians().tan() / (W as f32 / H as f32)).atan(),
                aspect_ratio: W as f32 / H as f32,
                near: 2.0,
                far: 3000.0,
            }),
            // the main camera tonemaps what the mirror shows
            Tonemapping::None,
            Transform::default(),
            MirrorCam,
        ))
        .id();
    commands.insert_resource(Mirrors { image, material, cam: Some(cam), ..default() });
}

fn is_mirror(name: &str) -> bool {
    let n = name.split('.').next().unwrap_or(name).to_uppercase();
    n == "MIRROR"
}

#[allow(clippy::too_many_arguments)]
pub fn update_mirrors(
    mut commands: Commands,
    mut mir: ResMut<Mirrors>,
    state: Res<crate::CamState>,
    time: Res<Time>,
    cars: Query<(Entity, &crate::CarVis, &Rig, &GlobalTransform)>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    named: Query<&GltfMaterialName>,
    boxes: Query<(&Aabb, &GlobalTransform)>,
    mut cams: Query<(&mut Camera, &mut Transform, &mut Projection), With<MirrorCam>>,
) {
    if std::env::var("LMU_NO_MIRRORS").is_ok() {
        return;
    }
    let Some(cam_e) = mir.cam else { return };
    let want = (state.mode == crate::CamMode::Onboard).then_some(state.car).flatten();
    if want != mir.car {
        mir.car = want;
        mir.applied = false;
        mir.tried = -10.0;
    }
    let Ok((mut camera, mut tf, mut proj)) = cams.get_mut(cam_e) else { return };
    let Some(id) = want else {
        camera.is_active = false;
        return;
    };
    let Some((root, _, rig, car_gt)) = cars.iter().find(|(_, c, _, _)| c.0 == id) else {
        camera.is_active = false;
        return;
    };
    // find the mirror surfaces (models stream in: retry now and then)
    let now = time.elapsed_secs();
    if !mir.applied && now - mir.tried > 1.0 {
        mir.tried = now;
        let car_inv = car_gt.affine().inverse();
        let mut n = 0;
        let mut min_z = f32::MAX;
        for e in children.iter_descendants(root) {
            if let Ok((bb, gt)) = boxes.get(e) {
                let m = car_inv * gt.affine();
                let (c, he) = (Vec3::from(bb.center), Vec3::from(bb.half_extents));
                for i in 0..8 {
                    let s = Vec3::new(
                        if i & 1 == 0 { -1.0 } else { 1.0 },
                        if i & 2 == 0 { -1.0 } else { 1.0 },
                        if i & 4 == 0 { -1.0 } else { 1.0 },
                    );
                    min_z = min_z.min(m.transform_point3(c + he * s).z);
                }
            }
            let Ok(name) = named.get(e) else { continue };
            if !is_mirror(&name.0) {
                continue;
            }
            commands.entity(e).insert(MeshMaterial3d(mir.material.clone()));
            n += 1;
            // the dirt layer on the same faces would cover the picture
            if let Ok(p) = parents.get(e) {
                if let Ok(sib) = children.get(p.parent()) {
                    for s in sib.iter() {
                        if named.get(s).is_ok_and(|nm| nm.0.to_uppercase().contains("DIRT")) {
                            commands.entity(s).insert(Visibility::Hidden);
                        }
                    }
                }
            }
        }
        // screen overlays without their texture are opaque slabs over the screen
        for e in children.iter_descendants(root) {
            if named.get(e).is_ok_and(|nm| {
                let u = nm.0.to_uppercase();
                u.contains("MIRROR_OVERLAY") || u.contains("MIRROROVERLAY")
            }) {
                commands.entity(e).insert(Visibility::Hidden);
            }
        }
        if n > 0 {
            let hub = rig
                .nodes
                .iter()
                .find(|nd| matches!(nd.part, Part::SteeringWheel))
                .map(|nd| nd.car_pos)
                .unwrap_or(Vec3::new(0.3, 0.55, 0.4));
            // the driver's eye, behind and above the wheel hub
            mir.eye = hub + Vec3::new(0.0, 0.22, -0.55);
            // the own car is clipped away: start just past its tail
            mir.near = if min_z < f32::MAX { (mir.eye.z - min_z + 0.08).max(0.5) } else { 2.4 };
            mir.applied = true;
            info!("mirrors: car {id}: {n} mirror surface(s), near clip {:.2} m", mir.near);
        }
    }
    if !mir.applied {
        camera.is_active = false;
        return;
    }
    camera.is_active = true;
    if let Projection::Perspective(p) = proj.as_mut() {
        p.near = mir.near;
    }
    // Bevy cameras look down -Z and the car's nose is +Z: car orientation looks back
    let car_tf = car_gt.compute_transform();
    tf.translation = car_tf.transform_point(mir.eye);
    tf.rotation = car_tf.rotation;
}

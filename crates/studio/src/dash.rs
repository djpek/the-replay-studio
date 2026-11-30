//! Live dash on the steering wheel screen of the car you're riding onboard:
//! shift lights from RPM, speed in big 7-segment digits, throttle / brake bars.
//! The game draws its dashes at runtime, so the models only carry a blank
//! screen; this puts our own display on it.

use crate::anim::{Part, Rig};
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

const W: usize = 256;
const H: usize = 128;

#[derive(Resource, Default)]
pub struct DashState {
    car: Option<u8>,
    quad: Option<Entity>,
    image: Option<Handle<Image>>,
    last: f32,
}

/// 7-segment layout: a b c d e f g
const SEG: [u8; 10] = [
    0b1111110, 0b0110000, 0b1101101, 0b1111001, 0b0110011, 0b1011011, 0b1011111, 0b1110000, 0b1111111, 0b1111011,
];

fn rect(px: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, c: [u8; 4]) {
    for y in y0..(y0 + h).min(H) {
        for x in x0..(x0 + w).min(W) {
            let i = (y * W + x) * 4;
            px[i..i + 4].copy_from_slice(&c);
        }
    }
}

fn digit(px: &mut [u8], x: usize, y: usize, s: usize, d: u8, c: [u8; 4]) {
    let m = SEG[d as usize % 10];
    let t = (s / 5).max(2);
    let on = |bit: u8| m & (1 << (6 - bit)) != 0;
    if on(0) { rect(px, x + t, y, s, t, c); } // a
    if on(1) { rect(px, x + s + t, y + t, t, s, c); } // b
    if on(2) { rect(px, x + s + t, y + s + 2 * t, t, s, c); } // c
    if on(3) { rect(px, x + t, y + 2 * s + 2 * t, s, t, c); } // d
    if on(4) { rect(px, x, y + s + 2 * t, t, s, c); } // e
    if on(5) { rect(px, x, y + t, t, s, c); } // f
    if on(6) { rect(px, x + t, y + s + t, s, t, c); } // g
}

fn draw(px: &mut [u8], rpm_frac: f32, speed_kmh: f32, thr: f32, brk: f32) {
    rect(px, 0, 0, W, H, [6, 8, 12, 255]);
    // shift lights: 12 LEDs, green -> yellow -> red, all blue at the limit
    let lit = (rpm_frac.clamp(0.0, 1.0) * 12.0).round() as usize;
    for i in 0..12 {
        let c = if rpm_frac > 0.97 {
            [40, 120, 255, 255]
        } else if i < lit {
            if i < 5 { [40, 220, 60, 255] } else if i < 9 { [255, 200, 30, 255] } else { [255, 40, 40, 255] }
        } else {
            [30, 32, 38, 255]
        };
        rect(px, 10 + i * 20, 6, 15, 10, c);
    }
    // speed, 3 digits
    let v = speed_kmh.round().clamp(0.0, 999.0) as u32;
    let s = 20;
    let digits = [v / 100, (v / 10) % 10, v % 10];
    for (k, d) in digits.iter().enumerate() {
        if k == 0 && v < 100 || k == 1 && v < 10 {
            continue;
        }
        digit(px, 70 + k * 40, 28, s, *d as u8, [235, 240, 245, 255]);
    }
    // km/h tick
    rect(px, 196, 82, 30, 3, [120, 130, 140, 255]);
    // throttle (green) / brake (red) bars
    rect(px, 10, 106, 236, 7, [25, 28, 34, 255]);
    rect(px, 10, 106, (236.0 * thr.clamp(0.0, 1.0)) as usize, 7, [40, 210, 80, 255]);
    rect(px, 10, 116, 236, 7, [25, 28, 34, 255]);
    rect(px, 10, 116, (236.0 * brk.clamp(0.0, 1.0)) as usize, 7, [235, 50, 50, 255]);
}

#[allow(clippy::too_many_arguments)]
pub fn dash_system(
    mut commands: Commands,
    mut st: ResMut<DashState>,
    cam: Res<crate::CamState>,
    playback: Res<crate::Playback>,
    loaded: Option<Res<crate::Loaded>>,
    rigs: Query<(&crate::CarVis, &Rig)>,
    children: Query<&Children>,
    mesh3d: Query<&Mesh3d>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    time: Res<Time>,
    hud: Res<crate::dash_hud::Hud>,
) {
    let want = (cam.mode == crate::CamMode::Onboard).then_some(cam.car).flatten();
    if want != st.car {
        st.quad = None;
        st.car = want;
    }
    let (Some(car), Some(l)) = (want, loaded) else { return };
    if hud.car_keys.contains_key(&car) {
        return; // dash_hud draws this car's real screens
    }
    let image = st
        .image
        .get_or_insert_with(|| {
            images.add(Image::new_fill(
                Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: 1 },
                TextureDimension::D2,
                &[0, 0, 0, 255],
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            ))
        })
        .clone();
    if st.quad.is_none() {
        // The steering wheel screen: the game renders its dash into the wheel's
        // HUD / DATA / DISPLAY mesh at runtime, so in the model it's blank (a
        // flat navy shape). Put our dash texture on that mesh.
        let Some((_, rig)) = rigs.iter().find(|(c, _)| c.0 == car) else { return };
        let hud = rig.nodes.iter().find(|n| {
            let u = n.name.to_uppercase();
            matches!(n.part, Part::SteeringWheel) && ["HUD", "DATA", "DISPLAY", "SCREEN"].iter().any(|k| u.contains(k))
        });
        let Some(node) = hud else { return };
        let mat = mats.add(StandardMaterial {
            base_color_texture: Some(image.clone()),
            unlit: true,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        let mut first = None;
        for e in std::iter::once(node.entity).chain(children.iter_descendants(node.entity)) {
            if mesh3d.get(e).is_ok() {
                commands.entity(e).insert(MeshMaterial3d(mat.clone()));
                first.get_or_insert(e);
            }
        }
        let Some(e) = first else { return };
        info!("dash on {} ({:?})", node.name, e);
        st.quad = Some(e);
        let _ = &meshes;
    }
    // redraw ~15 times a second
    let now = time.elapsed_secs();
    if now - st.last < 0.066 {
        return;
    }
    st.last = now;
    let Some(track) = l.replay.cars.get(&car) else { return };
    let Some(s) = track.state_at(playback.t) else { return };
    let (v, _) = crate::anim::motion(track, &l.odo, playback.t);
    let max_rpm = track.samples.iter().map(|x| x.rpm).fold(1.0f32, f32::max);
    if let Some(img) = images.get_mut(&image) {
        if let Some(px) = img.data.as_mut() {
            draw(px, s.rpm / max_rpm, v * 3.6, s.throttle, s.brake);
        }
    }
}

/// Onboard: hide the helmet in front of the camera and the low-detail
/// interior; everywhere else: hide the detailed interiors (a full grid of
/// them costs a lot of GPU for nothing) and show the low-detail ones.
pub fn cockpit_visibility(
    cam: Res<crate::CamState>,
    rigs: Query<(&crate::CarVis, &Rig), Changed<Rig>>,
    all: Query<(&crate::CarVis, &Rig)>,
    mut vis: Query<&mut Visibility, Without<crate::CarVis>>,
    mut last: Local<Option<(crate::CamMode, Option<u8>, u8)>>,
) {
    let now = (cam.mode, cam.car, cam.onboard_view);
    let changed = *last != Some(now);
    *last = Some(now);
    let mut apply = |cv: &crate::CarVis, rig: &Rig| {
        let inside = cam.mode == crate::CamMode::Onboard && cam.car == Some(cv.0);
        // cockpit view (first onboard view) hides the helmet; other onboard
        // views (roof, bumper...) still show the driver
        let cockpit = inside && cam.onboard_view == 0;
        let has_out = !rig.cockpit_out.is_empty();
        for (list, show) in [
            (&rig.helmet, !cockpit),
            (&rig.cockpit_in, inside || !has_out),
            (&rig.cockpit_out, !inside),
        ] {
            for e in list {
                if let Ok(mut v) = vis.get_mut(*e) {
                    *v = if show { Visibility::Inherited } else { Visibility::Hidden };
                }
            }
        }
    };
    if changed {
        for (cv, rig) in all.iter() {
            apply(cv, rig);
        }
    } else {
        for (cv, rig) in rigs.iter() {
            apply(cv, rig);
        }
    }
}

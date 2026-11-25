//! LMU Replay Studio: open a Le Mans Ultimate `.Vcr` replay and fly around it.
//!
//! Controls
//!   Space          play / pause          ← / →     -5 s / +5 s
//!   [ / ]          slower / faster       1-4       free / chase / orbit / TV camera
//!   Tab            next car              N         toggle name tags
//!   Right mouse    look (free) / orbit   WASD QE   fly (Shift = fast, scroll = speed)
//!   F12            screenshot            drop a .Vcr on the window to open it

mod anim;
mod track;

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::pbr::{CascadeShadowConfigBuilder, DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::window::PresentMode;
use bevy_egui::{egui, EguiContextPass, EguiContexts, EguiPlugin};
use std::path::PathBuf;
use track::{rot_to_bevy, to_bevy};

#[derive(Default)]
struct Args {
    replay: Option<PathBuf>,
    /// Capture mode: jump to time, take a screenshot, exit.
    shot: Option<PathBuf>,
    at: Option<f32>,
    cam: Option<CamMode>,
    car: Option<u8>,
    clean: bool,
    yaw: Option<f32>,
    pitch: Option<f32>,
    dist: Option<f32>,
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--screenshot" => a.shot = it.next().map(PathBuf::from),
            "--clean" => a.clean = true,
            "--yaw" => {
                a.yaw = it
                    .next()
                    .and_then(|v| v.parse::<f32>().ok())
                    .map(f32::to_radians)
            }
            "--pitch" => {
                a.pitch = it
                    .next()
                    .and_then(|v| v.parse::<f32>().ok())
                    .map(f32::to_radians)
            }
            "--dist" => a.dist = it.next().and_then(|v| v.parse().ok()),
            "--at" => a.at = it.next().and_then(|v| v.parse().ok()),
            "--car" => a.car = it.next().and_then(|v| v.parse().ok()),
            "--cam" => {
                a.cam = it.next().and_then(|v| match v.as_str() {
                    "free" => Some(CamMode::Free),
                    "chase" => Some(CamMode::Chase),
                    "orbit" => Some(CamMode::Orbit),
                    "tv" => Some(CamMode::Tv),
                    _ => None,
                })
            }
            _ => a.replay = Some(PathBuf::from(arg)),
        }
    }
    a
}

fn main() {
    let args = parse_args();
    App::new()
        .insert_resource(ClearColor(Color::srgb(0.55, 0.70, 0.88)))
        .insert_resource(AmbientLight {
            color: Color::srgb(0.75, 0.82, 1.0),
            brightness: 600.0,
            ..default()
        })
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: models_dir().to_string_lossy().into_owned(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "LMU Replay Studio".into(),
                        resolution: (1600.0_f32, 900.0_f32).into(),
                        present_mode: PresentMode::AutoVsync,
                        ..default()
                    }),
                    ..default()
                }),
        )
        .add_plugins(EguiPlugin {
            enable_multipass_for_primary_context: true,
        })
        .insert_resource(Pending(args.replay.clone()))
        .insert_resource(Capture {
            path: args.shot.clone(),
            clean: args.clean,
            at: args.at,
            frames: 0,
        })
        .insert_resource(Playback {
            speed: 1.0,
            ..default()
        })
        .insert_resource(CamState {
            mode: args.cam.unwrap_or(CamMode::Tv),
            car: args.car,
            yaw: args.yaw.unwrap_or(0.0),
            pitch: args.pitch.unwrap_or(0.0),
            orbit_dist: args.dist.unwrap_or(0.0),
            fly_speed: if args.dist.is_some() { 40.0 } else { 0.0 },
            ..default()
        })
        .insert_resource(UiFlags {
            names: true,
            ..default()
        })
        .add_systems(Startup, (setup, load_car_models, load_track_models))
        .add_systems(
            Update,
            (
                drag_and_drop,
                load_pending,
                keyboard,
                advance_time,
                place_cars,
                anim::rig_models,
                fix_track_materials,
                fix_car_materials,
                animate_parts,
                camera_control,
                capture,
            )
                .chain(),
        )
        .add_systems(EguiContextPass, ui)
        .run();
}

// ---------------------------------------------------------------- resources

#[derive(Resource)]
struct Pending(Option<PathBuf>);

#[derive(Resource)]
struct Capture {
    path: Option<PathBuf>,
    clean: bool,
    at: Option<f32>,
    frames: u32,
}

#[derive(Resource)]
struct Loaded {
    name: String,
    replay: vcr::Replay,
    #[allow(dead_code)]
    track: Option<track::TrackModel>,
    /// Trackside camera spots for the TV camera.
    tv_spots: Vec<Vec3>,
    odo: anim::Odometers,
}

#[derive(Resource, Default)]
struct Playback {
    t: f32,
    playing: bool,
    speed: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
enum CamMode {
    Free,
    Chase,
    Orbit,
    #[default]
    Tv,
}

#[derive(Resource, Default)]
struct CamState {
    mode: CamMode,
    car: Option<u8>,
    yaw: f32,
    pitch: f32,
    fly_speed: f32,
    orbit_dist: f32,
    tv_spot: usize,
}

#[derive(Resource, Default)]
struct UiFlags {
    names: bool,
    egui_pointer: bool,
    egui_keyboard: bool,
    error: Option<String>,
}

#[derive(Component)]
struct SceneEntity;

#[derive(Component)]
struct CarVis(u8);

#[derive(Component)]
struct MainCam;

// ---------------------------------------------------------------- car models

/// Where car models live: $LMU_STUDIO_MODELS, ./models, or <repo>/models next to the binary.
fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("LMU_STUDIO_MODELS") {
        return PathBuf::from(p);
    }
    let cwd = PathBuf::from("models");
    if cwd.join("cars.txt").exists() {
        return std::fs::canonicalize(&cwd).unwrap_or(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            if anc.join("models/cars.txt").exists() {
                return anc.join("models");
            }
        }
    }
    cwd
}

/// `models/cars.txt`: `<text in vehicle name> = <file.glb>` per line.
#[derive(Resource, Default)]
struct CarModels(Vec<(String, Option<Handle<Scene>>, Transform)>);

impl CarModels {
    fn find(&self, vehicle: &str) -> Option<(Handle<Scene>, Transform)> {
        let v = vehicle.to_uppercase();
        self.0
            .iter()
            .find(|(pat, _, _)| v.contains(pat.as_str()))
            .and_then(|(_, h, t)| h.clone().map(|h| (h, *t)))
    }
}

/// `models/tracks.txt`: `<scene text> = <file.glb> | yaw=.. mirror_x=.. offset=x,y,z`.
#[derive(Resource, Default)]
struct TrackModels(
    Vec<(String, Handle<Scene>, Transform)>,
    Vec<Handle<bevy::gltf::Gltf>>,
);

impl TrackModels {
    fn find(&self, info: &vcr::TrackInfo) -> Option<(Handle<Scene>, Transform)> {
        let key = format!("{} {}", info.scene, info.location).to_uppercase();
        self.0
            .iter()
            .find(|(pat, _, _)| key.contains(pat.as_str()))
            .map(|(_, h, t)| (h.clone(), *t))
    }
}

fn parse_model_line(line: &str) -> Option<(String, String, Transform)> {
    let (pat, rest) = line.split_once('=')?;
    let (file, params) = rest.split_once('|').unwrap_or((rest, ""));
    let mut tf = Transform::default();
    for kv in params.split_whitespace() {
        let Some((k, v)) = kv.split_once('=') else {
            continue;
        };
        match k {
            "yaw" => tf.rotation = Quat::from_rotation_y(v.parse::<f32>().ok()?.to_radians()),
            "mirror_x" if v == "1" => tf.scale.x = -tf.scale.x.abs(),
            "scale" => {
                let k: f32 = v.parse().ok()?;
                tf.scale = Vec3::new(k * tf.scale.x.signum(), k, k);
            }
            "offset" => {
                let p: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if p.len() == 3 {
                    tf.translation = Vec3::new(p[0], p[1], p[2]);
                }
            }
            _ => {}
        }
    }
    Some((pat.trim().to_uppercase(), file.trim().to_string(), tf))
}

fn load_track_models(mut commands: Commands, assets: Res<AssetServer>) {
    let mut list = TrackModels::default();
    let path = models_dir().join("tracks.txt");
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            if let Some((pat, file, tf)) = parse_model_line(line) {
                // Loaded lazily the first time a matching replay opens.
                let handle = assets.load(GltfAssetLabel::Scene(0).from_asset(file.clone()));
                list.1.push(assets.load(file));
                list.0.push((pat, handle, tf));
            }
        }
        info!("{} track model(s) from {}", list.0.len(), path.display());
    }
    commands.insert_resource(list);
}

/// Marks the spawned whole-track model.
#[derive(Component)]
struct TrackRoot;

/// Track exports often lose material settings. Fix the materials the spawned
/// track meshes actually use, judging by their textures: empty (all-zero)
/// textures become plain grass, textures with lots of transparency become
/// cut-out (foliage, fences) or blended (marbles, decals).
fn fix_track_materials(
    roots: Query<Entity, With<TrackRoot>>,
    children: Query<&Children>,
    meshes: Query<(
        &MeshMaterial3d<StandardMaterial>,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    images: Res<Assets<Image>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut done: Local<std::collections::HashSet<AssetId<StandardMaterial>>>,
) {
    let overlay = [
        "marble", "groove", "decal", "skid", "rubber", "dirt", "shadow", "starts", "logo", "spons",
        "paint",
    ];
    let (mut empty, mut cut, mut blend) = (0, 0, 0);
    for root in &roots {
        for e in children.iter_descendants(root) {
            let Ok((mm, name)) = meshes.get(e) else {
                continue;
            };
            let id = mm.0.id();
            if done.contains(&id) {
                continue;
            }
            let Some(mat) = mats.get(id) else { continue };
            let lower = name.map(|n| n.0.to_lowercase()).unwrap_or_default();
            let Some(tex) = mat.base_color_texture.clone() else {
                done.insert(id);
                continue;
            };
            let Some(img) = images.get(&tex) else {
                continue;
            }; // not loaded yet
            let Some(data) = img.data.as_ref() else {
                done.insert(id);
                continue;
            };
            done.insert(id);
            if data.len() < 4 {
                continue;
            }
            let all_zero = data.iter().all(|&b| b == 0);
            let clear = data.chunks_exact(4).filter(|p| p[3] < 128).count() as f32
                / (data.len() / 4) as f32;
            let Some(m) = mats.get_mut(id) else { continue };
            if all_zero {
                m.base_color_texture = None;
                m.base_color = Color::srgb(0.26, 0.40, 0.16);
                m.alpha_mode = AlphaMode::Opaque;
                empty += 1;
            } else if clear > 0.05
                && ![
                    "asph", "road", "pit", "conc", "curb", "kerb", "track", "tarmac",
                ]
                .iter()
                .any(|k| lower.contains(k))
            {
                if overlay.iter().any(|k| lower.contains(k)) {
                    m.alpha_mode = AlphaMode::Blend;
                    blend += 1;
                } else {
                    m.alpha_mode = AlphaMode::Mask(0.4);
                    cut += 1;
                }
                m.cull_mode = None;
            }
        }
    }
    if empty + cut + blend > 0 {
        info!("track materials fixed: {empty} empty->grass, {cut} cut-out, {blend} blended");
    }
}

/// Some car exports mark the whole body as transparent ("BLEND"), which renders
/// as an x-ray. Keep blending only for glass/lights; cut-out for the rest.
fn fix_car_materials(
    cars: Query<Entity, With<anim::HasModel>>,
    children: Query<&Children>,
    meshes: Query<(
        &MeshMaterial3d<StandardMaterial>,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut done: Local<std::collections::HashSet<AssetId<StandardMaterial>>>,
) {
    let see_through = [
        "glass",
        "window",
        "screen",
        "light",
        "lamp",
        "lens",
        "visor",
        "windshield",
        "transp",
    ];
    for car in &cars {
        for e in children.iter_descendants(car) {
            let Ok((mm, name)) = meshes.get(e) else {
                continue;
            };
            let id = mm.0.id();
            if !done.insert(id) {
                continue;
            }
            let lower = name.map(|n| n.0.to_lowercase()).unwrap_or_default();
            if let Some(m) = mats.get_mut(id) {
                if matches!(m.alpha_mode, AlphaMode::Blend)
                    && !see_through.iter().any(|k| lower.contains(k))
                {
                    m.alpha_mode = AlphaMode::Mask(0.5);
                }
            }
        }
    }
}

fn load_car_models(mut commands: Commands, assets: Res<AssetServer>) {
    let mut list = CarModels::default();
    let path = models_dir().join("cars.txt");
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            if let Some((pat, file, tf)) = parse_model_line(line) {
                // `PATTERN = -` means "no model" (stops a shorter pattern matching it).
                let handle =
                    (file != "-").then(|| assets.load(GltfAssetLabel::Scene(0).from_asset(file)));
                list.0.push((pat, handle, tf));
            }
        }
        info!(
            "{} car model mapping(s) from {}",
            list.0.len(),
            path.display()
        );
    }
    commands.insert_resource(list);
}

// ---------------------------------------------------------------- setup

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Camera {
            hdr: true,
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: 50f32.to_radians(),
            near: 0.1,
            far: 20_000.0,
            ..default()
        }),
        Tonemapping::TonyMcMapface,
        DistanceFog {
            color: Color::srgba(0.62, 0.74, 0.88, 1.0),
            directional_light_color: Color::srgba(1.0, 0.95, 0.85, 0.4),
            directional_light_exponent: 30.0,
            falloff: FogFalloff::from_visibility_colors(
                14_000.0,
                Color::srgb(0.45, 0.55, 0.65),
                Color::srgb(0.75, 0.85, 0.95),
            ),
        },
        Transform::from_xyz(0.0, 300.0, 600.0).looking_at(Vec3::ZERO, Vec3::Y),
        MainCam,
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 9_000.0,
            shadows_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            first_cascade_far_bound: 25.0,
            maximum_distance: 900.0,
            ..default()
        }
        .build(),
        Transform::from_rotation(Quat::from_euler(EulerRot::YXZ, 0.7, -0.75, 0.0)),
    ));
}

// ---------------------------------------------------------------- loading

fn drag_and_drop(mut events: EventReader<FileDragAndDrop>, mut pending: ResMut<Pending>) {
    for e in events.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = e {
            pending.0 = Some(path_buf.clone());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_pending(
    mut commands: Commands,
    mut pending: ResMut<Pending>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    old: Query<Entity, With<SceneEntity>>,
    mut playback: ResMut<Playback>,
    mut cam: ResMut<CamState>,
    mut flags: ResMut<UiFlags>,
    capture: Res<Capture>,
    models: Res<CarModels>,
    track_models: Res<TrackModels>,
) {
    let Some(path) = pending.0.take() else { return };
    let started = std::time::Instant::now();
    let replay = match vcr::Replay::open(&path) {
        Ok(r) => r,
        Err(e) => {
            flags.error = Some(format!("{}: {e}", path.display()));
            return;
        }
    };
    let track = track::build(&replay);
    info!(
        "loaded {} in {:?}: {} frames, {} cars, track {}",
        path.display(),
        started.elapsed(),
        replay.frame_count,
        replay.cars.len(),
        track
            .as_ref()
            .map(|t| format!("{:.0} m", t.length()))
            .unwrap_or("none".into())
    );
    for e in &old {
        commands.entity(e).despawn();
    }

    let mut tv_spots = Vec::new();
    let track_model = track_models.find(&replay.track);
    if let Some((scene, tf)) = &track_model {
        info!("using track model for {}", replay.track.scene);
        commands.spawn((SceneRoot(scene.clone()), *tf, SceneEntity, TrackRoot));
    }
    if let Some(tm) = &track {
        if track_model.is_none() {
            let tmesh = track::meshes(tm);
            let asphalt = mats.add(StandardMaterial {
                base_color: Color::srgb(0.13, 0.13, 0.14),
                perceptual_roughness: 0.9,
                cull_mode: None,
                ..default()
            });
            let paint = mats.add(StandardMaterial {
                base_color: Color::srgb(0.9, 0.9, 0.9),
                perceptual_roughness: 0.6,
                cull_mode: None,
                ..default()
            });
            let kerb = mats.add(StandardMaterial {
                perceptual_roughness: 0.5,
                cull_mode: None,
                ..default()
            });
            let grass = mats.add(StandardMaterial {
                base_color: Color::srgb(0.18, 0.36, 0.12),
                perceptual_roughness: 1.0,
                cull_mode: None,
                ..default()
            });
            let wall = mats.add(StandardMaterial {
                perceptual_roughness: 0.4,
                metallic: 0.3,
                cull_mode: None,
                ..default()
            });
            let mut spawn = |m: Mesh, mat: &Handle<StandardMaterial>| {
                commands.spawn((
                    Mesh3d(meshes.add(m)),
                    MeshMaterial3d(mat.clone()),
                    SceneEntity,
                ));
            };
            spawn(tmesh.asphalt, &asphalt);
            spawn(tmesh.start_line, &paint);
            for m in tmesh.lines {
                spawn(m, &paint);
            }
            for m in tmesh.kerbs {
                spawn(m, &kerb);
            }
            for m in tmesh.grass {
                spawn(m, &grass);
            }
            for m in tmesh.barriers {
                spawn(m, &wall);
            }
            // Ground that follows the circuit's hills.
            commands.spawn((
                Mesh3d(meshes.add(track::terrain(tm, 900.0, 15.0))),
                MeshMaterial3d(mats.add(StandardMaterial {
                    base_color: Color::srgb(0.24, 0.36, 0.17),
                    perceptual_roughness: 1.0,
                    cull_mode: None,
                    ..default()
                })),
                SceneEntity,
            ));
        }
        // TV camera spots every ~120 m, alternating sides, a little raised.
        let step = 60; // centerline points are 2 m apart
        for (k, i) in (0..tm.center.len()).step_by(step).enumerate() {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            // Generated track: just behind the barrier on a little tower.
            // Real track model: stay close to the edge and high, clear of trees.
            let (off, h) = if track_model.is_some() {
                let edge = if side > 0.0 { tm.right[i] } else { tm.left[i] };
                (side * (edge + 4.0), 10.0)
            } else {
                (track::barrier_offset(tm, i, side) + side * 6.0, 7.0)
            };
            tv_spots.push(tm.center[i] + tm.right_dir(i) * off + Vec3::Y * h);
        }
    }

    spawn_cars(&mut commands, &mut meshes, &mut mats, &models, &replay);

    playback.t = capture.at.unwrap_or_else(|| interesting_start(&replay));
    playback.playing = capture.path.is_none();
    if cam.car.is_none() || !replay.cars.contains_key(&cam.car.unwrap()) {
        cam.car = replay
            .cars
            .iter()
            .filter(|(_, c)| c.moved())
            .max_by_key(|(_, c)| c.samples.len())
            .map(|(id, _)| *id);
    }
    flags.error = None;
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let odo = anim::Odometers::build(&replay);
    commands.insert_resource(Loaded {
        name,
        replay,
        track,
        tv_spots,
        odo,
    });
}

/// First moment where several cars are moving, so the viewer opens on action.
fn interesting_start(r: &vcr::Replay) -> f32 {
    let mut t = r.start_time;
    while t < r.end_time {
        let moving = r
            .cars
            .values()
            .filter(|c| {
                let (Some(a), Some(b)) = (c.state_at(t), c.state_at(t + 1.0)) else {
                    return false;
                };
                to_bevy(a.pos).distance(to_bevy(b.pos)) > 25.0
            })
            .count();
        if moving >= 2.min(r.cars.len()) {
            return t;
        }
        t += 2.0;
    }
    r.start_time
}

fn team_color(name: &str) -> Color {
    let h = name
        .bytes()
        .fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    Color::hsl((h % 360) as f32, 0.75, 0.5)
}

fn spawn_cars(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mats: &mut Assets<StandardMaterial>,
    models: &CarModels,
    replay: &vcr::Replay,
) {
    let body = meshes.add(Cuboid::new(1.95, 0.75, 4.7));
    let cabin = meshes.add(Cuboid::new(1.45, 0.5, 1.9));
    let wing = meshes.add(Cuboid::new(1.9, 0.08, 0.4));
    let wing_post = meshes.add(Cuboid::new(0.08, 0.35, 0.2));
    let wheel = meshes.add(Cylinder::new(0.36, 0.32));
    let glass = mats.add(StandardMaterial {
        base_color: Color::srgb(0.03, 0.04, 0.06),
        perceptual_roughness: 0.08,
        metallic: 0.5,
        ..default()
    });
    let rubber = mats.add(StandardMaterial {
        base_color: Color::srgb(0.03, 0.03, 0.03),
        perceptual_roughness: 0.8,
        ..default()
    });

    for id in replay.cars.keys() {
        let team = replay.driver(*id).map(|d| d.team.as_str()).unwrap_or("?");
        let vehicle = replay.driver(*id).map(|d| d.vehicle.as_str()).unwrap_or("");
        if let Some((scene, model_tf)) = models.find(vehicle) {
            // Real model: nose +Z, wheels on y = 0, metres, same as the block car.
            commands
                .spawn((
                    Transform::default(),
                    Visibility::Hidden,
                    CarVis(*id),
                    SceneEntity,
                    anim::HasModel,
                ))
                .with_children(|p| {
                    p.spawn((SceneRoot(scene), model_tf));
                });
            continue;
        }
        let paint = mats.add(StandardMaterial {
            base_color: team_color(team),
            perceptual_roughness: 0.25,
            metallic: 0.2,
            clearcoat: 1.0,
            clearcoat_perceptual_roughness: 0.1,
            ..default()
        });
        commands
            .spawn((
                Transform::default(),
                Visibility::Hidden,
                CarVis(*id),
                SceneEntity,
            ))
            .with_children(|p| {
                p.spawn((
                    Mesh3d(body.clone()),
                    MeshMaterial3d(paint.clone()),
                    Transform::from_xyz(0.0, 0.62, 0.0),
                ));
                p.spawn((
                    Mesh3d(cabin.clone()),
                    MeshMaterial3d(glass.clone()),
                    Transform::from_xyz(0.0, 1.2, -0.15),
                ));
                p.spawn((
                    Mesh3d(wing.clone()),
                    MeshMaterial3d(paint.clone()),
                    Transform::from_xyz(0.0, 1.35, -2.2),
                ));
                for x in [-0.6, 0.6] {
                    p.spawn((
                        Mesh3d(wing_post.clone()),
                        MeshMaterial3d(rubber.clone()),
                        Transform::from_xyz(x, 1.13, -2.2),
                    ));
                }
                for (x, z) in [(-0.9, 1.5), (0.9, 1.5), (-0.9, -1.45), (0.9, -1.45)] {
                    p.spawn((
                        Mesh3d(wheel.clone()),
                        MeshMaterial3d(rubber.clone()),
                        Transform::from_xyz(x, 0.36, z)
                            .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                    ));
                }
            });
    }
}

// ---------------------------------------------------------------- per frame

fn keyboard(
    keys: Res<ButtonInput<KeyCode>>,
    mut playback: ResMut<Playback>,
    mut cam: ResMut<CamState>,
    mut flags: ResMut<UiFlags>,
    loaded: Option<Res<Loaded>>,
    mut commands: Commands,
) {
    if flags.egui_keyboard {
        return;
    }
    if keys.just_pressed(KeyCode::Space) {
        playback.playing = !playback.playing;
    }
    if keys.just_pressed(KeyCode::ArrowLeft) {
        playback.t -= 5.0;
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        playback.t += 5.0;
    }
    if keys.just_pressed(KeyCode::BracketLeft) {
        playback.speed = (playback.speed * 0.5).max(1.0 / 16.0);
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        playback.speed = (playback.speed * 2.0).min(16.0);
    }
    for (k, m) in [
        (KeyCode::Digit1, CamMode::Free),
        (KeyCode::Digit2, CamMode::Chase),
        (KeyCode::Digit3, CamMode::Orbit),
        (KeyCode::Digit4, CamMode::Tv),
    ] {
        if keys.just_pressed(k) {
            cam.mode = m;
        }
    }
    if keys.just_pressed(KeyCode::KeyN) {
        flags.names = !flags.names;
    }
    if keys.just_pressed(KeyCode::Tab) {
        if let Some(l) = &loaded {
            let ids: Vec<u8> = l
                .replay
                .cars
                .iter()
                .filter(|(_, c)| c.moved())
                .map(|(i, _)| *i)
                .collect();
            if !ids.is_empty() {
                let pos = cam
                    .car
                    .and_then(|c| ids.iter().position(|&i| i == c))
                    .map_or(0, |p| (p + 1) % ids.len());
                cam.car = Some(ids[pos]);
            }
        }
    }
    if keys.just_pressed(KeyCode::F12) {
        let dir = PathBuf::from("renders");
        let _ = std::fs::create_dir_all(&dir);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(dir.join(format!("shot-{stamp}.png"))));
    }
}

fn advance_time(time: Res<Time>, mut playback: ResMut<Playback>, loaded: Option<Res<Loaded>>) {
    let Some(l) = loaded else { return };
    if playback.playing {
        playback.t += time.delta_secs() * playback.speed;
    }
    playback.t = playback.t.clamp(l.replay.start_time, l.replay.end_time);
    if playback.t >= l.replay.end_time {
        playback.playing = false;
    }
}

fn place_cars(
    playback: Res<Playback>,
    loaded: Option<Res<Loaded>>,
    mut cars: Query<(&CarVis, &mut Transform, &mut Visibility)>,
) {
    let Some(l) = loaded else { return };
    for (cv, mut tf, mut vis) in &mut cars {
        match l
            .replay
            .cars
            .get(&cv.0)
            .and_then(|c| c.state_at(playback.t))
        {
            Some(s) => {
                tf.translation = to_bevy(s.pos);
                tf.rotation = rot_to_bevy(s.rot);
                *vis = Visibility::Visible;
            }
            None => *vis = Visibility::Hidden,
        }
    }
}

fn animate_parts(
    playback: Res<Playback>,
    loaded: Option<Res<Loaded>>,
    rigs: Query<(&CarVis, &anim::Rig)>,
    mut tfs: Query<&mut Transform, Without<CarVis>>,
    mut vis: Query<&mut Visibility, Without<CarVis>>,
) {
    let Some(l) = loaded else { return };
    anim::animate(&rigs, &mut tfs, &mut vis, &l.replay, &l.odo, playback.t);
}

fn car_pose(l: &Loaded, id: Option<u8>, t: f32) -> Option<(Vec3, Quat)> {
    let s = l.replay.cars.get(&id?)?.state_at(t)?;
    Some((to_bevy(s.pos), rot_to_bevy(s.rot)))
}

#[allow(clippy::too_many_arguments)]
fn camera_control(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    playback: Res<Playback>,
    loaded: Option<Res<Loaded>>,
    mut cam: ResMut<CamState>,
    flags: Res<UiFlags>,
    mut q: Query<(&mut Transform, &mut Projection), With<MainCam>>,
) {
    let Ok((mut tf, mut proj)) = q.single_mut() else {
        return;
    };
    let dt = time.delta_secs();
    let mouse = if flags.egui_pointer {
        Vec2::ZERO
    } else {
        motion.delta
    };
    let wheel = if flags.egui_pointer {
        0.0
    } else {
        scroll.delta.y
    };
    let looking = buttons.pressed(MouseButton::Right) && !flags.egui_pointer;
    let target = loaded
        .as_ref()
        .and_then(|l| car_pose(l, cam.car, playback.t));
    let mut fov = 50f32.to_radians();

    if cam.fly_speed == 0.0 {
        cam.fly_speed = 40.0;
        cam.orbit_dist = 12.0;
    }

    match cam.mode {
        CamMode::Free => {
            if looking {
                cam.yaw -= mouse.x * 0.003;
                cam.pitch = (cam.pitch - mouse.y * 0.003).clamp(-1.5, 1.5);
            } else {
                let (y, p, _) = tf.rotation.to_euler(EulerRot::YXZ);
                cam.yaw = y;
                cam.pitch = p;
            }
            cam.fly_speed = (cam.fly_speed * (1.0 + wheel * 0.1)).clamp(2.0, 2000.0);
            let rot = Quat::from_euler(EulerRot::YXZ, cam.yaw, cam.pitch, 0.0);
            let mut v = Vec3::ZERO;
            if !flags.egui_keyboard {
                for (k, d) in [
                    (KeyCode::KeyW, Vec3::NEG_Z),
                    (KeyCode::KeyS, Vec3::Z),
                    (KeyCode::KeyA, Vec3::NEG_X),
                    (KeyCode::KeyD, Vec3::X),
                ] {
                    if keys.pressed(k) {
                        v += rot * d;
                    }
                }
                if keys.pressed(KeyCode::KeyE) {
                    v += Vec3::Y;
                }
                if keys.pressed(KeyCode::KeyQ) {
                    v -= Vec3::Y;
                }
            }
            let boost = if keys.pressed(KeyCode::ShiftLeft) {
                4.0
            } else {
                1.0
            };
            tf.translation += v.normalize_or_zero() * cam.fly_speed * boost * dt;
            tf.rotation = rot;
        }
        CamMode::Chase => {
            if let Some((p, r)) = target {
                let fwd = (r * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
                let want = p - fwd * 9.5 + Vec3::Y * 3.0;
                let k = 1.0 - (-dt * 6.0).exp();
                tf.translation = tf.translation.lerp(want, k);
                tf.look_at(p + Vec3::Y * 1.0 + fwd * 4.0, Vec3::Y);
            }
        }
        CamMode::Orbit => {
            if let Some((p, _)) = target {
                if looking {
                    cam.yaw -= mouse.x * 0.005;
                    cam.pitch = (cam.pitch - mouse.y * 0.005).clamp(-1.4, 0.2);
                }
                cam.orbit_dist = (cam.orbit_dist * (1.0 - wheel * 0.1)).clamp(3.0, 200.0);
                let rot = Quat::from_euler(EulerRot::YXZ, cam.yaw, cam.pitch.min(-0.05), 0.0);
                tf.translation = p + Vec3::Y * 0.8 + rot * Vec3::Z * cam.orbit_dist;
                tf.look_at(p + Vec3::Y * 0.8, Vec3::Y);
            }
        }
        CamMode::Tv => {
            if let (Some((p, _)), Some(l)) = (target, loaded.as_ref()) {
                if !l.tv_spots.is_empty() {
                    // Stay on a spot until the car is well past it, then cut to the nearest.
                    let cur = l.tv_spots[cam.tv_spot.min(l.tv_spots.len() - 1)];
                    if cur.distance(p) > 140.0 {
                        cam.tv_spot = l
                            .tv_spots
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1.distance(p).total_cmp(&b.1.distance(p)))
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                    }
                    let spot = l.tv_spots[cam.tv_spot];
                    tf.translation = spot;
                    tf.look_at(p + Vec3::Y * 0.7, Vec3::Y);
                    // Zoom so the car fills a similar share of the frame.
                    let d = spot.distance(p).max(1.0);
                    fov = (2.0 * (7.0 / d).atan()).clamp(4f32.to_radians(), 55f32.to_radians());
                }
            }
        }
    }
    if let Projection::Perspective(pp) = proj.as_mut() {
        pp.fov = fov;
    }
}

fn fmt_time(t: f32) -> String {
    let t = t.max(0.0);
    let h = (t / 3600.0) as u32;
    let m = ((t % 3600.0) / 60.0) as u32;
    let s = t % 60.0;
    if h > 0 {
        format!("{h}:{m:02}:{s:05.2}")
    } else {
        format!("{m:02}:{s:05.2}")
    }
}

fn ui(
    mut contexts: EguiContexts,
    mut playback: ResMut<Playback>,
    mut cam: ResMut<CamState>,
    mut flags: ResMut<UiFlags>,
    loaded: Option<Res<Loaded>>,
    capture: Res<Capture>,
    cams: Query<(&Camera, &GlobalTransform), With<MainCam>>,
) {
    let ctx = contexts.ctx_mut();
    flags.egui_pointer = ctx.wants_pointer_input() || ctx.is_pointer_over_area();
    flags.egui_keyboard = ctx.wants_keyboard_input();
    let clean = capture.clean; // --clean: hide panels for cinematic shots

    let Some(l) = loaded else {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                ui.centered_and_justified(|ui| {
                    let msg = flags
                        .error
                        .clone()
                        .unwrap_or_else(|| "Drop an LMU replay (.Vcr) here".into());
                    ui.heading(msg);
                });
            });
        return;
    };

    if !clean {
        egui::TopBottomPanel::bottom("timeline").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .button(if playback.playing { "⏸" } else { "▶" })
                    .clicked()
                {
                    playback.playing = !playback.playing;
                }
                ui.label(fmt_time(playback.t - l.replay.start_time));
                let (a, b) = (l.replay.start_time, l.replay.end_time);
                ui.spacing_mut().slider_width = ui.available_width() - 330.0;
                ui.add(egui::Slider::new(&mut playback.t, a..=b).show_value(false));
                ui.label(fmt_time(b - a));
                egui::ComboBox::from_id_salt("speed")
                    .selected_text(format!("{}x", playback.speed))
                    .width(70.0)
                    .show_ui(ui, |ui| {
                        for s in [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
                            ui.selectable_value(&mut playback.speed, s, format!("{s}x"));
                        }
                    });
            });
            ui.horizontal(|ui| {
                for (m, label) in [
                    (CamMode::Free, "1 Free"),
                    (CamMode::Chase, "2 Chase"),
                    (CamMode::Orbit, "3 Orbit"),
                    (CamMode::Tv, "4 TV"),
                ] {
                    ui.selectable_value(&mut cam.mode, m, label);
                }
                ui.separator();
                let label = |id: u8| {
                    l.replay
                        .driver(id)
                        .map(|d| format!("#{} {} ({})", d.number, d.name, d.team))
                        .unwrap_or(format!("car {id}"))
                };
                egui::ComboBox::from_id_salt("car")
                    .selected_text(cam.car.map(label).unwrap_or_default())
                    .width(320.0)
                    .show_ui(ui, |ui| {
                        for (id, c) in &l.replay.cars {
                            if c.moved() {
                                ui.selectable_value(&mut cam.car, Some(*id), label(*id));
                            }
                        }
                    });
                ui.checkbox(&mut flags.names, "Name tags");
                ui.separator();
                ui.label(format!(
                    "{}  ·  {}  ·  {} cars",
                    l.name,
                    l.replay.track.location,
                    l.replay.cars.len()
                ));
            });
        });
    }

    if flags.names {
        if let Ok((camera, gt)) = cams.single() {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Middle,
                egui::Id::new("tags"),
            ));
            let cam_pos = gt.translation();
            for (id, car) in &l.replay.cars {
                let Some(s) = car.state_at(playback.t) else {
                    continue;
                };
                let p = to_bevy(s.pos) + Vec3::Y * 2.2;
                if p.distance(cam_pos) > 600.0 {
                    continue;
                }
                let Ok(v) = camera.world_to_viewport(gt, p) else {
                    continue;
                };
                let Some(drv) = l.replay.driver(*id) else {
                    continue;
                };
                let selected = cam.car == Some(*id);
                let text = format!("#{} {}", drv.number, drv.name);
                let font = egui::FontId::proportional(if selected { 15.0 } else { 12.0 });
                let galley = painter.layout_no_wrap(text, font, egui::Color32::WHITE);
                let rect = egui::Rect::from_center_size(
                    egui::pos2(v.x, v.y),
                    galley.size() + egui::vec2(10.0, 4.0),
                );
                let bg = if selected {
                    egui::Color32::from_rgba_unmultiplied(0, 150, 200, 210)
                } else {
                    egui::Color32::from_black_alpha(150)
                };
                painter.rect_filled(rect, 3.0, bg);
                painter.galley(
                    rect.min + egui::vec2(5.0, 2.0),
                    galley,
                    egui::Color32::WHITE,
                );
            }
        }
    }
}

/// `--screenshot out.png`: wait for the scene to settle, save, quit.
fn capture(
    mut commands: Commands,
    mut cap: ResMut<Capture>,
    loaded: Option<Res<Loaded>>,
    mut exit: EventWriter<AppExit>,
) {
    let Some(path) = cap.path.clone() else { return };
    if loaded.is_none() {
        return;
    }
    cap.frames += 1;
    if cap.frames == 600 {
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    }
    if cap.frames == 640 {
        exit.write(AppExit::Success);
    }
}

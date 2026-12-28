//! LMU Replay Studio: open a Le Mans Ultimate `.Vcr` replay and fly around it.
//!
//! Controls
//!   Space          play / pause          ← / →     -5 s / +5 s
//!   [ / ]          slower / faster       1-4       free / chase / orbit / TV camera
//!   Tab            next car              N         toggle name tags
//!   Right mouse    look (free) / orbit   WASD QE   fly (Shift = fast, scroll = speed)
//!   F12            screenshot            drop a .Vcr on the window to open it

mod anim;
mod browser;
mod cams;
mod dash;
mod mips;
mod life;
mod liveries;
mod hands;
mod head;
mod mirrors;
mod moments;
mod panels;
mod plates;
mod live_audio;
mod conditions;
mod make;
mod places;
mod standins;
mod dash_hud;
mod trackmap;
mod estimate;
mod export;
mod game_cams;
mod focus;
mod shotfile;
mod carlights;
mod ground;
mod path;
mod track;
mod trees;
mod settings;
mod sound;

use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::pbr::{CascadeShadowConfigBuilder, DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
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
    /// Export the saved camera path and render it, then quit.
    export: bool,
    /// With --screenshot: capture this many frames at 30 fps (out_0000.png ..).
    seq: u32,
    /// Render a Blender photo of the start view, then quit.
    photo: Option<export::Engine>,
    /// onboard view index (with --cam onboard)
    view: Option<u8>,
    /// the game TV camera set to start on (--cam tv1 .. tv5)
    tv_set: u8,
    /// a render's shot.json to open at
    shot_open: Option<shotfile::ShotOpen>,
    shot_err: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--screenshot" => a.shot = it.next().map(PathBuf::from),
            "--clean" => a.clean = true,
            "--export" => a.export = true,
            "--photo" => {
                a.photo = it.next().map(|v| {
                    if v.eq_ignore_ascii_case("cycles") {
                        export::Engine::Cycles
                    } else {
                        export::Engine::Eevee
                    }
                })
            }
            "--seq" => a.seq = it.next().and_then(|v| v.parse().ok()).unwrap_or(0),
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
            "--view" => a.view = it.next().and_then(|v| v.parse().ok()),
            "--cam" => {
                a.cam = it.next().and_then(|v| match v.as_str() {
                    "free" => Some(CamMode::Free),
                    "chase" => Some(CamMode::Chase),
                    "orbit" => Some(CamMode::Orbit),
                    "onboard" => Some(CamMode::Onboard),
                    "relative" => Some(CamMode::Relative),
                    "tv" => Some(CamMode::Tv),
                    "tv0" | "tv1" | "tv2" | "tv3" | "tv4" | "tv5" => {
                        a.tv_set = v.as_bytes()[2] - b'0';
                        Some(CamMode::Tv)
                    }
                    "mytv" | "tvcustom" => Some(CamMode::TvCustom),
                    "fan" => Some(CamMode::Fan),
                    "path" => Some(CamMode::Path),
                    _ => None,
                })
            }
            _ if shotfile::is_shot(std::path::Path::new(&arg)) => match shotfile::read(std::path::Path::new(&arg)) {
                Ok(s) => {
                    a.replay = Some(s.replay.clone());
                    a.shot_open = Some(s);
                }
                Err(e) => a.shot_err = Some(e),
            },
            _ => a.replay = Some(PathBuf::from(arg)),
        }
    }
    a
}

fn main() {
    places::init();
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).is_some_and(|a| a == "--models") {
        match places::set_models(argv.get(2).map_or("", |s| s.as_str())) {
            Ok(n) => println!("models folder set, {n} things linked in"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
    if argv.get(1).is_some_and(|a| a == "--check" || a == "--models") {
        std::process::exit(if places::report(&LmuAssets::load()) { 0 } else { 1 });
    }
    if argv.get(1).is_some_and(|a| a == "--cam-report") {
        for f in &argv[2..] {
            game_cams::report(std::path::Path::new(f), &models_dir());
        }
        return;
    }
    if argv.get(1).is_some_and(|a| a == "--estimate") {
        return estimate::report(argv.get(2).map_or("", |s| s.as_str()));
    }
    if argv.get(1).is_some_and(|a| a == "--head-report") {
        return cams::head_report(&argv[2..]);
    }
    if argv.get(1).is_some_and(|a| a == "--shake-report") {
        return cams::shake_report(std::path::Path::new(&argv[2]), &argv[3]);
    }
    if argv.get(1).is_some_and(|a| a == "--moments") {
        return moments::report(&argv[2..]);
    }
    if argv.get(1).is_some_and(|a| a == "--laps") {
        return panels::laps(argv.get(2).map_or("", |s| s.as_str()));
    }
    if argv.get(1).is_some_and(|a| a == "--panels") {
        return panels::report(&argv[2..], &LmuAssets::load());
    }
    let mut args = parse_args();
    let shot_open = shotfile::PendingShot { shot: args.shot_open.take(), err: args.shot_err.take() };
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
                        // Screenshot / export runs mustn't wait on vsync: with the
                        // monitor off the compositor never presents and frames stall.
                        present_mode: if args.shot.is_some() || args.export || std::env::var("LMU_NO_VSYNC").is_ok() {
                            PresentMode::AutoNoVsync
                        } else {
                            PresentMode::AutoVsync
                        },
                        ..default()
                    }),
                    ..default()
                }),
        )
        .add_plugins(EguiPlugin {
            enable_multipass_for_primary_context: true,
        })
        .insert_resource(Pending(args.replay.clone()))
        .insert_resource(shot_open)
        .add_systems(Update, shotfile::apply_shot.after(load_pending))
        .insert_resource(AutoExport(args.export, 0, args.photo))
        .insert_resource(Capture {
            path: args.shot.clone(),
            clean: args.clean,
            at: args.at,
            frames: 0,
            seq: args.seq,
        })
        .insert_resource(Playback {
            speed: 1.0,
            ..default()
        })
        .insert_resource(CamState {
            mode: args.cam.unwrap_or(CamMode::Tv),
            car: args.car,
            onboard_view: args.view.unwrap_or(0),
            tv_set: args.tv_set,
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
        .insert_resource(LmuAssets::load())
        .init_resource::<LiveryTextures>()
        .init_resource::<path::CamPath>()
        .init_resource::<ground::GroundState>()
        .init_resource::<export::ExportSettings>()
        .init_resource::<export::RenderJob>()
        .init_resource::<export::ExportRequest>()
        .add_systems(Startup, (setup, load_car_models, load_track_models))
        .add_systems(
            Update,
            (
                drag_and_drop,
                load_pending,
                keyboard,
                advance_time,
                place_cars,
                snap_to_ground,
                anim::rig_models,
                apply_liveries,
                fix_track_materials,
                lift_decals,
                fix_car_materials,
                animate_parts,
                camera_control,
                auto_export,
                run_export,
                capture,
            )
                .chain(),
        )
        .insert_resource(settings::AppSettings::load())
        .insert_resource(places::PlacesUi::new(&LmuAssets::load()))
        .add_systems(EguiContextPass, places::places_ui.after(settings::settings_ui))
        .init_resource::<make::Make>()
        .add_systems(EguiContextPass, make::models_ui.after(places::places_ui))
        .add_systems(EguiContextPass, settings::settings_ui.before(ui))
        .insert_resource(sound::SoundSettings::load())
        .add_systems(EguiContextPass, sound::sound_ui.after(settings::settings_ui))
        .insert_resource(life::LifeSettings::load())
        .init_resource::<moments::Moments>()
        .add_systems(EguiContextPass, moments::moments_ui.after(ui))
        .add_systems(EguiContextPass, (ui, browser::browser_ui, liveries::liveries_ui, onboard_tuner_ui, shake_ui))
        .insert_resource(CamTweaks { t: cams::load_tweaks(), saved: true })
        .init_resource::<liveries::Liveries>()
        .add_systems(Update, (liveries::livery_jobs, liveries::livery_respawn).chain().after(load_pending).before(place_cars))
        .init_resource::<browser::Browser>()
        .init_resource::<dash::DashState>()
        .add_systems(Update, (dash::dash_system, dash::cockpit_visibility))
        .add_systems(Update, hands::animate_hands.after(animate_parts))
        .add_systems(Update, estimate::watch)
        .add_systems(Update, head::animate_heads.after(animate_parts))
        .add_systems(Update, anim::hide_backfire)
        .add_systems(Startup, mirrors::setup_mirrors)
        .add_systems(PostUpdate, mirrors::update_mirrors.before(bevy::transform::TransformSystem::TransformPropagate))
        .add_systems(PostUpdate, moves_view.after(bevy::transform::TransformSystem::TransformPropagate).before(phone_shake_view))
        .add_systems(PostUpdate, phone_shake_view.after(bevy::transform::TransformSystem::TransformPropagate))
        .init_resource::<live_audio::LiveAudio>()
        .init_resource::<conditions::Conditions>()
        .insert_resource(standins::Standins::load())
        .insert_resource(dash_hud::Hud::load())
        .init_resource::<trackmap::TrackMap>()
        .add_systems(PostUpdate, trackmap::trackmap_system)
        .add_systems(Update, dash_hud::hud_system)
        .init_resource::<panels::Panels>()
        .add_systems(Update, panels::panels_system.after(apply_liveries))
        .add_systems(PostUpdate, standins::apply_standins)
        .add_systems(Update, conditions::apply_conditions.after(load_pending))
        .add_systems(EguiContextPass, conditions::conditions_ui)
        .init_resource::<focus::FocusTap>()
        .init_resource::<carlights::CarLightsUi>()
        .add_systems(Update, carlights::right_click_car)
        .add_systems(EguiContextPass, carlights::car_lights_ui.after(ui))
        .init_resource::<focus::FocusClick>()
        .add_systems(Update, focus::tap_focus)
        .add_systems(EguiContextPass, focus::focus_overlay.after(ui))
        .add_systems(
            EguiContextPass,
            focus::focus_click_gate
                .after(ui)
                .after(focus::focus_overlay)
                .after(carlights::car_lights_ui)
                .after(conditions::conditions_ui),
        )
        .add_systems(Update, live_audio::live_audio.after(camera_control))
        .add_systems(PostUpdate, mips::generate_mips)
        .init_resource::<trees::HiddenTreeMats>()
        .init_resource::<trees::TreeMats>()
        .add_systems(
            Update,
            (
                fps_log,
                make_ready,
                track_no_shadow,
                trees::spawn_trees,
                trees::hide_billboard_trees,
                trees::tree_alpha,
                idle_while_rendering,
                free_gpu_for_render,
            ),
        )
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
    seq: u32,
}

#[derive(Resource)]
struct Loaded {
    name: String,
    /// replay file, to reload after a render freed the GPU
    path: PathBuf,
    replay: vcr::Replay,
    #[allow(dead_code)]
    track: Option<track::TrackModel>,
    /// Trackside camera spots for the TV camera.
    tv_spots: Vec<Vec3>,
    /// car id -> its onboard cameras
    onboards: cams::Onboards,
    /// Point on the track each TV spot looks across to.
    tv_targets: Vec<Vec3>,
    /// Spectator spots for the fan camera (behind the fence, ~3 m up) + targets.
    fan_spots: Vec<Vec3>,
    fan_targets: Vec<Vec3>,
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
    /// Fixed to the car (cockpit, T-cam, bonnet, ...).
    Onboard,
    /// Locked to the car wherever you put it (BeamNG's relative camera).
    Relative,
    /// Follow the keyframed camera path.
    Path,
    /// Trackside fan with a handheld telephoto behind the catch fence.
    Fan,
    /// Your own TV camera: fly it anywhere (WASD/QE), it pans and zooms after the car.
    TvCustom,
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
    /// The game's TV camera set on screen (1-4, 5 = drone, 0 = the studio's own spots).
    tv_set: u8,
    /// FOV (degrees) for free / chase / orbit cameras; 0 = default 50.
    fov: f32,
    /// Index into cams::ONBOARD.
    onboard_view: u8,
    /// Record cuts: while playing, every camera / car / view change adds a keyframe.
    recording: bool,
    rec_last: Option<(CamMode, Option<u8>, u8)>,
    /// Relative camera: position in the car frame and rotation (yaw, pitch, roll).
    rel_pos: Vec3,
    rel_rot: Vec3,
    rel_speed: f32,
    /// set up for this entry into the relative mode
    rel_ready: bool,
    /// onboard camera tuner window
    tuner: bool,
    /// camera shake window
    shake_win: bool,
    /// your own TV camera: metres of height the car's surroundings fill in frame
    tvc_frame: f32,
}

impl CamState {
    fn rel_quat(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.rel_rot.x, self.rel_rot.y, self.rel_rot.z)
    }
    fn rel_default(&mut self) {
        // behind and above, looking at the car's nose
        self.rel_pos = Vec3::new(0.0, 1.6, -6.5);
        self.rel_rot = Vec3::new(std::f32::consts::PI, -0.12, 0.0);
    }
}

/// Saved onboard camera tuning (models/lmu/cam_tweaks.json).
#[derive(Resource)]
struct CamTweaks {
    t: cams::Tweaks,
    saved: bool,
}

/// Keyframe for the camera that's on screen: live cameras (chase, orbit, TV,
/// onboard) are stored as that camera, so the path keeps following the car.
fn key_for(cam: &CamState, t: f32, tf: &Transform, fov: f32) -> path::Key {
    let mut k = path::Key::new(t, tf, fov);
    if let Some(car) = cam.car {
        k.cam = match cam.mode {
            CamMode::Chase => path::KeyCam::Chase { car },
            CamMode::Orbit => path::KeyCam::Orbit { car, yaw: cam.yaw, pitch: cam.pitch, dist: cam.orbit_dist },
            CamMode::Tv => path::KeyCam::Tv { car, set: cam.tv_set },
            CamMode::Fan => path::KeyCam::Fan { car },
            CamMode::Onboard => path::KeyCam::Onboard { car, view: cam.onboard_view },
            CamMode::Relative => path::KeyCam::Relative {
                car,
                pos: cam.rel_pos.to_array(),
                rot: cam.rel_quat().to_array(),
            },
            CamMode::TvCustom => path::KeyCam::TvCustom {
                car,
                pos: tf.translation.to_array(),
                frame: if cam.tvc_frame > 0.0 { cam.tvc_frame } else { 8.0 },
            },
            CamMode::Free | CamMode::Path => path::KeyCam::Free,
        };
    }
    k
}

#[derive(Resource, Default)]
struct UiFlags {
    names: bool,
    /// curve editor window
    curves: bool,
    egui_pointer: bool,
    egui_keyboard: bool,
    error: Option<String>,
}

#[derive(Component)]
pub(crate) struct SceneEntity;

#[derive(Component)]
struct CarVis(u8);

#[derive(Component)]
struct MainCam;

// ---------------------------------------------------------------- car models

/// Repo root (parent of `models/`): holds tools/, renders/, paths/.
fn repo_dir() -> PathBuf {
    let m = models_dir();
    std::fs::canonicalize(&m)
        .unwrap_or(m)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Where car models live: $LMU_STUDIO_MODELS, ./models, or <repo>/models next to the binary.
pub(crate) fn models_dir() -> PathBuf {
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
/// Fallback car models (models/cars.txt), loaded only when a replay needs one:
/// loading all of them up front cost ~4 GB of VRAM before any replay was open.
struct CarModels(Vec<(String, Option<String>, Transform)>, Vec<String>);

impl CarModels {
    fn find(&self, vehicle: &str, assets: &AssetServer) -> Option<(Handle<Scene>, Transform)> {
        let v = vehicle.to_uppercase();
        let (_, live, t) = self.0.iter().find(|(pat, _, _)| v.contains(pat.as_str()))?;
        let live = live.clone()?;
        // the asset server hands back the same handle for the same path
        let h = assets.load_with_settings(
            GltfAssetLabel::Scene(0).from_asset(live),
            |s: &mut bevy::gltf::GltfLoaderSettings| {
                s.load_materials = bevy::asset::RenderAssetUsages::RENDER_WORLD;
            },
        );
        Some((h, *t))
    }

    /// Absolute model file + transform for a vehicle (for exporting).
    fn find_file(&self, vehicle: &str) -> Option<(String, Transform)> {
        let v = vehicle.to_uppercase();
        let i = self
            .0
            .iter()
            .position(|(pat, _, _)| v.contains(pat.as_str()))?;
        self.0[i].1.as_ref()?;
        let f = models_dir().join(&self.1[i]);
        Some((f.to_string_lossy().into_owned(), self.0[i].2))
    }
}

/// `models/tracks.txt`: `<scene text> = <file.glb> | yaw=.. mirror_x=.. offset=x,y,z`.
#[derive(Resource, Default)]
struct TrackModels(Vec<(String, String, Transform)>, Vec<String>);

impl TrackModels {
    /// Loaded on first use (old fallback tracks, only for replays with no game track).
    fn find(
        &self,
        info: &vcr::TrackInfo,
        assets: &AssetServer,
    ) -> Option<(Handle<Scene>, Transform)> {
        let key = format!("{} {}", info.scene, info.location).to_uppercase();
        let (_, file, t) = self
            .0
            .iter()
            .find(|(pat, _, _)| key.contains(pat.as_str()))?;
        Some((
            assets.load(GltfAssetLabel::Scene(0).from_asset(file.clone())),
            *t,
        ))
    }

    fn find_file(&self, info: &vcr::TrackInfo) -> Option<(String, Transform)> {
        let key = format!("{} {}", info.scene, info.location).to_uppercase();
        let i = self
            .0
            .iter()
            .position(|(pat, _, _)| key.contains(pat.as_str()))?;
        Some((
            models_dir().join(&self.1[i]).to_string_lossy().into_owned(),
            self.0[i].2,
        ))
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

fn load_track_models(mut commands: Commands) {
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
                list.1.push(file.clone());
                list.0.push((pat, file, tf));
            }
        }
        info!("{} track model(s) from {}", list.0.len(), path.display());
    }
    commands.insert_resource(list);
}

/// Once the track model's meshes are in, drop every car onto its road surface.
fn snap_to_ground(
    mut state: ResMut<ground::GroundState>,
    loaded: Option<ResMut<Loaded>>,
    roots: Query<Entity, With<TrackRoot>>,
    children: Query<&Children>,
    meshes_q: Query<(
        &Mesh3d,
        &GlobalTransform,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    meshes: Res<Assets<Mesh>>,
) {
    let Some(mut l) = loaded else { return };
    if state.done || roots.is_empty() {
        return;
    }
    state.frames += 1;
    if state.frames < 60 || state.frames % 30 != 0 {
        return;
    }
    let tris = ground::road_triangles(&roots, &children, &meshes_q, &meshes);
    if tris.is_empty() {
        if state.frames > 900 {
            warn!("track model has no road-named meshes; cars not snapped");
            state.done = true;
        }
        return;
    }
    let kerbs = ground::named_triangles(&roots, &children, &meshes_q, &meshes, &ground::KERB);
    info!("kerbs: {} triangles for kerb shake", kerbs.len());
    cams::set_kerbs(&kerbs);
    let started = std::time::Instant::now();
    let hf = ground::HeightField::new(tris);
    let (moved, total) = ground::snap(&mut l.replay, &hf);
    info!(
        "snapped {moved}/{total} car samples onto the track surface in {:?}",
        started.elapsed()
    );
    // Keep TV camera spots out of trees, buildings and bridges.
    let started = std::time::Instant::now();
    let all = ground::all_triangles(&roots, &children, &meshes_q, &meshes);
    let l = &mut *l;
    let n = ground::clear_spots(&mut l.tv_spots, &l.tv_targets, &all);
    let nf = ground::clear_spots(&mut l.fan_spots, &l.fan_targets, &all);
    info!("moved {nf}/{} fan camera spots clear of scenery", l.fan_spots.len());
    info!(
        "moved {n}/{} TV camera spots clear of scenery in {:?}",
        l.tv_spots.len(),
        started.elapsed()
    );
    state.done = true;
}

/// The version of a model or picture made ready for the graphics card (tools/fast_live.py), when there's an up-to-date
/// one; otherwise the plain one, and the ready one is made in the background for the next time.
pub fn ready_made(rel: &str) -> String {
    let fast = match rel.strip_suffix(".glb") {
        Some(b) => format!("{}.fast.glb", b.trim_end_matches(".lite")),
        None => format!("{rel}.ktx2"),
    };
    let age = |p: &str| std::fs::metadata(models_dir().join(p)).and_then(|m| m.modified()).ok();
    match (age(rel), age(&fast)) {
        _ if std::env::var("LMU_PLAIN_MODELS").is_ok() => rel.into(),
        (None, _) => rel.into(),
        (Some(a), Some(b)) if b >= a && b >= age("../tools/fast_live.version").unwrap_or(b) => fast,
        _ => {
            NOT_READY.lock().unwrap().insert(rel.into());
            rel.into()
        }
    }
}
static NOT_READY: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Makes what `ready_made` missed, once nothing new was missed for a while (never while a render runs).
fn make_ready(time: Res<Time>, job: Res<export::RenderJob>, cap: Res<Capture>, mut seen: Local<(usize, f32, Option<std::process::Child>)>) {
    let n = NOT_READY.lock().unwrap().len();
    if n != seen.0 {
        seen.0 = n;
        seen.1 = time.elapsed_secs();
    }
    if let Some(c) = &mut seen.2 {
        if matches!(c.try_wait(), Ok(None)) {
            return;
        }
        seen.2 = None;
    }
    if n == 0 || time.elapsed_secs() - seen.1 < 20.0 || cap.path.is_some() || job.0.lock().map(|s| s.running).unwrap_or(true) {
        return;
    }
    let files = std::mem::take(&mut *NOT_READY.lock().unwrap());
    info!("making {} model(s) and picture(s) quicker to open next time", files.len());
    seen.2 = std::process::Command::new("nice")
        .args(["-n", "15", "python3"])
        .arg(repo_dir().join("tools/fast_live.py"))
        .args(files.iter().map(|f| models_dir().join(f)))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok();
}

/// Marks the spawned whole-track model.
#[derive(Component)]
pub struct TrackRoot;

/// A track extracted from the game itself: already in replay coordinates and
/// with correct materials, so no material fixes or ground snapping.
#[derive(Component)]
pub struct NativeTrack;

/// Extracted LMU game assets (models/lmu/index.json, written by tools/prep_lmu.py).
#[derive(Resource, Default)]
pub struct LmuAssets {
    pub tracks: std::collections::HashMap<String, LmuTrack>,
    pub vehicles: std::collections::HashMap<String, LmuVeh>,
    /// livery -> loaded live-view scene (shared by cars with the same livery)
    scenes: std::collections::HashMap<String, Handle<Scene>>,
    /// car model -> height of the game's reference point above the road
    /// (models/lmu/ride_height.json, from tools/ride_heights_all.py)
    pub ride: std::collections::HashMap<String, f32>,
    /// car model -> the game's onboard cameras (models/lmu/cams.json)
    pub cams: std::collections::HashMap<String, cams::CarCams>,
    /// car model -> lowest tyre point below the model origin (models/lmu/wheel_bottom.json)
    pub wheel_bottom: std::collections::HashMap<String, f32>,
    /// car model -> how it stands on its springs and steers (models/lmu/susp.json)
    pub susp: std::collections::HashMap<String, anim::Susp>,
    /// driver name -> livery key picked in the Liveries window (models/lmu/custom/assign.json)
    pub custom_assign: std::collections::HashMap<String, String>,
    /// the player's in-game cockpit FOV and seat position
    pub player_cam: cams::PlayerCam,
}

#[derive(serde::Deserialize, Clone)]
pub struct LmuTrack {
    pub location: String,
    pub glb: String,
    pub blend: Option<String>,
}

#[derive(serde::Deserialize, Clone)]
pub struct LmuVeh {
    pub car: String,
    /// base model id: <car>__<gen>
    pub base: String,
    pub base_glb: String,
    pub base_blend: Option<String>,
    pub livery_json: String,
    pub default_livery_json: Option<String>,
    /// team liveries of the same base (stand-ins for plain player liveries)
    #[serde(default)]
    pub team_liveries: Vec<String>,
}

/// Live-view livery (models/lmu/liveries/<veh>/livery.json from tools/prep_lmu.py):
/// what to show/hide on the base model and which textures to swap.
#[derive(serde::Deserialize, Clone, Default)]
pub struct LiveLivery {
    #[serde(default)]
    pub show: Vec<String>,
    #[serde(default)]
    pub hide: Vec<String>,
    /// material name -> role (base_color, normal, emissive, ...) -> file in the livery folder
    #[serde(default)]
    pub materials: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
}

/// Livery textures in use (dropped to free the GPU while Blender renders).
#[derive(Resource, Default)]
pub struct LiveryTextures(std::collections::HashMap<String, Handle<Image>>);

/// Set while a render runs with the studio's scene unloaded.
#[derive(Resource)]
struct Unloaded {
    path: PathBuf,
    t: f32,
    cam: Transform,
    restored: bool,
}

/// Put on a car until its livery has been applied to the spawned base model.
#[derive(Component)]
pub struct PendingLivery {
    pub dir: String,
    pub livery: LiveLivery,
}

impl LmuAssets {
    fn load() -> Self {
        #[derive(serde::Deserialize)]
        struct Idx {
            tracks: std::collections::HashMap<String, LmuTrack>,
            vehicles: std::collections::HashMap<String, LmuVeh>,
        }
        let path = models_dir().join("lmu/index.json");
        match std::fs::read_to_string(&path).map(|t| serde_json::from_str::<Idx>(&places::fix_paths(&t, &places::assets_dir()))) {
            Ok(Ok(i)) => {
                info!(
                    "LMU assets: {} tracks, {} liveries",
                    i.tracks.len(),
                    i.vehicles.len()
                );
                let ride = std::fs::read_to_string(models_dir().join("lmu/ride_height.json"))
                    .ok()
                    .and_then(|t| serde_json::from_str(&t).ok())
                    .unwrap_or_default();
                Self {
                    tracks: i.tracks,
                    vehicles: i.vehicles,
                    scenes: default(),
                    ride,
                    susp: std::fs::read_to_string(models_dir().join("lmu/susp.json"))
                        .ok()
                        .and_then(|t| serde_json::from_str(&t).ok())
                        .unwrap_or_default(),
                    wheel_bottom: std::fs::read_to_string(models_dir().join("lmu/wheel_bottom.json"))
                        .ok()
                        .and_then(|t| serde_json::from_str(&t).ok())
                        .unwrap_or_default(),
                    cams: std::fs::read_to_string(models_dir().join("lmu/cams.json"))
                        .ok()
                        .and_then(|t| serde_json::from_str(&t).ok())
                        .unwrap_or_default(),
                    player_cam: {
                        let p = cams::PlayerCam::load();
                        info!("player cockpit view: {p:?}");
                        p
                    },
                    custom_assign: std::fs::read_to_string(models_dir().join("lmu/custom/assign.json"))
                        .ok()
                        .and_then(|t| serde_json::from_str(&t).ok())
                        .unwrap_or_default(),
                }
            }
            Ok(Err(e)) => {
                warn!("{}: {e}", path.display());
                default()
            }
            Err(_) => default(),
        }
    }

    /// Game track for this replay, if its live-view copy has been made.
    pub fn track(&self, info: &vcr::TrackInfo) -> Option<&LmuTrack> {
        self.tracks
            .get(&info.location.to_uppercase())
            .filter(|t| models_dir().join(Self::track_lite(t)).exists())
    }

    pub fn track_lite(t: &LmuTrack) -> String {
        format!("lmu/tracks/{}.lite.glb", t.location)
    }

    /// Game car model for a replay vehicle, if its live-view copy exists.
    pub fn vehicle(&self, vehicle: &str) -> Option<&LmuVeh> {
        self.vehicles
            .get(&vehicle.to_uppercase())
            .filter(|v| models_dir().join(Self::car_lite(v)).exists())
    }

    /// For the startup check (places.rs): what's in the list but not on this PC.
    pub fn missing_tracks(&self) -> Vec<String> {
        let mut v: Vec<String> = self.tracks.values().filter(|t| !models_dir().join(Self::track_lite(t)).exists()).map(|t| t.location.clone()).collect();
        v.sort();
        v
    }

    pub fn missing_cars(&self) -> Vec<String> {
        // (an old car the game no longer races; its live copy was never made)
        const NEVER_MADE: &str = "Aston_Martin_Vantage_AMR_2023__AMV_GTE_lm";
        let all: std::collections::BTreeSet<&String> = self.vehicles.values().map(|v| &v.base).collect();
        all.into_iter().filter(|b| *b != NEVER_MADE && !models_dir().join(format!("lmu/bases/{b}.lite.glb")).exists()).cloned().collect()
    }

    /// Cars and tracks whose full-detail files (for renders) aren't there.
    pub fn missing_originals(&self) -> Vec<String> {
        let gone = |glb: &str, blend: &Option<String>| !std::path::Path::new(glb).exists() && !blend.as_ref().is_some_and(|b| std::path::Path::new(b).exists());
        let mut v: Vec<String> = self.tracks.values().filter(|t| gone(&t.glb, &t.blend)).map(|t| t.location.clone()).collect();
        let cars: std::collections::BTreeMap<&String, &LmuVeh> = self.vehicles.values().map(|c| (&c.base, c)).collect();
        v.extend(cars.into_values().filter(|c| gone(&c.base_glb, &c.base_blend)).map(|c| c.base.clone()));
        v.sort();
        v
    }

    /// Which car model a livery key was painted for.
    fn livery_car(&self, key: &str) -> Option<String> {
        let veh = match key.strip_prefix("CUSTOM_") {
            Some(uid) => {
                let t = std::fs::read_to_string(models_dir().join(format!("lmu/custom/{uid}/meta.json"))).ok()?;
                let m: serde_json::Value = serde_json::from_str(&t).ok()?;
                m["veh"].as_str()?.to_uppercase()
            }
            None => key.to_uppercase(),
        };
        self.vehicles.get(&veh).map(|v| v.car.clone())
    }

    /// The livery picked for this driver in this car. Picks are saved as "driver|car"; older ones have the driver
    /// alone and only count for the car they were painted for (a Camaro's paint ended up on a McLaren).
    pub fn picked_livery<'a>(
        &self,
        picks: &'a std::collections::HashMap<String, String>,
        vehicle: &str,
        driver: &str,
    ) -> Option<&'a String> {
        let car = &self.vehicles.get(&vehicle.to_uppercase())?.car;
        picks
            .get(&format!("{driver}|{car}"))
            .or_else(|| picks.get(driver).filter(|k| self.livery_car(k).as_ref() == Some(car)))
            .filter(|k| !k.is_empty())
    }

    /// Livery to show for a replay vehicle. Player-livery cars (397_..) have
    /// no paint in the game files: give them one of the same car's team
    /// liveries, picked by driver name (stable, and varied across the grid).
    /// Picked in the Liveries window first, then the player's own custom
    /// paint (extracted from the game's livery cache, keyed by the replay's
    /// livery id).
    pub fn livery_key(&self, vehicle: &str, driver: &str, uid: &str) -> String {
        if let Some(k) = self.picked_livery(&self.custom_assign, vehicle, driver) {
            if models_dir().join(format!("lmu/liveries/{k}/livery.json")).exists() {
                return k.clone();
            }
        }
        if uid.len() == 24
            && models_dir()
                .join(format!("lmu/liveries/CUSTOM_{uid}/livery.json"))
                .exists()
        {
            return format!("CUSTOM_{uid}");
        }
        let key = vehicle.to_uppercase();
        let Some(v) = self.vehicles.get(&key) else {
            return key;
        };
        if !key.starts_with("397") {
            return key;
        }
        let ready: Vec<&String> = v
            .team_liveries
            .iter()
            .filter(|k| {
                models_dir()
                    .join(format!("lmu/liveries/{k}/livery.json"))
                    .exists()
            })
            .collect();
        if ready.is_empty() {
            return key;
        }
        let h = driver
            .bytes()
            .fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
        ready[h as usize % ready.len()].clone()
    }

    /// The live-view livery for a replay vehicle, if prepared.
    pub fn live_livery(vehicle: &str) -> Option<(String, LiveLivery)> {
        // team liveries are stored upper-case, custom ones (CUSTOM_<uid>) as named
        let exact = format!("lmu/liveries/{vehicle}");
        let dir = if models_dir().join(&exact).join("livery.json").exists() {
            exact
        } else {
            format!("lmu/liveries/{}", vehicle.to_uppercase())
        };
        let text = std::fs::read_to_string(models_dir().join(&dir).join("livery.json")).ok()?;
        Some((dir, serde_json::from_str(&text).ok()?))
    }

    /// Game car models sit with their wheels on y = 0, but the replay gives
    /// the position of a point inside the body: lower the model by that much.
    pub fn model_tf(&self, v: &LmuVeh) -> Transform {
        // Tyres modelled more than ~3 cm below the origin (static squash)
        // sank into the road: lift those cars by the difference.
        let ride = self.ride.get(&v.car).copied().unwrap_or(0.35);
        if let Some(road) = self.susp.get(&v.car).and_then(|s| s.road()) {
            // (the tyres' lowest points while driving go on the road)
            return Transform::from_xyz(0.0, -ride - road, 0.0);
        }
        let lift = self.wheel_bottom.get(&v.car).map_or(0.0, |b| (-(b + 0.03)).clamp(0.0, 0.12));
        Transform::from_xyz(0.0, -ride + lift, 0.0)
    }

    pub fn car_lite(v: &LmuVeh) -> String {
        format!("lmu/bases/{}.lite.glb", v.base)
    }

    fn scene(&mut self, assets: &AssetServer, v: &LmuVeh) -> Handle<Scene> {
        self.scenes
            .entry(v.base.clone())
            .or_insert_with(|| {
                assets.load_with_settings(
                    GltfAssetLabel::Scene(0).from_asset(ready_made(&Self::car_lite(v))),
                    |s: &mut bevy::gltf::GltfLoaderSettings| {
                        s.load_materials = bevy::asset::RenderAssetUsages::RENDER_WORLD;
                    },
                )
            })
            .clone()
    }
}

/// Track exports often lose material settings. Fix the materials the spawned
/// track meshes actually use, judging by their textures: empty (all-zero)
/// textures become plain grass, textures with lots of transparency become
/// cut-out (foliage, fences) or blended (marbles, decals).
/// Track decal layers (adverts, banners, distance markers on barriers and
/// walls) sit exactly on the surface under them; the game draws them with a
/// depth offset. Without one they fight the barrier for every pixel: flicker,
/// or missing. Push their vertices a few mm out along the normals, once.
pub const DECAL_LAYERS: [&str; 12] = [
    "advert", "banner", "marker", "decal", "logo", "spons", "sticker", "_details", "sign", "_tag",
    "billboard", "graffiti",
];

fn lift_decals(
    roots: Query<Entity, With<TrackRoot>>,
    children: Query<&Children>,
    q: Query<(&Mesh3d, Option<&bevy::gltf::GltfMaterialName>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut done: Local<std::collections::HashSet<AssetId<Mesh>>>,
    mut frames: Local<u32>,
) {
    *frames += 1;
    if roots.is_empty() || *frames % 20 != 0 {
        return;
    }
    let mut n = 0;
    for root in &roots {
        for e in children.iter_descendants(root) {
            let Ok((m, name)) = q.get(e) else { continue };
            let lower = name.map(|n| n.0.to_lowercase()).unwrap_or_default();
            if !DECAL_LAYERS.iter().any(|k| lower.contains(k)) || lower.contains("puddle") {
                continue;
            }
            let id = m.0.id();
            if done.contains(&id) {
                continue;
            }
            let Some(mesh) = meshes.get_mut(&m.0) else { continue };
            done.insert(id);
            let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
                Some(bevy::render::mesh::VertexAttributeValues::Float32x3(nv)) => nv.clone(),
                _ => continue,
            };
            if let Some(bevy::render::mesh::VertexAttributeValues::Float32x3(pos)) =
                mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
            {
                for (p, nn) in pos.iter_mut().zip(normals.iter()) {
                    for k in 0..3 {
                        p[k] += nn[k] * 0.006;
                    }
                }
                n += 1;
            }
        }
    }
    if n > 0 {
        info!("decal layers lifted off their surfaces: {n} meshes");
    }
    if std::env::var("LMU_DEBUG_DECALS").is_ok() && *frames % 200 == 0 {
        let mut named = 0;
        let mut ex = Vec::new();
        for root in &roots {
            for e in children.iter_descendants(root) {
                if let Ok((_, Some(nm))) = q.get(e) {
                    named += 1;
                    if ex.len() < 5 {
                        ex.push(nm.0.clone());
                    }
                }
            }
        }
        info!("decals debug: frame {} roots {} named meshes {named} e.g. {ex:?}, lifted so far {}", *frames, roots.iter().count(), done.len());
    }
}

fn fix_track_materials(
    roots: Query<Entity, (With<TrackRoot>, Without<NativeTrack>)>,
    children: Query<&Children>,
    meshes: Query<(
        &MeshMaterial3d<StandardMaterial>,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    images: Res<Assets<Image>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut done: Local<std::collections::HashSet<AssetId<StandardMaterial>>>,
    assets: Res<AssetServer>,
    mut grass: Local<Option<Option<Handle<Image>>>>,
) {
    let grass_tex = grass.get_or_insert_with(|| grass_texture(&assets)).clone();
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
            let Some(m) = mats.get_mut(id) else { continue };
            // Some exports carry a coloured specular tint (Spa's asphalt:
            // red x2.4), which shows as pink tarmac.
            // Keep its strength (glTF specularFactor 0 arrives as black), drop the hue.
            let st = m.specular_tint.to_linear();
            let g = ((st.red + st.green + st.blue) / 3.0).min(1.0);
            m.specular_tint = Color::linear_rgb(g, g, g);
            let lower = name.map(|n| n.0.to_lowercase()).unwrap_or_default();
            // Swap the track's own grass for the installed tiling grass
            // texture. Scale = how many metres one UV unit spans in the
            // model (Imola: grass ~42 m, green ~230 m) / ~4 m per tile.
            if let Some(gt) = &grass_tex {
                let span = if lower.starts_with("grass") {
                    Some(42.0)
                } else if lower.starts_with("green.") || lower == "green" {
                    Some(230.0)
                } else {
                    None
                };
                if let Some(span) = span {
                    done.insert(id);
                    if let Some(m) = mats.get_mut(id) {
                        m.base_color_texture = Some(gt.clone());
                        m.base_color = Color::srgb(0.9, 0.95, 0.85);
                        m.alpha_mode = AlphaMode::Opaque;
                        m.perceptual_roughness = 0.95;
                        m.reflectance = 0.2;
                        m.uv_transform = bevy::math::Affine2::from_scale(Vec2::splat(span / 4.0));
                        // The model's own grass maps are empty (all zero): drop them
                        // or they black the new texture out.
                        m.occlusion_texture = None;
                        m.metallic_roughness_texture = None;
                        m.normal_map_texture = None;
                        m.emissive_texture = None;
                        m.metallic = 0.0;
                        empty += 1;
                    }
                    continue;
                }
            }
            let Some(tex) = mats.get(id).and_then(|m| m.base_color_texture.clone()) else {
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
            let is_surface = ["asph", "apsh", "road", "tarmac", "pit"]
                .iter()
                .any(|k| lower.contains(k))
                && ![
                    "groove", "line", "paint", "kerb", "curb", "grass", "sand", "gravel", "logo",
                    "decal", "skid", "white", "yellow", "red", "blue",
                ]
                .iter()
                .any(|k| lower.contains(k));
            if is_surface && !all_zero {
                // Neutralise colour casts (Spa's tarmac reads pink) and pull
                // over-bright asphalt down to a realistic grey.
                let mut sum = [0f64; 3];
                for p in data.chunks_exact(4) {
                    for c in 0..3 {
                        sum[c] += p[c] as f64;
                    }
                }
                let n = (data.len() / 4) as f64;
                let lin = |v: f64| {
                    let v = v / 255.0;
                    if v <= 0.04045 {
                        v / 12.92
                    } else {
                        ((v + 0.055) / 1.055).powf(2.4)
                    }
                };
                let mean: Vec<f64> = sum.iter().map(|s| s / n).collect();
                let l = (mean[0] + mean[1] + mean[2]) / 3.0;
                let target = lin(l.min(92.0));
                let f: Vec<f32> = mean
                    .iter()
                    .map(|&c| (target / lin(c).max(1e-4)).clamp(0.15, 1.6) as f32)
                    .collect();
                m.base_color = Color::linear_rgb(f[0], f[1], f[2]);
                m.alpha_mode = AlphaMode::Opaque;
                m.perceptual_roughness = m.perceptual_roughness.max(0.75);
                continue;
            }
            if all_zero {
                m.base_color_texture = None;
                m.base_color = Color::srgb(0.26, 0.40, 0.16);
                m.alpha_mode = AlphaMode::Opaque;
                empty += 1;
            } else if clear > 0.05
                && ![
                    "asph", "apsh", "road", "pit", "conc", "curb", "kerb", "track", "tarmac",
                    "sand", "gravel", "grass", "grs", "ground", "terrain",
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
        // spinning-rim discs are semi-transparent by design
        "blur",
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
                // sharp rims / spokes are solid: some (McLaren front rims) are
                // exported alpha-masked with other data in alpha, which cut the
                // whole rim out
                if (lower.contains("rim") || lower.contains("spoke")) && !lower.contains("blur") {
                    m.alpha_mode = AlphaMode::Opaque;
                }
                // the dash: near-black cloth, as on the real 720S (renders have the cloth itself, render_blender.py alcantara())
                if lower.contains("_int_alc") || lower.contains("int_dashtile") {
                    m.base_color = Color::srgb(0.38, 0.365, 0.375);
                    m.normal_map_texture = None;
                    m.metallic_roughness_texture = None;
                    m.perceptual_roughness = 1.0;
                    m.metallic = 0.0;
                    m.reflectance = 0.05;
                }
                // converted models often default to fully metallic: grey mirrors
                if m.metallic > 0.5
                    && m.metallic_roughness_texture.is_none()
                    && !["chrome", "metal", "rim", "disc", "exhaust", "echap", "alu"]
                        .iter()
                        .any(|k| lower.contains(k))
                {
                    m.metallic = 0.0;
                }
            }
        }
    }
}

fn load_car_models(mut commands: Commands) {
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
                // Car textures only need to live on the GPU: dropping the CPU
                // copy saves gigabytes with a full grid of detailed models.
                // Live view uses `<model>.lite.glb` (textures shrunk with
                // tools/shrink_glb.py) when present; Blender export keeps the full file.
                let lite = file.replace(".glb", ".lite.glb");
                let live = if models_dir().join(&lite).exists() {
                    lite
                } else {
                    file.clone()
                };
                let handle = (file != "-").then_some(live);
                list.0.push((pat, handle, tf));
                list.1.push(file);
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
            shadows_enabled: std::env::var("LMU_STUDIO_NO_SHADOWS").is_err(),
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

fn drag_and_drop(
    mut events: EventReader<FileDragAndDrop>,
    mut pending: ResMut<Pending>,
    mut shot: ResMut<shotfile::PendingShot>,
) {
    for e in events.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = e {
            if shotfile::is_shot(path_buf) {
                match shotfile::read(path_buf) {
                    Ok(s) => {
                        pending.0 = Some(s.replay.clone());
                        shot.shot = Some(s);
                    }
                    Err(e) => shot.err = Some(e),
                }
            } else {
                pending.0 = Some(path_buf.clone());
            }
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
    assets: Res<AssetServer>,
    mut lmu: ResMut<LmuAssets>,
    mut cam_path: ResMut<path::CamPath>,
    mut ground_state: ResMut<ground::GroundState>,
    tweaks: Res<CamTweaks>,
) {
    let Some(path) = pending.0.take() else { return };
    *ground_state = ground::GroundState::default();
    let started = std::time::Instant::now();
    let replay = match vcr::Replay::open(&path) {
        Ok(r) => r,
        Err(e) => {
            flags.error = Some(format!("{}: {e}", path.display()));
            return;
        }
    };
    let opened = started.elapsed();
    let track = track::build(&replay);
    info!("replay read in {opened:?}, track built in {:?}", started.elapsed() - opened);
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

    let n_cams = game_cams::load(&models_dir().join("lmu/track_cams.json"), &replay.track.scene);
    info!("{n_cams} of the game's TV cameras for {}", replay.track.scene);

    let mut tv_spots = Vec::new();
    let mut tv_targets = Vec::new();
    let mut fan_spots = Vec::new();
    let mut fan_targets = Vec::new();
    let native = lmu.track(&replay.track).cloned();
    if let Some(t) = &native {
        info!("kerbs: {} triangles for kerb shake", cams::load_kerbs(&t.location));
        cams::load_loose(&t.location);
    }
    let track_model = if let Some(t) = &native {
        info!("using game track {} for {}", t.location, replay.track.scene);
        let scene = assets.load_with_settings(
            GltfAssetLabel::Scene(0).from_asset(ready_made(&LmuAssets::track_lite(t))),
            |s: &mut bevy::gltf::GltfLoaderSettings| {
                s.load_materials = bevy::asset::RenderAssetUsages::RENDER_WORLD;
                s.load_meshes = bevy::asset::RenderAssetUsages::RENDER_WORLD;
            },
        );
        commands.spawn((
            SceneRoot(scene.clone()),
            Transform::default(),
            SceneEntity,
            TrackRoot,
            NativeTrack,
            trees::TrackLocation(t.location.clone()),
        ));
        // already in replay coordinates: nothing to snap
        ground_state.done = true;
        Some((scene, Transform::default()))
    } else {
        let tm = track_models.find(&replay.track, &assets);
        if let Some((scene, tf)) = &tm {
            info!("using track model for {}", replay.track.scene);
            commands.spawn((SceneRoot(scene.clone()), *tf, SceneEntity, TrackRoot));
        }
        tm
    };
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
            let grass_tex = grass_texture(&assets);
            let grass = mats.add(StandardMaterial {
                base_color: if grass_tex.is_some() {
                    Color::WHITE
                } else {
                    Color::srgb(0.18, 0.36, 0.12)
                },
                base_color_texture: grass_tex.clone(),
                // strip UVs: u = 0..1 across the run-off (~20 m), v = 1 per 20 m
                uv_transform: bevy::math::Affine2::from_scale(Vec2::new(6.0, 6.0)),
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
                    base_color_texture: grass_tex.clone(),
                    // terrain UVs are 1 per 50 m: tile every ~4 m
                    uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(12.0)),
                    base_color: if grass_tex.is_some() {
                        Color::srgb(0.85, 0.9, 0.8)
                    } else {
                        Color::srgb(0.24, 0.36, 0.17)
                    },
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
            let (off, h) = if native.is_some() {
                // no scenery data kept in memory for game tracks: stand back and up
                let edge = if side > 0.0 { tm.right[i] } else { tm.left[i] };
                (side * (edge + 9.0), 16.0)
            } else if track_model.is_some() {
                let edge = if side > 0.0 { tm.right[i] } else { tm.left[i] };
                (side * (edge + 4.0), 10.0)
            } else {
                (track::barrier_offset(tm, i, side) + side * 6.0, 7.0)
            };
            tv_spots.push(tm.center[i] + tm.right_dir(i) * off + Vec3::Y * h);
            tv_targets.push(tm.center[i] + Vec3::Y * 1.5);
            // fan spots: both sides, behind the barrier / catch fence at head
            // height on a bank (cleared of scenery like the TV spots)
            for fs in [1.0f32, -1.0] {
                let edge = if fs > 0.0 { tm.right[i] } else { tm.left[i] };
                let foff = if native.is_some() || track_model.is_some() {
                    fs * (edge + 12.0)
                } else {
                    track::barrier_offset(tm, i, fs) + fs * 4.0
                };
                fan_spots.push(tm.center[i] + tm.right_dir(i) * foff + Vec3::Y * 3.0);
                fan_targets.push(tm.center[i] + Vec3::Y * 1.2);
            }
        }
    }

    spawn_cars(
        &mut commands,
        &mut meshes,
        &mut mats,
        &models,
        &mut lmu,
        &assets,
        &replay,
    );

    playback.t = capture.at.unwrap_or_else(|| interesting_start(&replay));
    // a time given on the command line is held (paused there), so --photo /
    // --screenshot capture exactly that moment instead of ~12 s later
    playback.playing = capture.path.is_none() && capture.at.is_none();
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
    commands.insert_resource(conditions::from_lmu(&replay.track, replay.start_time));
    cam_path.load_for(&path, repo_dir().join("paths"));
    let mut onboards = cams::Onboards::new();
    for id in replay.cars.keys() {
        let vehicle = replay.driver(*id).map(|d| d.vehicle.as_str()).unwrap_or("");
        let views = match lmu.vehicle(vehicle) {
            Some(v) => match lmu.cams.get(&v.car) {
                Some(c) => cams::convert(c, -lmu.model_tf(v).translation.y, &v.car, &lmu.player_cam),
                None => cams::generic_views(&v.car),
            },
            None => cams::generic_views("generic"),
        };
        onboards.insert(*id, views);
    }
    cams::apply_tweaks(&mut onboards, &tweaks.t);
    commands.insert_resource(Loaded {
        name,
        path: path.clone(),
        replay,
        track,
        tv_spots,
        tv_targets,
        fan_spots,
        fan_targets,
        onboards,
        odo,
    });
}

/// Tiling grass texture for generated tracks, if one is installed in
/// models/textures/grass/ (any *BaseColor* / *albedo* / *diffuse* image).
fn grass_texture(assets: &AssetServer) -> Option<Handle<Image>> {
    use bevy::image::{
        ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor,
    };
    let dir = models_dir().join("textures/grass");
    let file = walk_files(&dir).into_iter().find(|p| {
        let n = p
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        (n.contains("basecolor")
            || n.contains("albedo")
            || n.contains("diffuse")
            || n.contains("color"))
            && (n.ends_with(".jpg") || n.ends_with(".jpeg") || n.ends_with(".png"))
    })?;
    let rel = file
        .strip_prefix(models_dir())
        .ok()?
        .to_string_lossy()
        .into_owned();
    Some(
        assets.load_with_settings(rel, |s: &mut ImageLoaderSettings| {
            s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                address_mode_u: ImageAddressMode::Repeat,
                address_mode_v: ImageAddressMode::Repeat,
                ..ImageSamplerDescriptor::linear()
            });
        }),
    )
}

fn walk_files(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk_files(&p));
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    out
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
    lmu: &mut LmuAssets,
    assets: &AssetServer,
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
        let game = lmu
            .vehicle(vehicle)
            .cloned()
            .map(|v| (lmu.scene(assets, &v), lmu.model_tf(&v)));
        let susp = lmu.vehicle(vehicle).and_then(|v| lmu.susp.get(&v.car)).copied().unwrap_or_default();
        let driver_name = replay.driver(*id).map(|d| d.name.as_str()).unwrap_or("");
        let uid = replay.driver(*id).map(|d| d.vehicle_uid.as_str()).unwrap_or("");
        let mut livery = game
            .as_ref()
            .and_then(|_| LmuAssets::live_livery(&lmu.livery_key(vehicle, driver_name, uid)));
        // player liveries carry the placeholder "397" plate: draw the entry's number
        if let (Some((_, liv)), Some(d)) = (livery.as_mut(), replay.driver(*id)) {
            for roles in liv.materials.values_mut() {
                if let Some(f) = roles.get_mut("base_color") {
                    let u = f.to_uppercase();
                    if u.contains("PLATE") && u.contains("397") {
                        if let Some(a) = plates::plate_asset(&d.number) {
                            *f = format!("@{a}");
                        }
                    }
                }
            }
        }
        if let Some((scene, model_tf)) = game.or_else(|| models.find(vehicle, assets)) {
            // Real model: nose +Z, wheels on y = 0, metres, same as the block car.
            commands
                .spawn((
                    Transform::default(),
                    Visibility::Hidden,
                    CarVis(*id),
                    SceneEntity,
                    anim::HasModel,
                    susp,
                ))
                .with_children(|p| {
                    p.spawn((SceneRoot(scene), model_tf));
                })
                .insert_if(
                    PendingLivery {
                        dir: livery.as_ref().map(|l| l.0.clone()).unwrap_or_default(),
                        livery: livery.clone().map(|l| l.1).unwrap_or_default(),
                    },
                    || livery.is_some(),
                );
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
    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    if keys.just_pressed(KeyCode::ArrowLeft) {
        playback.t -= if shift { 1.0 } else { 5.0 };
    }
    if keys.just_pressed(KeyCode::ArrowRight) {
        playback.t += if shift { 1.0 } else { 5.0 };
    }
    // , and . step one frame (1/60 s) back / forward and pause
    if keys.just_pressed(KeyCode::Comma) {
        playback.playing = false;
        playback.t -= 1.0 / 60.0;
    }
    if keys.just_pressed(KeyCode::Period) {
        playback.playing = false;
        playback.t += 1.0 / 60.0;
    }
    if keys.just_pressed(KeyCode::Home) {
        if let Some(l) = &loaded {
            playback.t = l.replay.start_time;
        }
    }
    if keys.just_pressed(KeyCode::KeyV) {
        let n = loaded.as_ref().map_or(cams::ONBOARD.len(), |l| cams::view_names(&l.onboards, cam.car).len()).max(1);
        cam.onboard_view = (cam.onboard_view + 1) % n as u8;
        cam.mode = CamMode::Onboard;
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
        (KeyCode::Digit5, CamMode::Onboard),
        (KeyCode::Digit6, CamMode::Relative),
        (KeyCode::Digit7, CamMode::Fan),
        (KeyCode::Digit8, CamMode::TvCustom),
    ] {
        if keys.just_pressed(k) {
            // 4 again: the next TV camera set, like the game's trackside key
            if m == CamMode::Tv && cam.mode == CamMode::Tv {
                cam.tv_set = game_cams::next(cam.tv_set);
            }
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
            .observe(save_rgb(dir.join(format!("shot-{stamp}.png"))));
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
    mut cars: Query<(&CarVis, &mut Transform, &mut Visibility), Without<MainCam>>,
    cam_q: Query<&Transform, With<MainCam>>,
    export_settings: Res<export::ExportSettings>,
) {
    let Some(l) = loaded else { return };
    // Cars far from the camera aren't drawn (a 44-car grid of detailed models
    // pinned the GPU at 99%): the render panel's "Cars within" distance, so the
    // viewport shows the cars a render will have. LMU_CAR_DRAW_DIST overrides.
    let cam_pos = cam_q.single().map(|t| t.translation).ok();
    let draw = std::env::var("LMU_CAR_DRAW_DIST")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(export_settings.car_radius);
    for (cv, mut tf, mut vis) in &mut cars {
        match l
            .replay
            .cars
            .get(&cv.0)
            .and_then(|c| c.state_at(playback.t))
        {
            Some(s) => {
                tf.translation = to_bevy(s.pos);
                tf.rotation =
                    rot_to_bevy(s.rot) * anim::body_tilt(&l.replay.cars[&cv.0], &l.odo, playback.t);
                let near = cam_pos.is_none_or(|c| c.distance(tf.translation) < draw);
                *vis = if near { Visibility::Visible } else { Visibility::Hidden };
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

/// Shows in the viewport what a render adds to the camera: kicks from the car's hits when the
/// camera rides in a car, the operator's hands when it stands beside the track. Like the phone
/// sway below only the drawn view moves, so nothing is baked in twice.
fn moves_view(
    playback: Res<Playback>,
    loaded: Option<Res<Loaded>>,
    export_settings: Res<export::ExportSettings>,
    cam: Res<CamState>,
    mut last: Local<Option<(f32, Vec3, Quat, f32, f32)>>, // t, place, turn, deg/s, m/s
    mut q: Query<(&mut GlobalTransform, &Projection), With<MainCam>>,
) {
    let Some(l) = loaded else { return };
    let Ok((mut gt, proj)) = q.single_mut() else { return };
    if matches!(cam.mode, CamMode::Free | CamMode::Chase | CamMode::Orbit) {
        return;
    }
    let tf = gt.compute_transform();
    let t = playback.t;
    let (rate, speed) = match *last {
        Some((t0, p, r, rate, speed)) if t > t0 && t - t0 < 0.5 => {
            let (a, v) = (r.angle_between(tf.rotation).to_degrees() / (t - t0), p.distance(tf.translation) / (t - t0));
            let k = ((t - t0) / 0.15).min(1.0);
            // a cut: start again
            if v > 400.0 || a > 400.0 { (0.0, 0.0) } else { (rate + (a - rate) * k, speed + (v - speed) * k) }
        }
        Some((t0, _, _, rate, speed)) if t == t0 => (rate, speed), // paused
        _ => (0.0, 0.0),
    };
    *last = Some((t, tf.translation, tf.rotation, rate, speed));
    let host = l.replay.cars.iter().find(|(_, c)| c.state_at(t).is_some_and(|s| to_bevy(s.pos).distance(tf.translation) < 3.0)).map(|(&id, _)| id);
    let (p, r) = if let Some(id) = host {
        cams::hit_jolt(&l.replay, id, t)
    } else if speed < 4.0 && export_settings.look != 4 {
        let Projection::Perspective(pp) = proj else { return };
        (Vec3::ZERO, cams::handheld(t, pp.fov, pp.aspect_ratio, rate))
    } else {
        return;
    };
    *gt = GlobalTransform::from(Transform {
        translation: tf.translation + tf.rotation * p,
        rotation: tf.rotation * r,
        scale: tf.scale,
    });
}

/// iPhone look: preview the hand-held sway in the viewport, whatever the
/// camera mode. Only the drawn view moves (GlobalTransform, after transform
/// propagation): the camera's Transform - what keyframes and exports read -
/// stays steady, so the shake is never baked into a path.
fn phone_shake_view(
    playback: Res<Playback>,
    export_settings: Res<export::ExportSettings>,
    cam: Res<CamState>,
    cam_path: Res<path::CamPath>,
    mut q: Query<&mut GlobalTransform, With<MainCam>>,
) {
    if export_settings.look != 4 {
        return;
    }
    let Ok(mut gt) = q.single_mut() else { return };
    // previewing the path: the keys' own shake (blended); otherwise the panel's
    let k = if cam.mode == CamMode::Path {
        cam_path.param_at(playback.t, |k| k.shake, export_settings.phone_shake)
    } else {
        export_settings.phone_shake
    };
    let (p, r) = cams::phone_shake(playback.t, k);
    let tf = gt.compute_transform();
    *gt = GlobalTransform::from(Transform {
        translation: tf.translation + tf.rotation * p,
        rotation: tf.rotation * r,
        scale: tf.scale,
    });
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
    cam_path: Res<path::CamPath>,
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
    let mut fov = if cam.fov > 1.0 { cam.fov } else { 50.0 }.to_radians();

    if cam.fly_speed == 0.0 {
        cam.fly_speed = 40.0;
        cam.orbit_dist = 12.0;
    }
    if cam.mode != CamMode::Relative {
        cam.rel_ready = false;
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
            // Worked out from replay time alone (no per-frame lerp), so it is
            // equally smooth at any frame rate, when scrubbing and in exports:
            // heading and height are averaged over the last ~0.5 s of the car.
            if let (Some((p, r)), Some(l)) = (target, loaded.as_ref()) {
                let mut fwd = Vec3::ZERO;
                let mut y = 0.0;
                let mut n = 0.0;
                for i in 0..12 {
                    let ti = playback.t - i as f32 * 0.04;
                    if let Some((pi, ri)) = car_pose(l, cam.car, ti) {
                        let w = 1.0 - i as f32 / 12.0;
                        fwd += (ri * Vec3::Z).with_y(0.0).normalize_or_zero() * w;
                        y += pi.y * w;
                        n += w;
                    }
                }
                let fwd = if fwd.length_squared() > 1e-6 {
                    fwd.normalize()
                } else {
                    (r * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z)
                };
                let base = p.with_y(if n > 0.0 { y / n } else { p.y });
                tf.translation = base - fwd * 9.5 + Vec3::Y * 3.0;
                tf.look_at(base + Vec3::Y * 1.0 + fwd * 4.0, Vec3::Y);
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
        CamMode::Path => {}
        CamMode::TvCustom => {
            // fly the camera stand like the free camera; the lens follows the car by itself
            if cam.tvc_frame <= 0.0 {
                cam.tvc_frame = 8.0;
            }
            // wheel zooms (how much of the scene round the car is in frame)
            cam.tvc_frame = (cam.tvc_frame * (1.0 - wheel * 0.1)).clamp(1.0, 200.0);
            let rot0 = tf.rotation;
            let fwd = (rot0 * Vec3::NEG_Z).with_y(0.0).normalize_or(Vec3::NEG_Z);
            let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
            let mut v = Vec3::ZERO;
            if !flags.egui_keyboard {
                for (k, d) in [(KeyCode::KeyW, fwd), (KeyCode::KeyS, -fwd), (KeyCode::KeyA, -right), (KeyCode::KeyD, right)] {
                    if keys.pressed(k) {
                        v += d;
                    }
                }
                if keys.pressed(KeyCode::KeyE) {
                    v += Vec3::Y;
                }
                if keys.pressed(KeyCode::KeyQ) {
                    v -= Vec3::Y;
                }
            }
            let boost = if keys.pressed(KeyCode::ShiftLeft) { 4.0 } else { 1.0 };
            tf.translation += v.normalize_or_zero() * cam.fly_speed * boost * dt;
            if let (Some(car), Some(l)) = (cam.car, loaded.as_ref()) {
                if let Some((p, r, f)) = cams::tv_custom(&l.replay, &l.odo, car, tf.translation, cam.tvc_frame, playback.t) {
                    tf.translation = p;
                    tf.rotation = r;
                    fov = f.to_radians();
                }
            }
        }
        CamMode::Relative => {
            if let (Some(car), Some(l)) = (cam.car, loaded.as_ref()) {
                if let Some((p, r)) = cams::car_pose(&l.replay, &l.odo, car, playback.t) {
                    if !cam.rel_ready {
                        // lock the camera to the car right where it is now
                        cam.rel_ready = true;
                        if cam.rel_speed == 0.0 {
                            cam.rel_speed = 3.0;
                        }
                        let local = r.inverse() * (tf.translation - p);
                        if local.length() < 40.0 {
                            cam.rel_pos = local;
                            let (y, x, z) = (r.inverse() * tf.rotation).to_euler(EulerRot::YXZ);
                            cam.rel_rot = Vec3::new(y, x, z);
                        } else {
                            cam.rel_default();
                        }
                    }
                    if looking {
                        cam.rel_rot.x -= mouse.x * 0.003;
                        cam.rel_rot.y = (cam.rel_rot.y - mouse.y * 0.003).clamp(-1.55, 1.55);
                    }
                    cam.rel_speed = (cam.rel_speed * (1.0 + wheel * 0.1)).clamp(0.2, 60.0);
                    let q = cam.rel_quat();
                    let mut v = Vec3::ZERO;
                    if !flags.egui_keyboard {
                        for (k, d) in [
                            (KeyCode::KeyW, Vec3::NEG_Z),
                            (KeyCode::KeyS, Vec3::Z),
                            (KeyCode::KeyA, Vec3::NEG_X),
                            (KeyCode::KeyD, Vec3::X),
                        ] {
                            if keys.pressed(k) {
                                v += q * d;
                            }
                        }
                        // up / down along the car's own up
                        if keys.pressed(KeyCode::KeyE) {
                            v += Vec3::Y;
                        }
                        if keys.pressed(KeyCode::KeyQ) {
                            v -= Vec3::Y;
                        }
                        // roll
                        if keys.pressed(KeyCode::KeyZ) {
                            cam.rel_rot.z += 0.8 * dt;
                        }
                        if keys.pressed(KeyCode::KeyC) {
                            cam.rel_rot.z -= 0.8 * dt;
                        }
                    }
                    let boost = if keys.pressed(KeyCode::ShiftLeft) { 4.0 } else { 1.0 };
                    let speed = cam.rel_speed * boost;
                    cam.rel_pos += v.normalize_or_zero() * speed * dt;
                    let (sp, sr) = cams::shake_offset(&l.replay, car, playback.t, "relative", [0.0015, 0.0015], 0.0);
                    tf.translation = p + r * (cam.rel_pos + sp);
                    tf.rotation = (r * cam.rel_quat() * sr).normalize();
                }
            }
        }
        CamMode::Onboard => {
            if let (Some(car), Some(l)) = (cam.car, loaded.as_ref()) {
                if let Some((p, r, f)) = cams::onboard(&l.replay, &l.odo, &l.onboards, car, cam.onboard_view, playback.t) {
                    tf.translation = p;
                    tf.rotation = r;
                    // the FOV slider overrides the camera's own FOV once moved
                    fov = if cam.fov > 1.0 { cam.fov } else { f }.to_radians();
                }
            }
        }
        CamMode::Fan => {
            if let (Some(car), Some(l)) = (cam.car, loaded.as_ref()) {
                if let Some((p, r, f)) = cams::fan(&l.replay, &l.odo, &l.fan_spots, car, playback.t) {
                    tf.translation = p;
                    tf.rotation = r;
                    fov = f.to_radians();
                }
            }
        }
        CamMode::Tv => {
            let game = cam.car.zip(loaded.as_ref()).and_then(|(car, l)| game_cams::pose(&l.replay, car, cam.tv_set, playback.t));
            if let Some((p, r, f)) = game {
                tf.translation = p;
                tf.rotation = r;
                fov = f.to_radians();
            } else if let (Some((p, _)), Some(l)) = (target, loaded.as_ref()) {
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
    if cam.mode == CamMode::Path {
        let pose = match loaded.as_ref() {
            Some(l) => cams::path_pose(&cam_path, &l.replay, &l.odo, &l.tv_spots, &l.fan_spots, &l.onboards, playback.t),
            None => cam_path.sample(playback.t),
        };
        if let Some((p, r, f)) = pose {
            tf.translation = p;
            tf.rotation = r;
            fov = f.to_radians();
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

#[allow(clippy::too_many_arguments)]
fn ui(
    mut contexts: EguiContexts,
    mut playback: ResMut<Playback>,
    mut cam: ResMut<CamState>,
    mut flags: ResMut<UiFlags>,
    loaded: Option<Res<Loaded>>,
    capture: Res<Capture>,
    cams: Query<(&Camera, &GlobalTransform), With<MainCam>>,
    mut cam_tf: Query<&mut Transform, With<MainCam>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cam_path: ResMut<path::CamPath>,
    mut export_settings: ResMut<export::ExportSettings>,
    job: Res<export::RenderJob>,
    mut export_req: ResMut<export::ExportRequest>,
    proj_q: Query<&Projection, With<MainCam>>,
    mut sound: ResMut<live_audio::LiveAudio>,
) {
    let cur_fov = match proj_q.single() {
        Ok(Projection::Perspective(pp)) => pp.fov.to_degrees(),
        _ => 50.0,
    };
    let ctx = contexts.ctx_mut();
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = egui::Color32::from_rgb(20, 24, 31);
    visuals.window_fill = egui::Color32::from_rgb(25, 30, 38);
    visuals.faint_bg_color = egui::Color32::from_rgb(34, 40, 50);
    visuals.extreme_bg_color = egui::Color32::from_rgb(15, 19, 25);
    visuals.code_bg_color = egui::Color32::from_rgb(28, 33, 42);
    visuals.selection.bg_fill = egui::Color32::from_rgb(34, 110, 150);
    visuals.selection.stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(112, 208, 255));
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(28, 33, 42);
    visuals.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(76, 83, 94));
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(43, 49, 60);
    visuals.widgets.inactive.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(82, 91, 103));
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(54, 65, 78);
    visuals.widgets.hovered.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(92, 193, 239));
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(41, 126, 169);
    visuals.widgets.active.bg_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgb(119, 214, 255));
    visuals.window_corner_radius = egui::CornerRadius::same(12);
    visuals.menu_corner_radius = egui::CornerRadius::same(10);
    visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(10);
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(10);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(10);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(10);
    ctx.set_visuals(visuals);
    flags.egui_pointer = ctx.wants_pointer_input() || ctx.is_pointer_over_area();
    flags.egui_keyboard = ctx.wants_keyboard_input();
    let clean = capture.clean; // --clean: hide panels for cinematic shots

    let Some(l) = loaded else {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                if job.0.lock().unwrap().running {
                    ui.centered_and_justified(|ui| ui.label(""));
                } else {
                    ui.centered_and_justified(|ui| {
                        let msg = flags
                            .error
                            .clone()
                            .unwrap_or_else(|| "Pick a replay, or drop a .Vcr here".into());
                        ui.heading(msg);
                    });
                }
            });
        let state = job.0.lock().unwrap().clone();
        if state.running {
            render_paused_overlay(ctx, &state, &job);
        }
        return;
    };

    let render_state = job.0.lock().unwrap().clone();
    if render_state.running {
        render_paused_overlay(ctx, &render_state, &job);
    }

    // Keyboard: K = keyframe at current camera, P = preview path, Delete = remove selected.
    if !flags.egui_keyboard && !clean {
        if keys.just_pressed(KeyCode::KeyK) {
            if let Ok(tf) = cam_tf.single() {
                let fov = if matches!(cam.mode, CamMode::Tv | CamMode::TvCustom | CamMode::Onboard | CamMode::Fan) {
                    cur_fov
                } else if cam.fov > 1.0 {
                    cam.fov
                } else {
                    50.0
                };
                cam_path.add(key_for(&cam, playback.t, tf, fov));
            }
        }
        if keys.just_pressed(KeyCode::KeyG) {
            flags.curves = !flags.curves;
        }
        if keys.just_pressed(KeyCode::KeyP) {
            toggle_preview(&mut cam, &mut playback, &cam_path);
        }
        if keys.just_pressed(KeyCode::Delete) {
            if let Some(i) = cam_path.selected {
                cam_path.remove(i);
            }
        }
    }

    if !clean {
        path_panel(
            ctx,
            &l,
            &mut playback,
            &mut cam,
            &mut cam_path,
            &mut cam_tf,
            &mut export_settings,
            &job,
            &mut export_req,
            cur_fov,
            &mut flags.curves,
        );
        curve_editor(ctx, &l, &mut playback, &mut cam, &mut cam_path, &mut flags.curves);
        // Record cuts: each camera / car / view change while playing adds a key.
        if cam.recording {
            let now = (cam.mode, cam.car, cam.onboard_view);
            if cam.mode != CamMode::Path && cam.rec_last != Some(now) {
                if let Ok(tf) = cam_tf.single() {
                    let fov = if matches!(cam.mode, CamMode::Tv | CamMode::TvCustom | CamMode::Onboard | CamMode::Fan) {
                        cur_fov
                    } else if cam.fov > 1.0 {
                        cam.fov
                    } else {
                        50.0
                    };
                    let mut k = key_for(&cam, playback.t, tf, fov);
                    k.ease = path::Ease::Hold;
                    cam_path.add(k);
                }
                cam.rec_last = Some(now);
            }
            if !playback.playing && cam.rec_last.is_some() {
                // stopping playback ends the recording
                cam.recording = false;
            }
        }
    }

    if !clean {
        egui::TopBottomPanel::bottom("timeline").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let (st, en) = (l.replay.start_time, l.replay.end_time);
                let prev_key = cam_path.keys.iter().rev().find(|k| k.t < playback.t - 0.01).map(|k| k.t);
                let next_key = cam_path.keys.iter().find(|k| k.t > playback.t + 0.01).map(|k| k.t);
                let mut jump: Option<f32> = None;
                if ui.small_button("⏮").on_hover_text("start  [Home]").clicked() {
                    jump = Some(st);
                }
                if ui.add_enabled(prev_key.is_some(), egui::Button::new("◀ key").small()).on_hover_text("previous keyframe").clicked() {
                    jump = prev_key;
                }
                if ui.small_button("-10s").on_hover_text("Jump back 10 seconds").clicked() {
                    jump = Some(playback.t - 10.0);
                }
                if ui.small_button("-1s").on_hover_text("[Shift+Left]").clicked() {
                    jump = Some(playback.t - 1.0);
                }
                if ui.small_button("◀|").on_hover_text("one frame back  [,]").clicked() {
                    jump = Some(playback.t - 1.0 / 60.0);
                    playback.playing = false;
                }
                if ui
                    .button(if playback.playing { "⏸" } else { "▶" })
                    .clicked()
                {
                    playback.playing = !playback.playing;
                }
                if ui.small_button("|▶").on_hover_text("one frame forward  [.]").clicked() {
                    jump = Some(playback.t + 1.0 / 60.0);
                    playback.playing = false;
                }
                if ui.small_button("+1s").on_hover_text("[Shift+Right]").clicked() {
                    jump = Some(playback.t + 1.0);
                }
                if ui.small_button("+10s").on_hover_text("Jump forward 10 seconds").clicked() {
                    jump = Some(playback.t + 10.0);
                }
                if ui.add_enabled(next_key.is_some(), egui::Button::new("key ▶").small()).on_hover_text("next keyframe").clicked() {
                    jump = next_key;
                }
                if let Some(t) = jump {
                    playback.t = t.clamp(st, en);
                }
                ui.label(fmt_time(playback.t - l.replay.start_time));
                let (a, b) = (l.replay.start_time, l.replay.end_time);
                ui.spacing_mut().slider_width = (ui.available_width() - 330.0).max(120.0);
                let resp = ui.add(egui::Slider::new(&mut playback.t, a..=b).show_value(false)).on_hover_text("Replay timeline: drag to scrub. The marks under it are your camera keyframes");
                // Keyframe markers + path span under the slider.
                let r = resp.rect;
                let x = |t: f32| r.left() + ((t - a) / (b - a).max(1e-3)) * r.width();
                let painter = ui.painter();
                if let Some((t0, t1)) = cam_path.span() {
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(x(t0), r.bottom() - 3.0),
                            egui::pos2(x(t1), r.bottom()),
                        ),
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(255, 200, 0, 90),
                    );
                }
                for (i, k) in cam_path.keys.iter().enumerate() {
                    let c = egui::pos2(x(k.t), r.bottom() - 1.0);
                    let col = if cam_path.selected == Some(i) {
                        egui::Color32::from_rgb(0, 200, 255)
                    } else {
                        egui::Color32::from_rgb(255, 200, 0)
                    };
                    let d = 5.0;
                    painter.add(egui::Shape::convex_polygon(
                        vec![
                            c + egui::vec2(0.0, -d),
                            c + egui::vec2(d, 0.0),
                            c + egui::vec2(0.0, d),
                            c + egui::vec2(-d, 0.0),
                        ],
                        col,
                        egui::Stroke::NONE,
                    ));
                }
                ui.label(fmt_time(b - a));
                egui::ComboBox::from_id_salt("speed")
                    .selected_text(format!("{}x", playback.speed))
                    .width(70.0)
                    .show_ui(ui, |ui| {
                        for s in [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
                            ui.selectable_value(&mut playback.speed, s, format!("{s}x"));
                        }
                    }).response.on_hover_text("Playback speed");
            });
            ui.horizontal(|ui| {
                for (m, label) in [
                    (CamMode::Free, "1 Free"),
                    (CamMode::Chase, "2 Chase"),
                    (CamMode::Orbit, "3 Orbit"),
                    (CamMode::Tv, "4 TV"),
                    (CamMode::Onboard, "5 Onboard"),
                    (CamMode::Relative, "6 Relative"),
                    (CamMode::Fan, "7 Fan"),
                    (CamMode::TvCustom, "8 My TV"),
                    (CamMode::Path, "P Path"),
                ] {
                    ui.selectable_value(&mut cam.mode, m, label).on_hover_text("Camera mode (the number keys switch modes too)");
                }
                if cam.mode == CamMode::Tv {
                    let sets = game_cams::sets();
                    if !sets.is_empty() {
                        for s in sets.into_iter().chain([0]) {
                            ui.selectable_value(&mut cam.tv_set, s, game_cams::label(s)).on_hover_text(match s {
                                0 => "The studio's own camera spots, one every 120 m",
                                5 => "The game's moving helicopter / drone shots",
                                _ => "The game's own trackside TV cameras, set 1-4 like in LMU (press 4 again for the next set)",
                            });
                        }
                    }
                }
                if cam.mode == CamMode::TvCustom {
                    ui.label(egui::RichText::new("WASD/QE move the camera · wheel zoom · it follows the car (Tab picks it)").weak().small())
                        .on_hover_text("Your own TV camera: put it anywhere, it pans and zooms after the car. Press K to keyframe it; keyframes keep following.");
                    ui.add(egui::Slider::new(&mut cam.tvc_frame, 1.0..=200.0).logarithmic(true).suffix(" m").text("framing")).on_hover_text("My TV camera framing: how many metres of track fill the frame; the zoom follows the car to keep it");
                }
                if cam.mode == CamMode::Relative {
                    ui.label(egui::RichText::new("RMB look · WASD/QE move · Z/C roll · wheel speed").weak().small())
                        .on_hover_text("The camera stays locked to the car wherever you put it. Keyframes keep it locked.");
                    if ui.small_button("Reset").on_hover_text("Put the relative camera back to its default spot").clicked() {
                        cam.rel_default();
                        cam.rel_ready = true;
                    }
                }
                ui.separator();
                ui.toggle_value(&mut sound.enabled, "🔊 Sound")
                    .on_hover_text("Live sound preview: engines of the nearby cars + wind (M). Renders get the full mix.");
                if sound.enabled {
                    ui.add(egui::Slider::new(&mut sound.volume, 0.0..=1.5).show_value(false))
                        .on_hover_text("engine volume");
                    ui.checkbox(&mut sound.wind, "wind").on_hover_text("Add wind noise to the live viewport sound");
                    if sound.wind {
                        ui.add(
                            egui::Slider::new(&mut sound.wind_volume, 0.0..=3.0)
                                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                .custom_parser(|t| t.trim_end_matches('%').trim().parse::<f64>().ok().map(|v| v / 100.0)),
                        )
                        .on_hover_text("wind volume, on its own (up to 300%)");
                    }
                }
                if matches!(cam.mode, CamMode::Onboard | CamMode::Relative | CamMode::Path) {
                    ui.toggle_value(&mut cam.shake_win, "📳 Shake")
                        .on_hover_text("Camera shake on cameras fixed to the car (amplitude, frequency, head movement)");
                }
                if cam.mode == CamMode::Onboard {
                    let names = cams::view_names(&l.onboards, cam.car);
                    egui::ComboBox::from_id_salt("onboard_view")
                        .selected_text(names[cam.onboard_view as usize % names.len()].clone())
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for (i, v) in names.iter().enumerate() {
                                ui.selectable_value(&mut cam.onboard_view, i as u8, v);
                            }
                        })
                        .response
                        .on_hover_text("V cycles the onboard views");
                    ui.toggle_value(&mut cam.tuner, "🔧 Tune")
                        .on_hover_text("Adjust where this onboard camera sits (saved per car model)");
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
                    }).response.on_hover_text("Which car the camera follows (Tab cycles through them)");
                ui.checkbox(&mut flags.names, "Name tags").on_hover_text("Show driver names over the cars in the viewport (never in renders)");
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
                egui::Order::Background,
                egui::Id::new("tags"),
            ))
            .with_clip_rect(ctx.available_rect()); // over the picture, not over the panels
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

fn render_paused_overlay(ctx: &egui::Context, state: &export::JobState, job: &export::RenderJob) {
    let screen = ctx.screen_rect();
    ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        egui::Id::new("render_pause_dim"),
    ))
    .rect_filled(screen, 0.0, egui::Color32::from_black_alpha(225));
    // live preview: the newest finished frame (or the photo), reloaded when it changes
    let tex = state.preview.as_ref().and_then(|p| preview_texture(ctx, p));
    egui::Area::new(egui::Id::new("render_paused_card"))
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .show(ctx, |ui| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                let w = (screen.width() * 0.62).clamp(370.0, 1400.0);
                ui.set_width(w);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("◉  RENDERING IN BLENDER")
                            .strong()
                            .color(egui::Color32::from_rgb(102, 207, 250)),
                    );
                    ui.label(egui::RichText::new(state.stage.as_str()).weak());
                });
                ui.add_space(6.0);
                if let Some(t) = &tex {
                    let sz = t.size_vec2();
                    let h = (w * sz.y / sz.x).min(screen.height() * 0.62);
                    ui.add(egui::Image::new((t.id(), egui::vec2(h * sz.x / sz.y, h))));
                    let what = if state.preview.as_ref().is_some_and(|p| p.ends_with("preview.png")) {
                        "quick preview (8 samples)"
                    } else {
                        "last finished frame"
                    };
                    ui.label(egui::RichText::new(what).small().weak());
                } else {
                    ui.add_space(30.0);
                    ui.vertical_centered(|ui| ui.label(egui::RichText::new("preview appears when the first frame is done").weak()));
                    ui.add_space(30.0);
                }
                ui.add_space(8.0);
                let in_mirrors = state.stage.starts_with("rendering mirrors");
                // progress counts samples inside the current frame too (not
                // the mirror pass's samples: those aren't frame progress)
                let (sn, sm) = state.sample.unwrap_or((0, 1));
                let within = if !in_mirrors && (state.stage == "rendering" || state.done > 0) { sn as f32 / sm.max(1) as f32 } else { 0.0 };
                let total = state.total.max(1) as f32;
                let fraction = ((state.done as f32 + within) / total).clamp(0.0, 1.0);
                let mut left = None;
                if let (true, Some((md, mt, ms))) = (in_mirrors, state.mirror) {
                    let mf = md as f32 / mt.max(1) as f32;
                    ui.add(egui::ProgressBar::new(mf).desired_width(w).text(format!("mirrors {md}/{mt}")));
                    if md > 0 {
                        left = Some(ms / md as f32 * (mt - md.min(mt)) as f32);
                    }
                } else {
                    let text = match (state.sample, in_mirrors) {
                        (Some((n, m)), false) => format!("frame {}/{}  ·  sample {n}/{m}", (state.done + 1).min(state.total), state.total),
                        _ => format!("{}/{} frames", state.done, state.total),
                    };
                    ui.add(egui::ProgressBar::new(fraction).desired_width(w).text(text));
                    // time per frame from Blender's frame clock (scene build and the
                    // mirror pass don't count, so the estimate doesn't jump)
                    left = state.left();
                }
                ui.horizontal(|ui| {
                    if let Some(started) = state.started {
                        let el = started.elapsed().as_secs_f32();
                        let left = left.map(|l| format!("  ·  ~{} left{}", fmt_dur(l), if in_mirrors { " (mirrors)" } else { "" })).unwrap_or_default();
                        ui.label(format!("Elapsed {}{left}", fmt_dur(el)));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let label = if state.cancel { "⏳ Cancelling…" } else { "⏹ Cancel render" };
                        if ui.add_enabled(!state.cancel, egui::Button::new(label)).on_hover_text("Stop the Blender render that's running").on_disabled_hover_text("Stop the Blender render that's running").clicked() {
                            job.0.lock().unwrap().cancel = true;
                        }
                    });
                });
            });
        });
    // keep the overlay ticking while Blender works
    ctx.request_repaint_after(std::time::Duration::from_millis(500));
}

/// Load (and cache) a preview PNG as an egui texture, reloading when the file changes.
fn preview_texture(ctx: &egui::Context, path: &std::path::Path) -> Option<egui::TextureHandle> {
    let id = egui::Id::new("render_preview_tex");
    let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok()?;
    let cached: Option<(PathBuf, std::time::SystemTime, egui::TextureHandle)> = ctx.data(|d| d.get_temp(id));
    if let Some((p, t, h)) = &cached {
        if p == path && *t == mtime {
            return Some(h.clone());
        }
    }
    let img = image::open(path).ok()?;
    let img = if img.width() > 1280 { img.thumbnail(1280, 1280) } else { img };
    let rgba = img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    let color = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    let h = match cached {
        Some((_, _, mut h)) => {
            h.set(color, egui::TextureOptions::LINEAR);
            h
        }
        None => ctx.load_texture("render_preview", color, egui::TextureOptions::LINEAR),
    };
    ctx.data_mut(|d| d.insert_temp(id, (path.to_path_buf(), mtime, h.clone())));
    Some(h)
}

fn curve_editor(
    ctx: &egui::Context,
    l: &Loaded,
    playback: &mut Playback,
    cam: &mut CamState,
    cam_path: &mut path::CamPath,
    open: &mut bool,
) {
    if !*open {
        return;
    }
    let mut keep = true;
    egui::Window::new("📈 Curve editor")
        .open(&mut keep)
        .default_size([760.0, 340.0])
        .resizable(true)
        .show(ctx, |ui| {
            let Some((k0, k1)) = cam_path.span() else {
                ui.label("Add keyframes (K) to edit their curves.");
                return;
            };
            let pad = ((k1 - k0) * 0.08).max(1.0);
            let (t0, t1) = (k0 - pad, k1 + pad);
            ui.horizontal(|ui| {
                if let Some(i) = cam_path.selected.filter(|&i| i < cam_path.keys.len()) {
                    ui.label(format!("Key {}  ·  {}", i + 1, cam_path.keys[i].cam.label()));
                    let mut e = cam_path.keys[i].ease;
                    egui::ComboBox::from_id_salt("curve_ease").selected_text(e.label()).show_ui(ui, |ui| {
                        for x in path::Ease::ALL {
                            ui.selectable_value(&mut e, x, x.label());
                        }
                    }).response.on_hover_text("How the camera travels from this keyframe to the next (Hold = stay put, then cut)");
                    if e != cam_path.keys[i].ease {
                        cam_path.keys[i].ease = e;
                        cam_path.save();
                    }
                    let mut fov = cam_path.keys[i].fov;
                    if ui.add(egui::DragValue::new(&mut fov).range(5.0..=100.0).speed(0.2).suffix("°")).on_hover_text("This keyframe's field of view (zoom), degrees").changed() {
                        cam_path.keys[i].fov = fov;
                        cam_path.save();
                    }
                    if ui.small_button("↺").on_hover_text("reset FOV 50° and Smooth").clicked() {
                        cam_path.keys[i].fov = 50.0;
                        cam_path.keys[i].ease = path::Ease::Smooth;
                        cam_path.save();
                    }
                } else {
                    ui.label(egui::RichText::new("Click a key to select it. Drag keys: left/right retimes, up/down changes FOV.").weak());
                }
            });
            let size = egui::vec2(ui.available_width(), ui.available_height().max(220.0));
            let (rect, bg) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(16, 20, 26));
            let fov_r = egui::Rect::from_min_max(rect.min + egui::vec2(36.0, 8.0), egui::pos2(rect.max.x - 8.0, rect.center().y - 6.0));
            let spd_r = egui::Rect::from_min_max(egui::pos2(fov_r.min.x, rect.center().y + 10.0), rect.max - egui::vec2(8.0, 18.0));
            let xt = |t: f32| fov_r.left() + (t - t0) / (t1 - t0) * fov_r.width();
            let tx = |x: f32| t0 + (x - fov_r.left()) / fov_r.width() * (t1 - t0);
            let (f_lo, f_hi) = (5.0f32, 100.0f32);
            let yf = |f: f32| fov_r.bottom() - (f - f_lo) / (f_hi - f_lo) * fov_r.height();
            let fy = |y: f32| f_lo + (fov_r.bottom() - y) / fov_r.height() * (f_hi - f_lo);
            let grid = egui::Stroke::new(1.0, egui::Color32::from_rgb(40, 46, 56));
            for f in [10.0, 30.0, 50.0, 70.0, 90.0] {
                painter.line_segment([egui::pos2(fov_r.left(), yf(f)), egui::pos2(fov_r.right(), yf(f))], grid);
                painter.text(egui::pos2(rect.left() + 4.0, yf(f)), egui::Align2::LEFT_CENTER, format!("{f:.0}°"), egui::FontId::monospace(10.0), egui::Color32::GRAY);
            }
            painter.text(egui::pos2(rect.left() + 4.0, spd_r.top()), egui::Align2::LEFT_TOP, "speed", egui::FontId::proportional(10.0), egui::Color32::GRAY);
            // segments: live camera bands
            for (i, k) in cam_path.keys.iter().enumerate() {
                let end = cam_path.keys.get(i + 1).map_or(k1, |n| n.t);
                if k.cam.is_live() && end > k.t {
                    let band = egui::Rect::from_min_max(egui::pos2(xt(k.t), fov_r.bottom() + 1.0), egui::pos2(xt(end), fov_r.bottom() + 7.0));
                    painter.rect_filled(band, 2.0, egui::Color32::from_rgb(40, 120, 170));
                    painter.text(band.left_center() + egui::vec2(3.0, 0.0), egui::Align2::LEFT_CENTER, k.cam.label(), egui::FontId::proportional(9.0), egui::Color32::WHITE);
                }
            }
            // sampled curves
            let n = (fov_r.width() as usize / 3).clamp(40, 600);
            let mut fov_pts = Vec::with_capacity(n);
            let mut poses = Vec::with_capacity(n);
            for j in 0..n {
                let t = t0 + (t1 - t0) * j as f32 / (n - 1) as f32;
                if let Some((p, _, f)) = cams::path_pose(cam_path, &l.replay, &l.odo, &l.tv_spots, &l.fan_spots, &l.onboards, t) {
                    fov_pts.push(egui::pos2(xt(t), yf(f.clamp(f_lo, f_hi))));
                    poses.push((t, p));
                }
            }
            painter.add(egui::Shape::line(fov_pts, egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 200, 60))));
            // camera speed; jumps faster than 150 m/s are cuts and break the line
            let speeds: Vec<(f32, f32)> = poses.windows(2).map(|w| ((w[0].0 + w[1].0) * 0.5, w[0].1.distance(w[1].1) / (w[1].0 - w[0].0).max(1e-4))).collect();
            let mut sorted: Vec<f32> = speeds.iter().map(|s| s.1).filter(|v| *v < 150.0).collect();
            sorted.sort_by(f32::total_cmp);
            let vmax = sorted.get(sorted.len().saturating_sub(1).min(sorted.len() * 97 / 100)).copied().unwrap_or(1.0).max(1.0) * 1.1;
            painter.line_segment([spd_r.left_bottom(), spd_r.right_bottom()], grid);
            let mut run: Vec<egui::Pos2> = Vec::new();
            for (t, v) in &speeds {
                if *v >= 150.0 {
                    if run.len() > 1 {
                        painter.add(egui::Shape::line(std::mem::take(&mut run), egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 210, 255))));
                    }
                    run.clear();
                    painter.line_segment([egui::pos2(xt(*t), spd_r.top()), egui::pos2(xt(*t), spd_r.bottom())], egui::Stroke::new(1.0, egui::Color32::from_rgb(90, 90, 110)));
                    continue;
                }
                run.push(egui::pos2(xt(*t), spd_r.bottom() - (v.min(vmax) / vmax) * spd_r.height()));
            }
            if run.len() > 1 {
                painter.add(egui::Shape::line(run, egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 210, 255))));
            }
            painter.text(spd_r.right_top(), egui::Align2::RIGHT_TOP, format!("{:.0} km/h", vmax * 3.6), egui::FontId::proportional(10.0), egui::Color32::GRAY);
            // playhead
            let px = xt(playback.t);
            if rect.x_range().contains(px) {
                painter.line_segment([egui::pos2(px, rect.top()), egui::pos2(px, rect.bottom())], egui::Stroke::new(1.0, egui::Color32::from_rgb(255, 80, 80)));
            }
            // time labels
            for j in 0..=4 {
                let t = t0 + (t1 - t0) * j as f32 / 4.0;
                painter.text(egui::pos2(xt(t), rect.bottom() - 2.0), egui::Align2::CENTER_BOTTOM, fmt_time(t - l.replay.start_time), egui::FontId::monospace(10.0), egui::Color32::GRAY);
            }
            // draggable keys
            let mut changed = false;
            let mut hit_key = false;
            for i in 0..cam_path.keys.len() {
                let k = cam_path.keys[i];
                let c = egui::pos2(xt(k.t), yf(k.fov.clamp(f_lo, f_hi)));
                let id = ui.id().with(("curve_key", i));
                let resp = ui.interact(egui::Rect::from_center_size(c, egui::vec2(14.0, 14.0)), id, egui::Sense::click_and_drag());
                if resp.clicked() || resp.drag_started() {
                    cam_path.selected = Some(i);
                    playback.t = k.t;
                    playback.playing = false;
                    hit_key = true;
                }
                if resp.dragged() {
                    let p = resp.interact_pointer_pos().unwrap_or(c);
                    let prev = if i > 0 { cam_path.keys[i - 1].t + 0.05 } else { f32::MIN };
                    let next = cam_path.keys.get(i + 1).map_or(f32::MAX, |n| n.t - 0.05);
                    cam_path.keys[i].t = tx(p.x).clamp(prev, next).clamp(l.replay.start_time, l.replay.end_time);
                    cam_path.keys[i].fov = fy(p.y).clamp(f_lo, f_hi);
                    playback.t = cam_path.keys[i].t;
                    changed = true;
                    hit_key = true;
                }
                if resp.drag_stopped() {
                    cam_path.save();
                }
                let sel = cam_path.selected == Some(i);
                let col = if sel { egui::Color32::from_rgb(0, 200, 255) } else if k.cam.is_live() { egui::Color32::from_rgb(120, 210, 255) } else { egui::Color32::from_rgb(255, 200, 60) };
                let d = if resp.hovered() || sel { 7.0 } else { 5.5 };
                painter.add(egui::Shape::convex_polygon(
                    vec![c + egui::vec2(0.0, -d), c + egui::vec2(d, 0.0), c + egui::vec2(0.0, d), c + egui::vec2(-d, 0.0)],
                    col,
                    egui::Stroke::new(1.0, egui::Color32::BLACK),
                ));
                resp.on_hover_text(format!("key {} · {} · {:.0}° · {}", i + 1, k.cam.label(), k.fov, k.ease.label()));
            }
            if changed {
                cam.mode = CamMode::Path;
            }
            // click / drag on empty space scrubs the playhead
            if !hit_key && (bg.clicked() || bg.dragged()) {
                if let Some(p) = bg.interact_pointer_pos() {
                    playback.t = tx(p.x).clamp(l.replay.start_time, l.replay.end_time);
                    playback.playing = false;
                }
            }
        });
    if !keep {
        *open = false;
    }
}

fn toggle_preview(cam: &mut CamState, playback: &mut Playback, path: &path::CamPath) {
    if cam.mode == CamMode::Path {
        cam.mode = CamMode::Free;
        playback.playing = false;
    } else if let Some((t0, _)) = path.span() {
        cam.mode = CamMode::Path;
        playback.t = t0;
        playback.playing = true;
    }
}

fn go_to_key(
    k: &path::Key,
    cam: &mut CamState,
    playback: &mut Playback,
    cam_tf: &mut Query<&mut Transform, With<MainCam>>,
) {
    cam.mode = CamMode::Free;
    match k.cam {
        path::KeyCam::Free => {}
        path::KeyCam::Chase { car } => {
            cam.mode = CamMode::Chase;
            cam.car = Some(car);
        }
        path::KeyCam::Orbit { car, yaw, pitch, dist } => {
            cam.mode = CamMode::Orbit;
            cam.car = Some(car);
            cam.yaw = yaw;
            cam.pitch = pitch;
            cam.orbit_dist = dist;
        }
        path::KeyCam::Tv { car, set } => {
            cam.tv_set = set;
            cam.mode = CamMode::Tv;
            cam.car = Some(car);
        }
        path::KeyCam::Fan { car } => {
            cam.mode = CamMode::Fan;
            cam.car = Some(car);
        }
        path::KeyCam::Onboard { car, view } => {
            cam.mode = CamMode::Onboard;
            cam.car = Some(car);
            cam.onboard_view = view;
        }
        path::KeyCam::TvCustom { car, frame, .. } => {
            cam.mode = CamMode::TvCustom;
            cam.car = Some(car);
            cam.tvc_frame = frame;
        }
        path::KeyCam::Relative { car, pos, rot } => {
            cam.mode = CamMode::Relative;
            cam.car = Some(car);
            cam.rel_pos = Vec3::from_array(pos);
            let (y, x, z) = Quat::from_array(rot).to_euler(EulerRot::YXZ);
            cam.rel_rot = Vec3::new(y, x, z);
            cam.rel_ready = true;
        }
    }
    cam.fov = k.fov;
    playback.t = k.t;
    playback.playing = false;
    if let Ok(mut tf) = cam_tf.single_mut() {
        tf.translation = k.pos();
        tf.rotation = k.rot();
    }
}

#[allow(clippy::too_many_arguments)]
fn path_panel(
    ctx: &egui::Context,
    l: &Loaded,
    playback: &mut Playback,
    cam: &mut CamState,
    cam_path: &mut path::CamPath,
    cam_tf: &mut Query<&mut Transform, With<MainCam>>,
    settings: &mut export::ExportSettings,
    job: &export::RenderJob,
    export_req: &mut export::ExportRequest,
    cur_fov: f32,
    curves_open: &mut bool,
) {
    egui::SidePanel::right("path_panel").default_width(360.0).resizable(true).show(ctx, |ui| {
        // a small window: scroll the whole panel instead of losing its bottom
        egui::ScrollArea::vertical().id_salt("path_panel_scroll").auto_shrink([false, false]).show(ui, |ui| {
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(25, 30, 38))
            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(82, 91, 103)))
            .inner_margin(egui::Margin::same(12))
            .corner_radius(egui::CornerRadius::same(16))
            .show(ui, |ui| {
        ui.add_space(2.0);
        ui.heading("🎥 Camera path");
        ui.label(egui::RichText::new("Pick a camera (1 free, 2 chase, 3 orbit, 4 TV, 5 onboard), pause where you want a shot, press K. Live cameras keep following the car until the next key. P previews, G opens the curve editor.").small().weak());
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("➕ Keyframe  [K]").on_hover_text("keyframe the camera on screen; chase / orbit / TV / onboard keep following the car").clicked() {
                if let Ok(tf) = cam_tf.single() {
                    let fov = if cam.fov > 1.0 { cam.fov } else { 50.0 };
                    let fov = if matches!(cam.mode, CamMode::Tv | CamMode::TvCustom | CamMode::Onboard | CamMode::Fan) { cur_fov } else { fov };
                    cam_path.add(key_for(cam, playback.t, tf, fov));
                }
            }
            let previewing = cam.mode == CamMode::Path;
            if ui
                .add_enabled(cam_path.keys.len() >= 2, egui::Button::new(if previewing { "⏹ Stop  [P]" } else { "▶ Preview  [P]" }).selected(previewing))
                .clicked()
            {
                toggle_preview(cam, playback, cam_path);
            }
        });
        ui.horizontal(|ui| {
            let rec = cam.recording;
            if ui
                .add(egui::Button::new(if rec { "⏺ Recording cuts…" } else { "⏺ Record cuts" }).selected(rec))
                .on_hover_text("play the replay and switch cameras / cars / onboard views: every switch becomes a keyframe")
                .clicked()
            {
                cam.recording = !rec;
                cam.rec_last = None;
                if cam.recording {
                    playback.playing = true;
                }
            }
            if ui.add(egui::Button::new("📈 Curves  [G]").selected(*curves_open)).on_hover_text("Open the curve editor to see and change keyframe timing (G)").clicked() {
                *curves_open = !*curves_open;
            }
        });
        ui.horizontal(|ui| {
            ui.label("FOV").on_hover_text("Field of view of the camera on screen (lower = more zoomed in)");
            let mut fov = if cam.fov > 1.0 { cam.fov } else { 50.0 };
            if ui.add(egui::Slider::new(&mut fov, 5.0..=100.0).suffix("°")).on_hover_text("Field of view of the camera on screen (lower = more zoomed in)").changed() {
                cam.fov = fov;
            }
        });
        ui.separator();

        let start = l.replay.start_time;
        let mut go: Option<usize> = None;
        let mut del: Option<usize> = None;
        let mut set: Option<usize> = None;
        let mut retime = false;
        egui::ScrollArea::vertical().max_height(260.0).id_salt("keys").show(ui, |ui| {
            if cam_path.keys.is_empty() {
                ui.label(egui::RichText::new("No keyframes yet").weak());
            }
            let selected = cam_path.selected;
            for i in 0..cam_path.keys.len() {
                ui.horizontal(|ui| {
                    let label = format!("{:>2}  {}", i + 1, fmt_time(cam_path.keys[i].t - start));
                    if ui.selectable_label(selected == Some(i), egui::RichText::new(label).monospace()).on_hover_text("Jump to this keyframe and select it for editing").clicked() {
                        go = Some(i);
                    }
                    let mut rel = cam_path.keys[i].t - start;
                    if ui.add(egui::DragValue::new(&mut rel).speed(0.02).max_decimals(2).suffix("s")).on_hover_text("drag to retime").changed() {
                        cam_path.keys[i].t = start + rel.max(0.0);
                        retime = true;
                    }
                    ui.label(format!("{:.0}°", cam_path.keys[i].fov));
                    let k = cam_path.keys[i];
                    let tag = match k.cam {
                        path::KeyCam::Onboard { car, view } => {
                            let names = cams::view_names(&l.onboards, Some(car));
                            names[view as usize % names.len()].clone()
                        }
                        c => c.label().to_string(),
                    };
                    let car_no = match k.cam {
                        path::KeyCam::Chase { car }
                        | path::KeyCam::Tv { car, .. }
                        | path::KeyCam::Fan { car }
                        | path::KeyCam::Orbit { car, .. }
                        | path::KeyCam::Onboard { car, .. }
                        | path::KeyCam::Relative { car, .. }
                        | path::KeyCam::TvCustom { car, .. } => {
                            l.replay.driver(car).map(|d| format!(" #{}", d.number)).unwrap_or_default()
                        }
                        path::KeyCam::Free => String::new(),
                    };
                    ui.label(egui::RichText::new(format!("{tag}{car_no}")).small().color(if k.cam.is_live() {
                        egui::Color32::from_rgb(120, 210, 255)
                    } else {
                        egui::Color32::GRAY
                    }));
                    if ui.small_button("⟳").on_hover_text("set to current camera").clicked() {
                        set = Some(i);
                    }
                    if ui.small_button("🗑").on_hover_text("Delete this keyframe").clicked() {
                        del = Some(i);
                    }
                });
            }
        });
        if let Some(i) = go {
            cam_path.selected = Some(i);
            let k = cam_path.keys[i];
            go_to_key(&k, cam, playback, cam_tf);
        }
        if let Some(i) = set {
            if let Ok(tf) = cam_tf.single() {
                let fov = if cam.fov > 1.0 { cam.fov } else { 50.0 };
                let t = cam_path.keys[i].t;
                let old = cam_path.keys[i];
                cam_path.keys[i] = key_for(cam, t, tf, fov);
                cam_path.keys[i].ease = old.ease;
                cam_path.keys[i].aperture = old.aperture;
                cam_path.keys[i].shake = old.shake;
                cam_path.save();
            }
        }
        if let Some(i) = del {
            cam_path.remove(i);
        }
        if let Some(i) = cam_path.selected.filter(|&i| i < cam_path.keys.len()) {
            ui.horizontal(|ui| {
                ui.label("Selected FOV").on_hover_text("Field of view of the selected keyframe (lower = more zoomed in)");
                let mut fov = cam_path.keys[i].fov;
                if ui.add(egui::Slider::new(&mut fov, 5.0..=100.0).suffix("°")).on_hover_text("Field of view of the selected keyframe (lower = more zoomed in)").changed() {
                    cam_path.keys[i].fov = fov;
                    cam_path.save();
                }
                if ui.small_button("↺").on_hover_text("reset selected FOV to 50°").clicked() {
                    cam_path.keys[i].fov = 50.0;
                    cam_path.save();
                }
            });
            ui.horizontal(|ui| {
                ui.label("Move to next key").on_hover_text("How the camera travels from this keyframe to the next (Hold = stay put, then cut)");
                let mut e = cam_path.keys[i].ease;
                egui::ComboBox::from_id_salt("ease_sel").selected_text(e.label()).show_ui(ui, |ui| {
                    for x in path::Ease::ALL {
                        ui.selectable_value(&mut e, x, x.label());
                    }
                }).response.on_hover_text("How the camera travels from this keyframe to the next (Hold = stay put, then cut)");
                if e != cam_path.keys[i].ease {
                    cam_path.keys[i].ease = e;
                    cam_path.save();
                }
                if ui.small_button("↺").on_hover_text("reset to Smooth").clicked() {
                    cam_path.keys[i].ease = path::Ease::Smooth;
                    cam_path.save();
                }
            });
            // per-key lens aperture and phone shake: blend from this key to the next
            ui.horizontal(|ui| {
                let mut on = cam_path.keys[i].aperture.is_some();
                if ui.checkbox(&mut on, "Key aperture")
                    .on_hover_text("this key gets its own f-stop (blends to the next key's); off = the render panel's aperture")
                    .changed()
                {
                    cam_path.keys[i].aperture = on.then_some(settings.aperture_fstop);
                    cam_path.save();
                }
                if let Some(mut f) = cam_path.keys[i].aperture {
                    if ui.add(egui::Slider::new(&mut f, 1.2..=22.0).logarithmic(true).prefix("f/").max_decimals(1)).on_hover_text("This keyframe's f-stop: low = shallow focus with a blurred background, high = everything sharp").changed() {
                        cam_path.keys[i].aperture = Some(f);
                        cam_path.save();
                    }
                }
            });
            ui.horizontal(|ui| {
                let mut on = cam_path.keys[i].shake.is_some();
                if ui.checkbox(&mut on, "Key phone shake")
                    .on_hover_text("iPhone look: this key's hand-held sway (blends to the next key's); off = the panel's Phone shake")
                    .changed()
                {
                    cam_path.keys[i].shake = on.then_some(settings.phone_shake);
                    cam_path.save();
                }
                if let Some(mut k) = cam_path.keys[i].shake {
                    if ui.add(egui::Slider::new(&mut k, 0.0..=2.0).step_by(0.05)).on_hover_text("This keyframe's iPhone hand-held sway: 0 = steady, 1 = as measured from a real phone, 2 = very shaky").changed() {
                        cam_path.keys[i].shake = Some(k);
                        cam_path.save();
                    }
                }
            });
        }
        if retime {
            cam_path.sort();
            cam_path.save();
        }
        if let Some((t0, t1)) = cam_path.span() {
            ui.label(format!("Shot length: {:.2} s", t1 - t0));
        }
        if !cam_path.keys.is_empty() && ui.small_button("Clear all").on_hover_text("Delete every keyframe of this camera path").clicked() {
            cam_path.keys.clear();
            cam_path.selected = None;
            cam_path.save();
        }
            });

        ui.add_space(8.0);
        ui.add_space(2.0);
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(25, 30, 38))
            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(82, 91, 103)))
            .inner_margin(egui::Margin::same(12))
            .corner_radius(egui::CornerRadius::same(16))
            .show(ui, |ui| {
        ui.heading("🎬 Render (Blender)");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut settings.tab, 0, "🎬 Video").on_hover_text("Settings for rendering the camera path as a video");
            ui.selectable_value(&mut settings.tab, 1, "📷 Photo").on_hover_text("Settings for rendering a still photo of the current view");
            ui.selectable_value(&mut settings.tab, 2, "💡 Lights").on_hover_text("Car lights: headlights, tail / brake / rain lights and flashing");
        });
        settings.photo_tab = settings.tab == 1;
        ui.add_space(4.0);
        if settings.tab == 2 {
            lights_ui(ui, settings);
        }
        if settings.tab == 1 {
            photo_settings_ui(ui, &mut settings.photo);
            ui.add_space(4.0);
            camera_shared_ui(ui, settings);
            let state = job.0.lock().unwrap().clone();
            ui.add_enabled_ui(!state.running, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("📷 Render photo of this view").on_hover_text("Render a still of exactly what the viewport shows now, with the Photo tab's settings").clicked() {
                        export_req.1 = Some(settings.photo.engine);
                    }
                });
            });
        }
        if settings.tab == 0 {
        egui::Grid::new("export_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("Resolution").on_hover_text("Video size (the portrait and square ones are for phones and social media)");
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("res")
                    .selected_text(format!("{}×{}", settings.width, settings.height))
                    .show_ui(ui, |ui| {
                        for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (1080, 1920), (1080, 1350), (1080, 1080)] {
                            if ui.selectable_label(settings.width == w && settings.height == h, format!("{w}×{h}")).clicked() {
                                settings.width = w;
                                settings.height = h;
                            }
                        }
                    }).response.on_hover_text("Video size (the portrait and square ones are for phones and social media)");
                ui.add(egui::DragValue::new(&mut settings.width).range(64..=7680).speed(8)).on_hover_text("custom width");
                ui.label("×");
                ui.add(egui::DragValue::new(&mut settings.height).range(64..=4320).speed(8)).on_hover_text("custom height");
            });
            ui.end_row();
            ui.label("Frame rate").on_hover_text("Frames per second of the video");
            ui.horizontal(|ui| {
                for f in [15, 24, 30, 60, 120, 240] {
                    ui.selectable_value(&mut settings.fps, f, format!("{f}")).on_hover_text("Frames per second of the video");
                }
            });
            ui.end_row();
            ui.label("Slow motion").on_hover_text("Slower than life, with every frame really rendered: smooth, not stretched. 4x slower also takes 4x as many frames to render");
            ui.horizontal(|ui| {
                for (k, name) in [(1, "Off"), (2, "2x"), (4, "4x"), (8, "8x")] {
                    let tip = if k == 1 { "Normal speed".to_string() } else { format!("{k}x slower: one second of the race lasts {k} seconds, {} frames of it", settings.fps * k) };
                    ui.selectable_value(&mut settings.slow, k, name).on_hover_text(tip);
                }
            });
            ui.end_row();
            ui.label("Renderer").on_hover_text("EEVEE: fast, real-time style, less realistic light. Cycles: path-traced, realistic light, reflections and smoke; much slower");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut settings.engine, export::Engine::Eevee, "EEVEE (fast)").on_hover_text("EEVEE: fast, real-time style renderer; less realistic light");
                ui.selectable_value(&mut settings.engine, export::Engine::Cycles, "Cycles (best)").on_hover_text("Cycles: path-traced, realistic light, reflections and smoke; much slower");
            });
            ui.end_row();
            ui.label("Samples").on_hover_text("How many samples each pixel gets: more = smoother and less noise, but slower");
            match settings.engine {
                export::Engine::Eevee => ui.add(egui::Slider::new(&mut settings.eevee_samples, 4..=512).logarithmic(true)).on_hover_text("EEVEE samples per frame: more = smoother edges and soft shadows, slower"),
                export::Engine::Cycles => ui.add(egui::Slider::new(&mut settings.cycles_samples, 8..=2048).logarithmic(true)).on_hover_text("Cycles samples per pixel: more = less noise, slower. With the denoiser 32–64 is usually enough"),
            };
            ui.end_row();
            ui.label("Camera look").on_hover_text(
                "How a real onboard camera records it: GoPro = wide fisheye helmet cam; TV = broadcast onboard. \
                 Both expose for the cockpit, so outside blows out like real footage.",
            );
            ui.horizontal(|ui| {
                ui.selectable_value(&mut settings.look, 0, "Clean").on_hover_text("Clean: a neutral camera, no lens effects");
                ui.selectable_value(&mut settings.look, 1, "GoPro").on_hover_text("GoPro: wide action camera: fisheye bend, punchy contrast, everything in focus, exposed for the cockpit");
                ui.selectable_value(&mut settings.look, 2, "TV onboard").on_hover_text("TV onboard: broadcast onboard camera: softer colour, compression, exposed for the cockpit");
                ui.selectable_value(&mut settings.look, 4, "iPhone")
                    .on_hover_text("filmed on a phone held in the hand: stabilised hand-held float, \
                                    vivid HDR colour, everything in focus, crisp fast shutter");
                ui.selectable_value(&mut settings.look, 3, "Custom")
                    .on_hover_text("tune every part of the look yourself (saved automatically)");
            });
            ui.end_row();
            if matches!(settings.look, 0 | 2 | 3) {
                let tip = "Onboard: the picture of a car's own camera (soft, squeezed, the road never white) like in real WEC and IMSA \
                           onboards. Trackside fan: a phone at full zoom. TV cameras stay sharp. Done after the frames, which are kept as rendered.";
                ui.label("Real camera").on_hover_text(tip);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut settings.real_camera, "on").on_hover_text(tip);
                    ui.add_enabled(settings.real_camera, egui::Slider::new(&mut settings.camera_lines, 360..=1080).step_by(12.0).suffix(" lines"))
                        .on_hover_text("How much detail the onboard camera holds. 540 looks like WEC, 360 like a rough radio link, 1080 = as sharp as rendered");
                });
                ui.end_row();
                for (name, v, tip) in [
                    ("RPM shake", &mut settings.camera_shake,
                     "The engine shakes the car's own camera faster than it takes a picture: double, shimmering edges that grow with the revs \
                      (and a little road buzz with the speed). 1 = as measured on real 720S GT3 onboards, 0 = off."),
                    ("Kerb shake", &mut settings.camera_shake_kerb,
                     "Kerbs shake the car's own camera while the picture is being read line by line: it bends, squashes and stretches. \
                      Only while a tyre is on one. 1 = as the hardest hits on real 720S GT3 onboards, 0 = off."),
                ] {
                    ui.label(name).on_hover_text(tip);
                    ui.add_enabled(settings.real_camera, egui::Slider::new(v, 0.0..=3.0).step_by(0.1).suffix("x")).on_hover_text(tip);
                    ui.end_row();
                }
            }
            if settings.look == 4 {
                ui.label("Phone shake").on_hover_text("hand-held sway of the iPhone look: 0 = steady, 1 = as measured \
                                    from a real iPhone held at a fence. Shows live in the viewport.");
                ui.add(egui::Slider::new(&mut settings.phone_shake, 0.0..=2.0).step_by(0.05))
                    .on_hover_text("hand-held sway of the iPhone look: 0 = steady, 1 = as measured \
                                    from a real iPhone held at a fence. Shows live in the viewport.");
                ui.end_row();
            }
            if settings.look == 3 {
                ui.label("");
                let changed = custom_look_ui(ui, &mut settings.custom_look);
                if changed {
                    settings.custom_look.save();
                }
                ui.end_row();
            }
            if settings.engine == export::Engine::Cycles {
                ui.label("Render on").on_hover_text(RENDER_ON_TIP);
                render_on_ui(ui, &mut settings.render_cpu);
                ui.end_row();
                ui.label("Denoise on").on_hover_text(DENOISE_ON_TIP);
                denoise_on_ui(ui, &mut settings.denoise, &mut settings.denoise_cpu, settings.speed == 2);
                ui.end_row();
                let tip = "Rendering at a smaller size and making it full size afterwards is quicker: each pixel costs the same. \
                           Needs the denoiser. Photos are always rendered in full.";
                ui.label("Speed").on_hover_text(tip);
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut settings.speed, 0, "Full").on_hover_text("Every pixel rendered. The sharpest and slowest");
                    ui.selectable_value(&mut settings.speed, 1, "Normal").on_hover_text("At 70 % size: about twice as fast as Full, and in motion hard to tell apart");
                    ui.selectable_value(&mut settings.speed, 2, "Fast").on_hover_text("At 60 % size with at most 14 samples: for checking a shot. Small lettering and leaves get soft");
                });
                ui.end_row();
            }
            ui.label("Motion blur").on_hover_text("How much moving cars and spinning wheels blur: how long the shutter stays open each frame. \
                            180° (half a frame) is the film / TV standard, 360° smears the most, off = every frame sharp. \
                            Phones in daylight are around 30–45°.");
            ui.add(
                egui::Slider::new(&mut settings.motion_blur_amount, 0.0..=1.0)
                    .step_by(0.01)
                    .custom_formatter(|v, _| if v < 0.005 { "off".into() } else { format!("{:.0}°", v * 360.0) }),
            )
            .on_hover_text("How much moving cars and spinning wheels blur: how long the shutter stays open each frame. \
                            180° (half a frame) is the film / TV standard, 360° smears the most, off = every frame sharp. \
                            Phones in daylight are around 30–45°.");
            settings.motion_blur = settings.motion_blur_amount > 0.005;
            ui.end_row();
            ui.label("Mirrors").on_hover_text("mirrors / rear-view screen of the car the camera rides in: a second render of every frame from the driver's eye. Viewport is fast and flat-lit; Cycles is slow.");
            egui::ComboBox::from_id_salt("mirrors_engine")
                .selected_text(export::MIRROR_MODES[settings.mirrors as usize % export::MIRROR_MODES.len()])
                .show_ui(ui, |ui| {
                    for (i, m) in export::MIRROR_MODES.iter().enumerate() {
                        ui.selectable_value(&mut settings.mirrors, i as u8, *m);
                    }
                })
                .response
                .on_hover_text("mirrors / rear-view screen of the car the camera rides in: a second render of every frame from the driver's eye. Viewport is fast and flat-lit; Cycles is slow.");
            ui.end_row();
            ui.label("Telemetry overlay").on_hover_text("Burn speed, gear, RPM, throttle, brake, and lap into the exported video. Requires matching replay telemetry.");
            ui.checkbox(&mut settings.telemetry_overlay, "")
                .on_hover_text("Burn speed, gear, RPM, throttle, brake, and lap into the exported video. Requires matching replay telemetry.");
            ui.end_row();
            ui.label("Aperture").on_hover_text("Lens f-stop: low = shallow focus with a blurred background, high = everything sharp");
            ui.horizontal(|ui| {
                ui.label(format!("f/{:.1}", settings.aperture_fstop));
                ui.add(egui::Slider::new(&mut settings.aperture_fstop, 0.7..=22.0).logarithmic(true)).on_hover_text("Lens f-stop: low = shallow focus with a blurred background, high = everything sharp. Keyframes with their own aperture override it");
                if ui.small_button("↺").on_hover_text("reset aperture to f/4").clicked() {
                    settings.aperture_fstop = 4.0;
                }
            });
            ui.end_row();
            ui.label("Focus").on_hover_text("track the car nearest the center of frame (click a car or the ground in the viewport to lock focus there, like tapping on a phone; Esc to clear)");
            ui.horizontal(|ui| {
                ui.checkbox(&mut settings.autofocus, "Auto").on_hover_text("track the car nearest the center of frame (click a car or the ground in the viewport to lock focus there, like tapping on a phone; Esc to clear)");
                if !settings.autofocus {
                    ui.add(egui::Slider::new(&mut settings.focus_distance, 1.0..=500.0).suffix(" m")).on_hover_text("Fixed focus distance, used when Auto is off");
                }
                if ui.small_button("↺").on_hover_text("reset focus mode and distance").clicked() {
                    settings.autofocus = true;
                    settings.focus_distance = 30.0;
                }
            });
            ui.end_row();
            ui.label("Exposure").on_hover_text("Overall brightness in stops (+1 = twice as bright, −1 = half)");
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut settings.exposure, -4.0..=4.0).step_by(0.1).suffix(" EV")).on_hover_text("Overall brightness in stops (+1 = twice as bright, −1 = half)");
                if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                    settings.exposure = 0.0;
                }
            });
            ui.end_row();
            ui.label("Sun").on_hover_text("How bright the sunlight is, in stops (higher = stronger sun and harder shadows)");
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut settings.sun_exposure, 0.0..=14.0).step_by(0.1).suffix(" EV"))
                    .on_hover_text("sun lamp exposure (Blender light normalisation off)");
                if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                    settings.sun_exposure = 9.5;
                }
            });
            ui.end_row();
            ui.label("Cars within").on_hover_text("Cars further than this from the camera aren't drawn, in the viewport and in renders \
                                (Raidillon to La Source is ~800 m). Far cars cost GPU memory.");
            ui.add(egui::Slider::new(&mut settings.car_radius, 100.0..=3000.0).suffix(" m"))
                .on_hover_text("Cars further than this from the camera aren't drawn, in the viewport and in renders \
                                (Raidillon to La Source is ~800 m). Far cars cost GPU memory.");
            ui.end_row();
            ui.label("Wind noise").on_hover_text("Wind on the camera's mic, growing with the camera's speed: best on relative, orbit and onboard cameras");
            ui.horizontal(|ui| {
                ui.checkbox(&mut settings.wind_noise, "")
                    .on_hover_text("Wind on the camera's mic, growing with the camera's speed: best on relative, orbit and onboard cameras");
                ui.add_enabled(
                    settings.wind_noise,
                    egui::Slider::new(&mut settings.wind_level, 0.1..=3.0)
                        .step_by(0.05)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                        .custom_parser(|t| t.trim_end_matches('%').trim().parse::<f64>().ok().map(|v| v / 100.0)),
                ).on_hover_text("How loud the wind on the camera mic is").on_disabled_hover_text("How loud the wind on the camera mic is");
            });
            ui.end_row();
        });
        if let Some((t0, t1)) = cam_path.span() {
            let frames = ((t1 - t0) * (settings.fps * settings.slow.max(1)) as f32).ceil() as u32 + 1;
            ui.label(egui::RichText::new(estimate::line(settings, frames)).small().weak()).on_hover_text(estimate::learned(settings));
        }

        let state = job.0.lock().unwrap().clone();
        ui.add_enabled_ui(!state.running && cam_path.keys.len() >= 2, |ui| {
            if ui.button("🎬 Export & render").on_hover_text("Export the camera path and render the video in Blender (needs at least two keyframes)").clicked() {
                export_req.0 = true;
            }
        });
        }
        let state = job.0.lock().unwrap().clone();
        if state.running || state.out_dir.is_some() {
            ui.separator();
            let frac = if state.total > 0 { state.done as f32 / state.total as f32 } else { 0.0 };
            let eta = state
                .started
                .filter(|_| state.running)
                .and_then(|_| state.left())
                .map(|l| format!(" · {} left", fmt_dur(l)))
                .unwrap_or_default();
            ui.label(format!("{}{}", state.stage, eta));
            ui.add(egui::ProgressBar::new(frac).text(format!("{}/{} frames", state.done, state.total)));
            if let Some(e) = &state.error {
                ui.colored_label(egui::Color32::LIGHT_RED, e);
            }
            ui.horizontal(|ui| {
                if state.running {
                    let label = if state.cancel { "⏳ Cancelling…" } else { "⏹ Cancel render" };
                    if ui.add_enabled(!state.cancel, egui::Button::new(label)).on_hover_text("Stop the Blender render that's running").on_disabled_hover_text("Stop the Blender render that's running").clicked() {
                        job.0.lock().unwrap().cancel = true;
                    }
                }
                if let Some(d) = &state.out_dir {
                    if ui.button("📂 Open folder").on_hover_text("Open the render's folder").clicked() {
                        let _ = std::process::Command::new("xdg-open").arg(d).spawn();
                    }
                }
                if let Some(v) = &state.video {
                    let label = if v.extension().is_some_and(|e| e == "png") { "🖼 Open photo" } else { "▶ Play video" };
                    if ui.button(label).on_hover_text("Open the finished video or photo").clicked() {
                        let _ = std::process::Command::new("xdg-open").arg(v).spawn();
                    }
                }
            });
        }
            });
        });
    });
}

/// Camera settings the photo and video share (shown on the photo tab too,
/// so photos don't need a trip to the video tab).
fn camera_shared_ui(ui: &mut egui::Ui, s: &mut export::ExportSettings) {
    egui::Grid::new("photo_camera_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        ui.label("Camera look").on_hover_text("What kind of camera the photo looks like it was taken with: Clean, GoPro, TV onboard, iPhone, or your own Custom look");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut s.look, 0, "Clean").on_hover_text("Clean: a neutral camera, no lens effects");
            ui.selectable_value(&mut s.look, 1, "GoPro").on_hover_text("GoPro: wide action camera: fisheye bend, punchy contrast, everything in focus, exposed for the cockpit");
            ui.selectable_value(&mut s.look, 2, "TV onboard").on_hover_text("TV onboard: broadcast onboard camera: softer colour, compression, exposed for the cockpit");
            ui.selectable_value(&mut s.look, 4, "iPhone").on_hover_text("iPhone: a phone held at the track: stabilised hand-held sway, bright HDR colour, everything in focus");
            ui.selectable_value(&mut s.look, 3, "Custom").on_hover_text("Custom: tune every part of the look yourself (saved automatically)");
        });
        ui.end_row();
        if s.look == 3 {
            ui.label("");
            if custom_look_ui(ui, &mut s.custom_look) {
                s.custom_look.save();
            }
            ui.end_row();
        }
        ui.label("Mirrors").on_hover_text("Car mirrors and rear-view screens: off, rendered with EEVEE, with Cycles (accurate, slower) or the fast viewport version");
        egui::ComboBox::from_id_salt("photo_mirrors")
            .selected_text(export::MIRROR_MODES[s.mirrors as usize % export::MIRROR_MODES.len()])
            .show_ui(ui, |ui| {
                for (i, m) in export::MIRROR_MODES.iter().enumerate() {
                    ui.selectable_value(&mut s.mirrors, i as u8, *m);
                }
            }).response.on_hover_text("Car mirrors and rear-view screens: off, rendered with EEVEE, with Cycles (accurate, slower) or the fast viewport version");
        ui.end_row();
    });
    ui.label(egui::RichText::new("Click a car in the view to focus on it (Esc clears). Lights are on the 💡 tab.").small().weak());
}

/// Lights tab (videos and photos): headlights, tail / brake / rain lights and
/// headlight flashing.
fn lights_ui(ui: &mut egui::Ui, s: &mut export::ExportSettings) {
    ui.checkbox(&mut s.light_sync, "🔄 Sync with replay")
        .on_hover_text("your car's headlights switch on / off and flash exactly as you did in the session (from the replay's telemetry); brake lights always follow the replay's brake");
    ui.add_space(4.0);
    egui::Grid::new("lights_grid").num_columns(3).spacing([8.0, 4.0]).show(ui, |ui| {
        let mut row = |ui: &mut egui::Ui, label: &str, v: &mut f32, tip: &str| {
            ui.label(label);
            ui.add(egui::Slider::new(v, 0.0..=4.0).step_by(0.05).suffix("×")).on_hover_text(tip);
            if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                *v = 1.0;
            }
            ui.end_row();
        };
        row(ui, "Headlights", &mut s.headlights, "beams and the lamp glass (0 = off)");
        row(ui, "Tail lights", &mut s.tail_lights, "the always-on rear lights");
        row(ui, "Brake lights", &mut s.brake_lights, "the rear lights when braking");
        ui.label("Rain light").on_hover_text("Rear rain light: on automatically when the track is wet, always on, or off");
        egui::ComboBox::from_id_salt("rain_light")
            .selected_text(export::RAIN_LIGHT_MODES[s.rain_light as usize % export::RAIN_LIGHT_MODES.len()])
            .show_ui(ui, |ui| {
                for (i, m) in export::RAIN_LIGHT_MODES.iter().enumerate() {
                    ui.selectable_value(&mut s.rain_light, i as u8, *m);
                }
            }).response.on_hover_text("Rear rain light: on automatically when the track is wet, always on, or off");
        ui.label("");
        ui.end_row();
        ui.label("Headlight flashing").on_hover_text("From replay: your car flashes where you flashed in the session (needs telemetry). Auto: flashes when closing up on a car ahead. Pulse: steady double-flash every 2 s.");
        egui::ComboBox::from_id_salt("flash_mode")
            .selected_text(export::FLASH_MODES[s.flash as usize % export::FLASH_MODES.len()])
            .show_ui(ui, |ui| {
                for (i, m) in export::FLASH_MODES.iter().enumerate() {
                    ui.selectable_value(&mut s.flash, i as u8, *m);
                }
            })
            .response
            .on_hover_text("From replay: your car flashes where you flashed in the session (needs telemetry). Auto: flashes when closing up on a car ahead. Pulse: steady double-flash every 2 s.");
        ui.checkbox(&mut s.flash_all, "all cars").on_hover_text("off: only the car the camera follows flashes");
        ui.end_row();
    });
}

/// Photo tab: its own resolution, renderer, samples, aperture and focus,
/// each with a reset button.
fn photo_settings_ui(ui: &mut egui::Ui, p: &mut export::PhotoSettings) {
    let d = export::PhotoSettings::default();
    egui::Grid::new("photo_grid").num_columns(3).spacing([8.0, 4.0]).show(ui, |ui| {
        ui.label("Resolution").on_hover_text("Photo size (pick one, or type your own below)");
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("photo_res")
                .selected_text(format!("{}×{}", p.width, p.height))
                .show_ui(ui, |ui| {
                    for (w, h) in [(1920, 1080), (2560, 1440), (3840, 2160), (5120, 2880), (1080, 1350), (1080, 1920), (2160, 2160)] {
                        if ui.selectable_label(p.width == w && p.height == h, format!("{w}×{h}")).clicked() {
                            p.width = w;
                            p.height = h;
                        }
                    }
                }).response.on_hover_text("Photo size (pick one, or type your own below)");
            ui.add(egui::DragValue::new(&mut p.width).range(64..=7680).speed(8)).on_hover_text("Photo width in pixels");
            ui.label("×").on_hover_text("Photo height in pixels");
            ui.add(egui::DragValue::new(&mut p.height).range(64..=4320).speed(8)).on_hover_text("Photo height in pixels");
        });
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.width = d.width;
            p.height = d.height;
        }
        ui.end_row();
        ui.label("Renderer").on_hover_text("EEVEE: fast, real-time style, less realistic light. Cycles: path-traced, realistic light, reflections and smoke; much slower");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut p.engine, export::Engine::Eevee, "EEVEE").on_hover_text("EEVEE: fast, real-time style renderer; less realistic light");
            ui.selectable_value(&mut p.engine, export::Engine::Cycles, "Cycles").on_hover_text("Cycles: path-traced, realistic light, reflections and smoke; much slower");
        });
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.engine = d.engine;
        }
        ui.end_row();
        ui.label("Samples").on_hover_text("How many samples each pixel gets: more = smoother and less noise, but slower");
        match p.engine {
            export::Engine::Eevee => ui.add(egui::Slider::new(&mut p.eevee_samples, 4..=1024).logarithmic(true)).on_hover_text("EEVEE samples: more = smoother edges and soft shadows, slower"),
            export::Engine::Cycles => ui.add(egui::Slider::new(&mut p.cycles_samples, 8..=4096).logarithmic(true)).on_hover_text("Cycles samples per pixel: more = less noise, slower"),
        };
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.eevee_samples = d.eevee_samples;
            p.cycles_samples = d.cycles_samples;
        }
        ui.end_row();
        if p.engine == export::Engine::Cycles {
            ui.label("Render on").on_hover_text(RENDER_ON_TIP);
            render_on_ui(ui, &mut p.render_cpu);
            if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                p.render_cpu = d.render_cpu;
            }
            ui.end_row();
            ui.label("Denoise on").on_hover_text(DENOISE_ON_TIP);
            denoise_on_ui(ui, &mut p.denoise, &mut p.denoise_cpu, false);
            if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
                p.denoise = d.denoise;
                p.denoise_cpu = d.denoise_cpu;
            }
            ui.end_row();
        }
        ui.label("Shutter").on_hover_text("How long the shutter stays open: slower shows motion blur on moving cars and wheels");
        ui.horizontal(|ui| {
            const STOPS: [f32; 14] = [0.0, 8000.0, 4000.0, 2000.0, 1000.0, 500.0, 250.0, 125.0,
                                      60.0, 30.0, 15.0, 8.0, 4.0, 2.0];
            let name = |d: f32| if d == 0.0 { "Off (frozen)".to_string() }
                else if d >= 1.0 { format!("1/{d:.0} s") } else { format!("{:.0} s", 1.0 / d) };
            let cur = if p.shutter > 0.0 { 1.0 / p.shutter } else { 0.0 };
            egui::ComboBox::from_id_salt("photo_shutter")
                .selected_text(name(cur))
                .show_ui(ui, |ui| {
                    for d in STOPS {
                        let v = if d == 0.0 { 0.0 } else { 1.0 / d };
                        ui.selectable_value(&mut p.shutter, v, name(d));
                    }
                })
                .response
                .on_hover_text("Motion blur from the cars moving while the shutter is open. \
                                1/1000 freezes a car; 1/60–1/15 blurs the wheels and fast cars.");
        });
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.shutter = d.shutter;
        }
        ui.end_row();
        ui.label("Aperture").on_hover_text("Lens f-stop: low = shallow focus with a blurred background, high = everything sharp");
        ui.horizontal(|ui| {
            ui.label(format!("f/{:.1}", p.aperture_fstop));
            ui.add(egui::Slider::new(&mut p.aperture_fstop, 0.7..=22.0).logarithmic(true).show_value(false)).on_hover_text("Lens f-stop: low = shallow focus with a blurred background, high = everything sharp");
        });
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.aperture_fstop = d.aperture_fstop;
        }
        ui.end_row();
        ui.label("Focus").on_hover_text("Autofocus: keep the car nearest the centre sharp (click a car in the viewport to lock focus on it)");
        ui.horizontal(|ui| {
            ui.checkbox(&mut p.autofocus, "Auto").on_hover_text("Autofocus: keep the car nearest the centre sharp (click a car in the viewport to lock focus on it)");
            if !p.autofocus {
                ui.add(egui::Slider::new(&mut p.focus_distance, 1.0..=500.0).suffix(" m")).on_hover_text("Fixed focus distance, used when Auto is off");
            }
        });
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.autofocus = d.autofocus;
            p.focus_distance = d.focus_distance;
        }
        ui.end_row();
        ui.label("Exposure").on_hover_text("Overall brightness in stops (+1 = twice as bright, −1 = half)");
        ui.add(egui::Slider::new(&mut p.exposure, -4.0..=4.0).step_by(0.1).suffix(" EV")).on_hover_text("Overall brightness in stops (+1 = twice as bright, −1 = half)");
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.exposure = d.exposure;
        }
        ui.end_row();
        ui.label("Sun").on_hover_text("How bright the sunlight is, in stops (higher = stronger sun and harder shadows)");
        ui.add(egui::Slider::new(&mut p.sun_exposure, 0.0..=14.0).step_by(0.1).suffix(" EV"))
            .on_hover_text("sun lamp exposure (Blender light normalisation off)");
        if ui.small_button("↺").on_hover_text("Reset to the default").clicked() {
            p.sun_exposure = d.sun_exposure;
        }
        ui.end_row();
    });
}

fn fmt_dur(secs: f32) -> String {
    let s = secs.max(0.0) as u32;
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

#[allow(clippy::too_many_arguments)]
fn run_export(
    mut req: ResMut<export::ExportRequest>,
    loaded: Option<Res<Loaded>>,
    cam_path: Res<path::CamPath>,
    rigs: Query<(&CarVis, &anim::Rig)>,
    car_models: Res<CarModels>,
    track_models: Res<TrackModels>,
    lmu: Res<LmuAssets>,
    settings: Res<export::ExportSettings>,
    job: Res<export::RenderJob>,
    sun: Query<&GlobalTransform, With<DirectionalLight>>,
    playback: Res<Playback>,
    cam_q: Query<(&Transform, &Projection), With<MainCam>>,
    cond: Res<conditions::Conditions>,
    hud: Res<dash_hud::Hud>,
    cam: Res<CamState>,
    tap: Res<focus::FocusTap>,
) {
    let photo = req.1.take();
    if !req.0 && photo.is_none() {
        return;
    }
    req.0 = false;
    let mut settings = settings.clone();
    let still = photo.and_then(|engine| {
        settings = settings.for_photo(engine);
        let (g, proj) = cam_q.single().ok()?;
        let fov = match proj {
            Projection::Perspective(p) => p.fov.to_degrees(),
            _ => 50.0,
        };
        Some((playback.t, *g, fov))
    });
    let Some(l) = loaded else { return };
    let mut models = std::collections::HashMap::new();
    let mut liveries = std::collections::HashMap::new();
    for id in l.replay.cars.keys() {
        let vehicle = l
            .replay
            .driver(*id)
            .map(|d| d.vehicle.as_str())
            .unwrap_or("");
        if let Some(v) = lmu.vehicle(vehicle) {
            // full-detail base model for Blender (its .blend has the lights) + livery
            let file = v
                .base_blend
                .clone()
                .filter(|b| std::path::Path::new(b).exists())
                .unwrap_or(v.base_glb.clone());
            models.insert(*id, (file, lmu.model_tf(v)));
            let drv = l.replay.driver(*id).map(|d| d.name.as_str()).unwrap_or("");
            let uid = l.replay.driver(*id).map(|d| d.vehicle_uid.as_str()).unwrap_or("");
            let key = lmu.livery_key(vehicle, drv, uid);
            let lj = if let Some(c) = key.strip_prefix("CUSTOM_") {
                models_dir()
                    .join(format!("lmu/custom/{c}/livery.json"))
                    .to_string_lossy()
                    .to_string()
            } else {
                lmu.vehicles
                    .get(&key)
                    .map(|x| x.livery_json.clone())
                    .unwrap_or(v.livery_json.clone())
            };
            liveries.insert(*id, (lj, v.default_livery_json.clone()));
        } else if let Some(m) = car_models.find_file(vehicle) {
            models.insert(*id, m);
        }
    }
    let camera_at = |t: f32| cams::path_pose(&cam_path, &l.replay, &l.odo, &l.tv_spots, &l.fan_spots, &l.onboards, t);
    let boards = panels::boards(&l.replay, &lmu);
    let input = export::ExportInput {
        replay: &l.replay,
        replay_name: &l.name,
        replay_path: Some(&l.path),
        odo: &l.odo,
        path: &cam_path,
        camera_at: &camera_at,
        track: l.track.as_ref(),
        track_model: lmu
            .track(&l.replay.track)
            .map(|t| {
                let f = t
                    .blend
                    .clone()
                    .filter(|b| std::path::Path::new(b).exists())
                    .unwrap_or(t.glb.clone());
                (f, Transform::default())
            })
            .or_else(|| track_models.find_file(&l.replay.track)),
        car_models: models,
        liveries,
        dash: Some((&hud.stats, &hud.car_keys)),
        boards: Some(&boards),
        rigs: rigs.iter().map(|(c, r)| (c.0, r)).collect(),
        weather: {
            let t = playback.t - l.replay.start_time;
            (cond.sky, cond.clouds(), cond.rain(), cond.elevation_deg(t))
        },
        sun_dir: sun
            .iter()
            .next()
            .map(|g| g.forward().as_vec3())
            .unwrap_or(Vec3::new(-0.5, -0.7, -0.5)),
        repo: repo_dir(),
        still,
        focus_car: tap.car,
        focus_point: tap.point,
        light_car: cam.car,
        camera_style: (cam.mode == CamMode::Fan
            || cam_path.keys.iter().any(|k| matches!(k.cam, path::KeyCam::Fan { .. })))
        .then_some("fan"),
    };
    if let Err(e) = export::export_and_render(input, &settings, &job) {
        let mut s = job.0.lock().unwrap();
        s.error = Some(e);
        s.stage = "export failed".into();
        s.out_dir = None;
    }
}

#[derive(Resource)]
struct AutoExport(bool, u32, Option<export::Engine>);

/// `--export`: once the scene is loaded and rigged, export + render the saved path, then quit.
fn auto_export(
    mut auto: ResMut<AutoExport>,
    loaded: Option<Res<Loaded>>,
    mut req: ResMut<export::ExportRequest>,
    job: Res<export::RenderJob>,
    mut exit: EventWriter<AppExit>,
    scenes: Query<&SceneRoot>,
    assets: Res<AssetServer>,
) {
    if (!auto.0 && auto.2.is_none()) || loaded.is_none() || !all_scenes_loaded(&scenes, &assets) {
        return;
    }
    auto.1 += 1;
    if auto.1 == 300 {
        if auto.2.is_some() {
            req.1 = auto.2;
        } else {
            req.0 = true;
        }
    }
    if auto.1 > 320 {
        let s = job.0.lock().unwrap();
        if !s.running {
            info!("export finished: {} {:?}", s.stage, s.error);
            exit.write(AppExit::Success);
        }
    }
}

/// Save a screenshot as plain RGB. The swapchain image carries alpha from the
/// scene (see-through materials leave alpha < 1), which viewers and ffmpeg
/// show as black holes, though it looks fine on screen.
fn save_rgb(path: impl Into<PathBuf>) -> impl FnMut(Trigger<ScreenshotCaptured>) {
    let path = path.into();
    move |trigger: Trigger<ScreenshotCaptured>| match trigger.event().0.clone().try_into_dynamic() {
        Ok(img) => {
            if let Err(e) = img.to_rgb8().save(&path) {
                error!("couldn't save {}: {e}", path.display());
            } else {
                info!("Screenshot saved to {}", path.display());
            }
        }
        Err(e) => error!("screenshot conversion failed: {e:?}"),
    }
}

/// Apply each game car's livery to its (shared) base model once the scene is in:
/// hide parts tagged lmu_default_visible=false and the livery's hide list, show
/// its show list, and swap the changed textures on per-car material copies.
#[allow(clippy::too_many_arguments)]
fn apply_liveries(
    mut commands: Commands,
    cars: Query<(Entity, &PendingLivery)>,
    children: Query<&Children>,
    names: Query<&Name>,
    extras: Query<&bevy::gltf::GltfExtras>,
    mut vis: Query<&mut Visibility>,
    mesh_mats: Query<(
        &MeshMaterial3d<StandardMaterial>,
        Option<&bevy::gltf::GltfMaterialName>,
    )>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
    mut tex_cache: ResMut<LiveryTextures>,
) {
    use bevy::image::{
        ImageAddressMode, ImageLoaderSettings, ImageSampler, ImageSamplerDescriptor,
    };
    for (car, pending) in &cars {
        // wait until the base scene has spawned its meshes
        if !children
            .iter_descendants(car)
            .any(|e| mesh_mats.contains(e))
        {
            continue;
        }
        let liv = &pending.livery;
        let show: std::collections::HashSet<&str> = liv.show.iter().map(|s| s.as_str()).collect();
        let hide: std::collections::HashSet<&str> = liv.hide.iter().map(|s| s.as_str()).collect();
        let mut copies: std::collections::HashMap<
            AssetId<StandardMaterial>,
            Handle<StandardMaterial>,
        > = default();
        for e in children.iter_descendants(car).collect::<Vec<_>>() {
            if let Ok(name) = names.get(e) {
                let n = name.as_str();
                let x = extras
                    .get(e)
                    .ok()
                    .and_then(|x| serde_json::from_str::<serde_json::Value>(&x.value).ok());
                let default_visible = x
                    .as_ref()
                    .and_then(|x| x.get("lmu_default_visible"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let rim_alt = x
                    .as_ref()
                    .and_then(|x| x.get("lmu_rim_variant"))
                    .and_then(|v| v.as_str())
                    .is_some_and(|v| v != "sharp");
                if x.is_some() || show.contains(n) || hide.contains(n) {
                    let visible =
                        (default_visible || show.contains(n)) && !hide.contains(n) && !rim_alt;
                    if let Ok(mut v) = vis.get_mut(e) {
                        *v = if visible {
                            Visibility::Inherited
                        } else {
                            Visibility::Hidden
                        };
                    } else if !visible {
                        commands.entity(e).insert(Visibility::Hidden);
                    }
                }
            }
            let Ok((mm, mname)) = mesh_mats.get(e) else {
                continue;
            };
            let Some(swaps) = mname.and_then(|m| liv.materials.get(m.0.as_str())) else {
                continue;
            };
            let id = mm.0.id();
            let handle = if let Some(h) = copies.get(&id) {
                h.clone()
            } else {
                let Some(base) = mats.get(id).cloned() else {
                    continue;
                };
                let mut m = base;
                for (role, file) in swaps {
                    // "@path": an asset path of its own (e.g. a generated number plate)
                    let path = match file.strip_prefix('@') {
                        Some(p) => p.to_string(),
                        None => format!("{}/{}", pending.dir, file),
                    };
                    let path = if path.starts_with("lmu/liveries/") { ready_made(&path) } else { path };
                    let srgb = matches!(role.as_str(), "base_color" | "emissive");
                    let h = tex_cache
                        .0
                        .entry(path.clone())
                        .or_insert_with(|| {
                            assets.load_with_settings(path, move |s: &mut ImageLoaderSettings| {
                                s.is_srgb = srgb;
                                s.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                                    address_mode_u: ImageAddressMode::Repeat,
                                    address_mode_v: ImageAddressMode::Repeat,
                                    ..ImageSamplerDescriptor::linear()
                                });
                            })
                        })
                        .clone();
                    match role.as_str() {
                        "base_color" => m.base_color_texture = Some(h),
                        "normal" => m.normal_map_texture = Some(h),
                        "emissive" => m.emissive_texture = Some(h),
                        "ao" => m.occlusion_texture = Some(h),
                        // custom liveries: finishes from the region map (G roughness, B metallic)
                        "metal_rough" => {
                            m.metallic_roughness_texture = Some(h);
                            m.metallic = 1.0;
                            m.perceptual_roughness = 1.0;
                        }
                        _ => {}
                    }
                }
                let h = mats.add(m);
                copies.insert(id, h.clone());
                h
            };
            commands.entity(e).insert(MeshMaterial3d(handle));
        }
        commands.entity(car).remove::<PendingLivery>();
    }
}

/// Game tracks have millions of triangles: drawing them into every shadow
/// cascade each frame took the live view from 60 to 7 fps. The track receives
/// shadows (cars still cast onto it) but doesn't cast its own in the live view
/// (Blender renders keep full shadows). LMU_TRACK_SHADOWS=1 turns them back on.
fn track_no_shadow(
    mut commands: Commands,
    roots: Query<Entity, With<NativeTrack>>,
    children: Query<&Children>,
    meshes: Query<Entity, (With<Mesh3d>, Without<bevy::pbr::NotShadowCaster>)>,
    fresh: Query<(), Added<Mesh3d>>,
) {
    // only when something new came in: walking the whole track every frame costs more than drawing some of it
    if fresh.is_empty() {
        return;
    }
    if std::env::var("LMU_TRACK_SHADOWS").is_ok() {
        return;
    }
    for r in &roots {
        for e in children.iter_descendants(r) {
            if meshes.contains(e) {
                commands.entity(e).insert(bevy::pbr::NotShadowCaster);
            }
        }
    }
}

const RENDER_ON_TIP: &str = "What renders the picture. The graphics card is many times faster; the processor leaves the card free \
    (for a game, or another render) and has far more memory for a very big scene";
const DENOISE_ON_TIP: &str = "What cleans up the render noise, so far fewer samples look smooth. The graphics card does it in about a second a \
    frame and needs about 1 GB of its memory; the processor takes several. If it doesn't fit on the card, the processor does it";

/// Graphics card or processor, for Cycles.
fn render_on_ui(ui: &mut egui::Ui, cpu: &mut bool) {
    ui.horizontal(|ui| {
        ui.selectable_value(cpu, false, "Graphics card").on_hover_text(RENDER_ON_TIP);
        ui.selectable_value(cpu, true, "Processor").on_hover_text(RENDER_ON_TIP);
    });
}

/// Off, graphics card or processor. `always`: this speed can't do without it.
fn denoise_on_ui(ui: &mut egui::Ui, on: &mut bool, cpu: &mut bool, always: bool) {
    let now = if !*on && !always { 0 } else if *cpu { 2 } else { 1 };
    let mut pick = now;
    ui.horizontal(|ui| {
        ui.add_enabled_ui(!always, |ui| {
            ui.selectable_value(&mut pick, 0, "Off").on_hover_text("No clean-up: the grain stays, unless there are very many samples");
        });
        ui.selectable_value(&mut pick, 1, "Graphics card").on_hover_text(DENOISE_ON_TIP);
        ui.selectable_value(&mut pick, 2, "Processor").on_hover_text(DENOISE_ON_TIP);
    });
    if pick != now {
        *on = pick != 0;
        if pick != 0 {
            *cpu = pick == 2;
        }
    }
}

/// The live view (track + grid) takes ~7 GB of the 8 GB card, so Blender
/// can't fit next to it: while a render runs, unload the studio's scene and
/// bring it back (same moment and camera) when the render is done.
#[allow(clippy::too_many_arguments)]
fn free_gpu_for_render(
    mut commands: Commands,
    job: Res<export::RenderJob>,
    loaded: Option<Res<Loaded>>,
    unloaded: Option<ResMut<Unloaded>>,
    scene: Query<Entity, With<SceneEntity>>,
    mut lmu: ResMut<LmuAssets>,
    mut tex: ResMut<LiveryTextures>,
    mut pending: ResMut<Pending>,
    mut playback: ResMut<Playback>,
    mut cam_tf: Query<&mut Transform, With<MainCam>>,
    cap: Res<Capture>,
    auto: Res<AutoExport>,
) {
    if cap.path.is_some() || std::env::var("LMU_KEEP_SCENE").is_ok() {
        return;
    }
    let running = job.0.lock().map(|s| s.running).unwrap_or(false);
    match unloaded {
        None if running => {
            let Some(l) = loaded else { return };
            commands.insert_resource(Unloaded {
                path: l.path.clone(),
                t: playback.t,
                cam: cam_tf.single().map(|t| *t).unwrap_or_default(),
                restored: false,
            });
            for e in &scene {
                // cars and their parts can both carry SceneEntity: a second
                // despawn of an already removed entity would panic
                commands.entity(e).try_despawn();
            }
            lmu.scenes.clear();
            tex.0.clear();
            commands.remove_resource::<Loaded>();
            info!("render running: studio scene unloaded to free the GPU");
        }
        Some(mut u) if !running && !u.restored => {
            if auto.0 || auto.2.is_some() {
                return; // command-line export quits anyway
            }
            pending.0 = Some(u.path.clone());
            u.restored = true;
        }
        Some(u) if u.restored && loaded.is_some() => {
            playback.t = u.t;
            playback.playing = false;
            if let Ok(mut t) = cam_tf.single_mut() {
                *t = u.cam;
            }
            commands.remove_resource::<Unloaded>();
            info!("render done: studio scene reloaded");
        }
        _ => {}
    }
}

/// While Blender renders, only redraw on input so the GPU (and its 8 GB) is
/// free for the render; full speed again when it's done.
fn idle_while_rendering(
    job: Res<export::RenderJob>,
    mut winit: ResMut<bevy::winit::WinitSettings>,
    mut was: Local<bool>,
    cap: Res<Capture>,
) {
    if cap.path.is_some() {
        return;
    }
    let running = job.0.lock().map(|s| s.running).unwrap_or(false);
    if running != *was {
        *was = running;
        *winit = if running {
            bevy::winit::WinitSettings {
                focused_mode: bevy::winit::UpdateMode::reactive_low_power(
                    std::time::Duration::from_secs(1),
                ),
                unfocused_mode: bevy::winit::UpdateMode::reactive_low_power(
                    std::time::Duration::from_secs(2),
                ),
            }
        } else {
            bevy::winit::WinitSettings::game()
        };
    }
}

/// LMU_STUDIO_FPS_LOG=1: log frame times every 2 s (for finding lag).
fn fps_log(time: Res<Time>, mut acc: Local<(f32, u32, f32)>) {
    if std::env::var("LMU_STUDIO_FPS_LOG").is_err() {
        return;
    }
    let dt = time.delta_secs();
    acc.0 += dt;
    acc.1 += 1;
    acc.2 = acc.2.max(dt);
    if acc.0 >= 2.0 {
        info!(
            "fps {:.1}  worst frame {:.0} ms",
            acc.1 as f32 / acc.0,
            acc.2 * 1000.0
        );
        *acc = (0.0, 0, 0.0);
    }
}

/// True once every spawned glTF scene (track, cars) has finished loading or failed.
fn all_scenes_loaded(scenes: &Query<&SceneRoot>, assets: &AssetServer) -> bool {
    use bevy::asset::RecursiveDependencyLoadState as S;
    scenes.iter().all(|s| {
        matches!(
            assets.get_recursive_dependency_load_state(&s.0),
            Some(S::Loaded) | Some(S::Failed(_)) | None
        )
    })
}

/// `--screenshot out.png`: wait for the scene to settle, save, quit.
/// With `--seq N`: N frames 1/30 s apart, saved as out_0000.png ...
fn capture(
    mut commands: Commands,
    mut cap: ResMut<Capture>,
    loaded: Option<Res<Loaded>>,
    mut playback: ResMut<Playback>,
    mut exit: EventWriter<AppExit>,
    scenes: Query<&SceneRoot>,
    assets: Res<AssetServer>,
) {
    let Some(path) = cap.path.clone() else { return };
    if loaded.is_none() || !all_scenes_loaded(&scenes, &assets) {
        return;
    }
    cap.frames += 1;
    let n = cap.seq.max(1);
    if cap.frames >= 600 {
        let k = (cap.frames - 600) / 4;
        let phase = (cap.frames - 600) % 4;
        if k < n {
            if phase == 0 && cap.seq > 0 {
                let fps = std::env::var("LMU_SEQ_FPS").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(30.0);
                playback.t = cap.at.unwrap_or(playback.t) + k as f32 / fps;
            }
            if phase == 2 {
                let out = if cap.seq > 0 {
                    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                    path.with_file_name(format!("{stem}_{k:04}.png"))
                } else {
                    path.clone()
                };
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_rgb(out));
            }
        } else if cap.frames >= 600 + 4 * n + 40 {
            exit.write(AppExit::Success);
        }
    }
}

/// Onboard camera tuner: nudge the current onboard view (position, angle,
/// FOV); applies to every car of the same model and is saved to
/// models/lmu/cam_tweaks.json, so Blender renders use it too.
fn onboard_tuner_ui(
    mut contexts: EguiContexts,
    mut cam: ResMut<CamState>,
    loaded: Option<ResMut<Loaded>>,
    mut store: ResMut<CamTweaks>,
) {
    if !cam.tuner {
        return;
    }
    let Some(mut l) = loaded else { return };
    let ctx = contexts.ctx_mut();
    let mut open = true;
    let mut close_save = false;
    egui::Window::new("🔧 Onboard camera tuner")
        .open(&mut open)
        .default_width(330.0)
        .resizable(false)
        .show(ctx, |ui| {
            let Some(car) = cam.car else {
                ui.label("Pick a car first.");
                return;
            };
            if cam.mode != CamMode::Onboard {
                ui.label("Switch to an onboard camera (5 / V) to tune it.");
                return;
            }
            let Some(views) = l.onboards.get(&car) else {
                ui.label("This car has no onboard views.");
                return;
            };
            if views.is_empty() {
                return;
            }
            let v = &views[cam.onboard_view as usize % views.len()];
            let (model, name, base) = (v.model.clone(), v.name.clone(), v.base);
            ui.label(egui::RichText::new(format!("{name}  —  {}", if model.is_empty() { "generic" } else { &model })).strong());
            ui.label(
                egui::RichText::new("Applies to every car of this model. Drag the numbers (Shift = fine), or type a value.")
                    .weak()
                    .small(),
            );
            let mut tw = store.t.get(&model).and_then(|m| m.get(&name)).copied().unwrap_or_default();
            let before = tw;
            egui::Grid::new("tuner").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                for (i, label) in ["← Left (m)", "↑ Up (m)", "→ Forward (m)"].iter().enumerate() {
                    ui.label(*label);
                    ui.add(egui::DragValue::new(&mut tw.pos[i]).speed(0.002).range(-3.0..=3.0).fixed_decimals(3)).on_hover_text("Move this onboard view's camera, in metres relative to the car");
                    ui.end_row();
                }
                for (i, label) in ["Pitch down (°)", "Yaw left (°)", "Roll (°)"].iter().enumerate() {
                    ui.label(*label);
                    ui.add(egui::DragValue::new(&mut tw.rot[i]).speed(0.1).range(-180.0..=180.0).fixed_decimals(1)).on_hover_text("Turn this onboard view's camera, in degrees");
                    ui.end_row();
                }
                ui.label("FOV (°)").on_hover_text("Give this onboard view its own field of view");
                ui.horizontal(|ui| {
                    let mut own = tw.fov.is_some();
                    let mut f = tw.fov.unwrap_or(base.2);
                    ui.checkbox(&mut own, "override").on_hover_text("Give this onboard view its own field of view");
                    ui.add_enabled(own, egui::DragValue::new(&mut f).speed(0.2).range(15.0..=120.0).fixed_decimals(1)).on_hover_text("This onboard view's field of view, degrees").on_disabled_hover_text("This onboard view's field of view, degrees");
                    tw.fov = own.then_some(f);
                });
                ui.end_row();
            });
            ui.label(
                egui::RichText::new(format!(
                    "game spot: left {:.3}  up {:.3}  fwd {:.3}  ·  FOV {:.0}°",
                    base.0.x, base.0.y, base.0.z, base.2
                ))
                .weak()
                .small(),
            );
            if cam.fov > 1.0 && tw.fov.is_some() {
                ui.label(egui::RichText::new("(the main FOV slider still overrides this in the viewport)").weak().small());
            }
            ui.horizontal(|ui| {
                if ui.button("↺ Reset view").on_hover_text("Undo every tweak to this view").clicked() {
                    tw = cams::Tweak::default();
                }
                if ui.add_enabled(!store.saved, egui::Button::new("💾 Save")).on_hover_text("Save the tweaked onboard views (renders use them too)").on_disabled_hover_text("Save the tweaked onboard views (renders use them too)").clicked() {
                    match cams::save_tweaks(&store.t) {
                        Ok(()) => store.saved = true,
                        Err(e) => warn!("cam tweaks: {e}"),
                    }
                }
                ui.label(if store.saved { "saved ✓" } else { "unsaved" });
            });
            if tw != before {
                store.t.entry(model.clone()).or_default().insert(name.clone(), tw);
                store.saved = false;
                for views in l.onboards.values_mut() {
                    for v in views.iter_mut().filter(|v| v.model == model && v.name == name) {
                        v.apply(Some(&tw));
                    }
                }
            }
            close_save = true;
        });
    if !open {
        cam.tuner = false;
        if close_save && !store.saved && cams::save_tweaks(&store.t).is_ok() {
            store.saved = true;
        }
    }
}

/// Camera shake settings: amplitude and frequency of the vibration, and how
/// much the driver's head moves in the cockpit. Used live and in renders.
fn shake_ui(
    mut contexts: EguiContexts,
    mut cam: ResMut<CamState>,
    export: Res<export::ExportSettings>,
    mut first: Local<bool>,
) {
    if !*first {
        *first = true;
        cam.shake_win |= std::env::var("LMU_SHAKE_OPEN").is_ok();
    }
    if !cam.shake_win {
        return;
    }
    let ctx = contexts.ctx_mut();
    let mut open = true;
    let mut s = cams::shake();
    let before = s;
    egui::Window::new("📳 Camera shake")
        .open(&mut open)
        .default_width(320.0)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new(
                    "Like a real onboard camera: it shakes on kerbs and hardly moves on the road, plus the \
                     head moving with braking and cornering in the cockpit view. The viewport shows \
                     the same shake as a render.",
                )
                .weak()
                .small(),
            );
            egui::Grid::new("shake").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Amplitude").on_hover_text("Overall strength of the onboard camera vibration (engine and road buzz)");
                ui.add(egui::Slider::new(&mut s.amp, 0.0..=8.0).step_by(0.05).suffix("×")).on_hover_text("Overall strength of the onboard camera vibration (engine and road buzz)");
                ui.end_row();
                ui.label("Frequency").on_hover_text("Main frequency of the vibration buzz");
                ui.add(egui::Slider::new(&mut s.freq, 1.0..=40.0).step_by(0.5).suffix(" Hz")).on_hover_text("Main frequency of the vibration buzz");
                ui.end_row();
                ui.label("Speed curve").on_hover_text(
                    "How the buzz (wind / road at speed) grows with speed: 0 = the same at any speed, \
                     1 = linear, 2 = with the square (default). Equal at ~200 km/h.",
                );
                ui.add(egui::Slider::new(&mut s.speed_curve, 0.0..=4.0).step_by(0.05)).on_hover_text("How the buzz grows with speed: 0 = the same at any speed, 1 = linear, 2 = squared (default)");
                ui.end_row();
                ui.label("Head movement").on_hover_text("How much the driver's head (and helmet cam) moves with the g-forces");
                ui.add(egui::Slider::new(&mut s.head, 0.0..=5.0).step_by(0.05).suffix("×")).on_hover_text("How much the driver's head (and helmet cam) moves with the g-forces");
                ui.end_row();
                ui.label("Look into corners").on_hover_text(
                    "Like VR: the driver's head turns toward the apex before the car does (cockpit / helmet cam)",
                );
                ui.add(egui::Slider::new(&mut s.look, 0.0..=2.0).step_by(0.05).suffix("×")).on_hover_text("Like VR: the head turns toward the apex before the car does");
                ui.end_row();
                ui.label("Shake type").on_hover_text("Vibration, kerb and hit shake: turn and move the camera, or only turn it");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut s.rot_only, false, "Rotate + move").on_hover_text("The shake turns and moves the camera");
                    ui.radio_value(&mut s.rot_only, true, "Rotate only").on_hover_text("The shake only turns the camera (steadier)");
                });
                ui.end_row();
                ui.label("Car hits").on_hover_text(
                    "The camera (viewport and renders) and the sound get kicked by the car body's real hits \
                     (kerb strikes, bumps, landings) when the camera rides in a car",
                );
                ui.add(egui::Slider::new(&mut s.motion, 0.0..=4.0).step_by(0.05).suffix("×")).on_hover_text("How hard real body hits (kerbs, bumps, landings) kick the camera and the sound");
                ui.end_row();
                ui.label("Handheld (trackside)").on_hover_text("Standing cameras wander and sway like a real operator's (viewport and renders)");
                ui.add(egui::Slider::new(&mut s.handheld, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("Standing trackside cameras wander and sway like a real operator's (viewport and renders)");
                ui.end_row();
                ui.label("Pan lag").on_hover_text("Renders: the pan trails the car a little and overshoots when it slows (0 = locked on)");
                ui.add(egui::Slider::new(&mut s.pan_lag, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("The pan trails the car a little and overshoots when it slows (0 = locked on)");
                ui.end_row();
                ui.label("Sparks").on_hover_text("Renders: spark bursts from under the car when it bottoms out hard at speed");
                ui.add(egui::Slider::new(&mut s.sparks, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("Spark bursts from under the car when it bottoms out hard (renders)");
                ui.end_row();
                ui.label("Kerb debris").on_hover_text("Renders: gravel / dust flicked up on hard, fast kerb strikes");
                ui.add(egui::Slider::new(&mut s.debris, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("Gravel and dust flicked up on hard, fast kerb strikes (renders)");
                ui.end_row();
                ui.label("Track rubber").on_hover_text("Renders: darker rubbered-in racing line and a band of marbles off it");
                ui.add(egui::Slider::new(&mut s.rubber, 0.0..=2.0).step_by(0.05).suffix("×")).on_hover_text("Darker rubbered-in racing line and a band of marbles off it (renders)");
                ui.end_row();
                ui.label("Gravel dust").on_hover_text("Renders: a smoke-like dust cloud when a car puts wheels in the gravel");
                ui.add(egui::Slider::new(&mut s.dust, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("Dust cloud when a car puts its wheels in the gravel (renders)");
                ui.end_row();
                ui.label("Kerbs (camera)").on_hover_text("Shake while a tyre is on a kerb, in the viewport and in renders. 1x = like real onboard footage");
                ui.add(egui::Slider::new(&mut s.kerb, 0.0..=4.0).step_by(0.05).suffix("×")).on_hover_text("Extra camera buzz while a tyre is on a kerb");
                ui.end_row();
                ui.label("Kerbs (sound)").on_hover_text("Kerb rumble in rendered videos");
                ui.add(egui::Slider::new(&mut s.kerb_sound, 0.0..=3.0).step_by(0.05).suffix("×")).on_hover_text("Kerb rumble in the rendered sound");
                ui.end_row();
                ui.label("Kerb speed curve").on_hover_text(
                    "How much speed changes kerbs (camera and sound): 0 = the same at any speed, \
                     1 = linear, 2 = with the square. Equal at ~160 km/h.",
                );
                ui.add(egui::Slider::new(&mut s.kerb_speed, 0.0..=3.0).step_by(0.05)).on_hover_text("How much speed changes kerbs (camera and sound): 0 = the same at any speed, 1 = linear, 2 = squared");
                ui.end_row();
            });
            let fps = export.fps as f32;
            if fps > 0.0 && s.freq * 1.5 > fps / 2.0 {
                ui.label(
                    egui::RichText::new(format!(
                        "⚠ At {fps:.0} fps renders can only show shake up to ~{:.0} Hz: higher turns into a slow wobble.",
                        fps / 3.0
                    ))
                    .color(egui::Color32::from_rgb(255, 190, 90))
                    .small(),
                );
            }
            ui.horizontal(|ui| {
                if ui.button("↺ Defaults").on_hover_text("Put every shake and effect setting back to default").clicked() {
                    s = cams::Shake::default();
                }
                if ui.button("Off").on_hover_text("Turn the camera vibration off").clicked() {
                    s.amp = 0.0;
                    s.head = 0.0;
                    s.look = 0.0;
                }
                if ui.button("LMU-ish strong").on_hover_text("More like a rough onboard: 3× amplitude").clicked() {
                    s = cams::Shake { amp: 3.0, freq: 14.0, head: 2.0, look: 1.3, ..s };
                }
            });
        });
    if s != before {
        cams::set_shake(s);
    }
    if !open {
        cam.shake_win = false;
    }
}


/// The custom camera look's knobs. Returns true when something changed.
fn custom_look_ui(ui: &mut egui::Ui, c: &mut export::CustomLook) -> bool {
    let before = c.clone();
    egui::CollapsingHeader::new("Custom look").default_open(true).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label("Start from").on_hover_text("Load the GoPro look's settings as a starting point");
            if ui.small_button("GoPro").on_hover_text("Load the GoPro look's settings as a starting point").clicked() {
                *c = export::CustomLook::preset(1);
            }
            if ui.small_button("TV onboard").on_hover_text("Load the TV onboard look's settings as a starting point").clicked() {
                *c = export::CustomLook::preset(2);
            }
            if ui.small_button("iPhone").on_hover_text("Load the iPhone look's settings as a starting point").clicked() {
                *c = export::CustomLook::preset(4);
            }
            if ui.small_button("Clean").on_hover_text("Load the Clean look's settings as a starting point").clicked() {
                *c = export::CustomLook::preset(0);
            }
        });
        egui::Grid::new("custom_look").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
            ui.strong("Exposure");
            ui.end_row();
            ui.label("Night").on_hover_text("extra stops at night: real onboards meter for the cockpit, so the outside blows out");
            ui.add(egui::Slider::new(&mut c.exposure_night, -2.0..=7.0).step_by(0.1).suffix(" EV")).on_hover_text("Extra stops at night: real onboards meter for the cockpit, so the outside blows out");
            ui.end_row();
            ui.label("Day").on_hover_text("Extra stops in daylight");
            ui.add(egui::Slider::new(&mut c.exposure_day, -3.0..=4.0).step_by(0.1).suffix(" EV")).on_hover_text("Extra stops in daylight");
            ui.end_row();
            ui.label("Tone mapping").on_hover_text("Standard clips highlights like a camera sensor; AgX / Filmic roll them off like a film");
            ui.horizontal(|ui| {
                for t in ["Standard", "AgX", "Filmic"] {
                    if ui.selectable_label(c.tonemap == t, t).on_hover_text("Standard clips highlights like a camera sensor; AgX and Filmic roll them off like film").clicked() {
                        c.tonemap = t.to_string();
                    }
                }
            });
            ui.end_row();
            ui.strong("Lens");
            ui.end_row();
            ui.label("Distortion").on_hover_text("barrel / fisheye bend (GoPro ≈ 0.16)");
            ui.add(egui::Slider::new(&mut c.distortion, -0.1..=0.4).step_by(0.005)).on_hover_text("Barrel / fisheye bend of the lens (GoPro ≈ 0.16, 0 = none)");
            ui.end_row();
            ui.label("Colour fringing").on_hover_text("Colour fringes toward the edges of the frame (chromatic aberration)");
            ui.add(egui::Slider::new(&mut c.dispersion, 0.0..=0.05).step_by(0.001)).on_hover_text("Colour fringes toward the edges of the frame (chromatic aberration)");
            ui.end_row();
            ui.label("Vignette").on_hover_text("dark corners (0 = off)");
            ui.add(egui::Slider::new(&mut c.vignette_deg, 0.0..=70.0).step_by(0.5).suffix("°")).on_hover_text("Dark corners (0 = off)");
            ui.end_row();
            ui.strong("Colour");
            ui.end_row();
            ui.label("Saturation").on_hover_text("Colour intensity (1 = unchanged, 0 = black and white)");
            ui.add(egui::Slider::new(&mut c.saturation, 0.0..=2.0).step_by(0.01)).on_hover_text("Colour intensity (1 = unchanged, 0 = black and white)");
            ui.end_row();
            ui.label("Contrast").on_hover_text("Contrast (0 = unchanged)");
            ui.add(egui::Slider::new(&mut c.contrast, -30.0..=40.0).step_by(0.5)).on_hover_text("Contrast (0 = unchanged)");
            ui.end_row();
            ui.label("Black level").on_hover_text("lifts what counts as black: crushes shadows like a cheap sensor");
            ui.add(egui::Slider::new(&mut c.black, 0.0..=0.05).step_by(0.001)).on_hover_text("Raises the black point: crushes the shadows like a cheap sensor");
            ui.end_row();
            ui.label("Night tint").on_hover_text("blue night white balance (0 = neutral)");
            ui.add(egui::Slider::new(&mut c.night_tint, 0.0..=2.0).step_by(0.05)).on_hover_text("Blue night-time white balance (0 = neutral)");
            ui.end_row();
            ui.strong("Sensor");
            ui.end_row();
            ui.label("Grain").on_hover_text("Sensor noise added to the video");
            ui.add(egui::Slider::new(&mut c.grain, 0..=30)).on_hover_text("Sensor noise added to the video");
            ui.end_row();
            ui.label("Sharpening").on_hover_text("Edge sharpening (phones and action cameras over-sharpen)");
            ui.add(egui::Slider::new(&mut c.sharpen, 0.0..=2.0).step_by(0.05)).on_hover_text("Edge sharpening (phones and action cameras over-sharpen)");
            ui.end_row();
            ui.strong("Compression");
            ui.end_row();
            ui.label("Bitrate").on_hover_text("fixed bitrate in Mbit/s; 0 = constant quality (CRF). Real TV onboards are ~4-8 Mbit/s");
            ui.add(egui::Slider::new(&mut c.bitrate_mbps, 0.0..=80.0).step_by(0.5).suffix(" Mbit/s")).on_hover_text("Fixed bitrate in Mbit/s; 0 = constant quality instead. Real TV onboards are about 4–8 Mbit/s");
            ui.end_row();
            if c.bitrate_mbps < 0.05 {
                ui.label("Quality (CRF)").on_hover_text("lower = better; 16-18 is visually lossless, 28+ shows blocking");
                ui.add(egui::Slider::new(&mut c.crf, 0..=45)).on_hover_text("Quality: lower = better; 16–18 looks lossless, 28+ shows blocks");
                ui.end_row();
            }
            ui.label("Encoder speed").on_hover_text("slower packs more quality into the same size");
            egui::ComboBox::from_id_salt("x264_preset").selected_text(c.x264_preset.clone()).show_ui(ui, |ui| {
                for p in ["ultrafast", "veryfast", "fast", "medium", "slow", "slower", "veryslow"] {
                    ui.selectable_value(&mut c.x264_preset, p.to_string(), p);
                }
            }).response.on_hover_text("Encoder speed: slower packs more quality into the same file size");
            ui.end_row();
            ui.label("Chroma").on_hover_text("normal video, plays everywhere");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut c.pix_fmt, "yuv420p".to_string(), "4:2:0")
                    .on_hover_text("normal video, plays everywhere");
                ui.selectable_value(&mut c.pix_fmt, "yuv444p".to_string(), "4:4:4")
                    .on_hover_text("no colour bleed on the dash text; some players can't play it");
            });
            ui.end_row();
        });
    });
    *c != before
}

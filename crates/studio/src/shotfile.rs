//! Open a render's shot.json straight to that shot: its replay, the moment,
//! the camera (and the camera path for a video), the render settings, focus
//! and sky. `lmu-studio renders/<dir>/shot.json`, or drop the file on the window.

use std::path::{Path, PathBuf};

use bevy::prelude::*;

use crate::export::{Engine, ExportSettings, MIRROR_KEYS};

pub struct ShotOpen {
    pub replay: PathBuf,
    t: f32,
    cam: [f32; 8],
    /// camera_path.json saved next to a video render
    path_keys: Option<PathBuf>,
    photo: bool,
    json: serde_json::Value,
    file: PathBuf,
}

#[derive(Resource, Default)]
pub struct PendingShot {
    pub shot: Option<ShotOpen>,
    pub err: Option<String>,
}

pub fn is_shot(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

pub fn read(file: &Path) -> Result<ShotOpen, String> {
    let file = std::fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let j: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let name = j["replay"]
        .as_str()
        .ok_or_else(|| format!("{}: not a render shot.json", file.display()))?
        .to_string();
    let dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
    let replay = [
        j["replay_path"].as_str().map(PathBuf::from),
        crate::browser::replays_dir().map(|d| d.join(&name)),
        Some(crate::repo_dir().join("Replays").join(&name)),
        Some(dir.join(&name)),
    ]
    .into_iter()
    .flatten()
    .find(|p| p.is_file())
    .ok_or_else(|| format!("replay \"{name}\" isn't in LMU's Replays folder any more"))?;
    let fps = j["fps"].as_f64().unwrap_or(30.0) as f32;
    let start = j["start_time"].as_f64().unwrap_or(0.0) as f32;
    let frames = j["camera"].as_array().map_or(0, |a| a.len());
    if frames == 0 {
        return Err(format!("{}: no camera in it", file.display()));
    }
    let dir_name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let still = j["still_frame"].as_u64().map(|s| s as usize);
    let photo = still.is_some() && (dir_name.starts_with("photo_") || j["shutter_s"].is_number() || frames < 200);
    let i = if photo { still.unwrap_or(1).saturating_sub(1).min(frames - 1) } else { 0 };
    let mut cam = [0.0f32; 8];
    for (k, v) in j["camera"][i].as_array().into_iter().flatten().take(8).enumerate() {
        cam[k] = v.as_f64().unwrap_or(0.0) as f32;
    }
    let path_keys = Some(dir.join("camera_path.json")).filter(|p| !photo && p.is_file());
    Ok(ShotOpen { replay, t: start + i as f32 / fps, cam, path_keys, photo, json: j, file })
}

#[allow(clippy::too_many_arguments)]
pub fn apply_shot(
    mut pending: ResMut<PendingShot>,
    load: Res<crate::Pending>,
    loaded: Option<Res<crate::Loaded>>,
    mut flags: ResMut<crate::UiFlags>,
    mut playback: ResMut<crate::Playback>,
    mut cam: ResMut<crate::CamState>,
    mut q: Query<&mut Transform, With<crate::MainCam>>,
    mut cam_path: ResMut<crate::path::CamPath>,
    mut settings: ResMut<ExportSettings>,
    mut tap: ResMut<crate::focus::FocusTap>,
    mut cond: Option<ResMut<crate::conditions::Conditions>>,
) {
    if let Some(e) = pending.err.take() {
        flags.error = Some(e);
    }
    // wait until its replay is the one loaded
    let (Some(l), None) = (loaded, &load.0) else { return };
    if pending.shot.as_ref().is_none_or(|s| s.replay != l.path) {
        return;
    }
    let s = pending.shot.take().unwrap();
    let c = s.cam;
    let rot = Quat::from_xyzw(c[3], c[4], c[5], c[6]).normalize();
    if let Ok(mut tf) = q.single_mut() {
        tf.translation = Vec3::new(c[0], c[1], c[2]);
        tf.rotation = rot;
    }
    let (yaw, pitch, _) = rot.to_euler(EulerRot::YXZ);
    cam.yaw = yaw;
    cam.pitch = pitch;
    if c[7] > 1.0 {
        cam.fov = c[7];
    }
    cam.mode = crate::CamMode::Free;
    if let Some(p) = &s.path_keys {
        if cam_path.load_keys(p) {
            cam.mode = crate::CamMode::Path;
        }
    }
    playback.t = s.t.clamp(l.replay.start_time, l.replay.end_time);
    playback.playing = false;

    let j = &s.json;
    let f = |k: &str| j[k].as_f64().map(|v| v as f32);
    let u = |k: &str| j[k].as_u64().map(|v| v as u32);
    let b = |k: &str| j[k].as_bool();
    let engine = match j["engine"].as_str() {
        Some("CYCLES") => Some(Engine::Cycles),
        Some(_) => Some(Engine::Eevee),
        None => None,
    };
    if s.photo {
        let p = &mut settings.photo;
        p.width = u("width").unwrap_or(p.width);
        p.height = u("height").unwrap_or(p.height);
        if let Some(e) = engine {
            p.engine = e;
            match (e, u("samples")) {
                (Engine::Cycles, Some(n)) => p.cycles_samples = n,
                (Engine::Eevee, Some(n)) => p.eevee_samples = n,
                _ => {}
            }
        }
        p.denoise = b("denoise").unwrap_or(p.denoise);
        p.denoise_cpu = b("denoise_cpu").unwrap_or(p.denoise_cpu);
        p.render_cpu = b("cycles_cpu").unwrap_or(p.render_cpu);
        p.shutter = if b("motion_blur") == Some(true) { f("shutter_s").unwrap_or(0.0) } else { 0.0 };
        p.aperture_fstop = f("aperture_fstop").unwrap_or(p.aperture_fstop);
        p.autofocus = b("autofocus").unwrap_or(p.autofocus);
        p.focus_distance = f("focus_distance").unwrap_or(p.focus_distance);
        p.exposure = f("exposure").unwrap_or(p.exposure);
        p.sun_exposure = f("sun_exposure").unwrap_or(p.sun_exposure);
        settings.photo_tab = true;
        settings.tab = 1;
    } else {
        settings.slow = u("slow").unwrap_or(1).max(1);
        settings.fps = u("fps").map(|f| f / settings.slow).unwrap_or(settings.fps);
        settings.width = u("width").unwrap_or(settings.width);
        settings.height = u("height").unwrap_or(settings.height);
        if let Some(e) = engine {
            settings.engine = e;
            match (e, u("samples")) {
                (Engine::Cycles, Some(n)) => settings.cycles_samples = n,
                (Engine::Eevee, Some(n)) => settings.eevee_samples = n,
                _ => {}
            }
        }
        settings.denoise = b("denoise").unwrap_or(settings.denoise);
        settings.denoise_cpu = b("denoise_cpu").unwrap_or(settings.denoise_cpu);
        settings.render_cpu = b("cycles_cpu").unwrap_or(settings.render_cpu);
        settings.speed = match j["speed"].as_str() {
            Some("full") => 0,
            Some("fast") => 2,
            _ => 1,
        };
        settings.motion_blur = b("motion_blur").unwrap_or(settings.motion_blur);
        settings.aperture_fstop = f("aperture_fstop").unwrap_or(settings.aperture_fstop);
        settings.autofocus = b("autofocus").unwrap_or(settings.autofocus);
        settings.focus_distance = f("focus_distance").unwrap_or(settings.focus_distance);
        settings.exposure = f("exposure").unwrap_or(settings.exposure);
        settings.sun_exposure = f("sun_exposure").unwrap_or(settings.sun_exposure);
        settings.photo_tab = false;
        settings.tab = 0;
    }
    settings.look = match j["look"].as_str() {
        Some("gopro") => 1,
        Some("tv") => 2,
        Some("custom") => 3,
        Some("iphone") => 4,
        _ => 0,
    };
    if let Some(m) = j["mirrors"].as_str().and_then(|m| MIRROR_KEYS.iter().position(|k| *k == m)) {
        settings.mirrors = m as u8;
    }
    let lights = &j["lights"];
    settings.headlights = lights["headlights"].as_f64().or(j["headlights"].as_f64()).map_or(settings.headlights, |v| v as f32);
    settings.tail_lights = lights["tail"].as_f64().map_or(settings.tail_lights, |v| v as f32);
    settings.brake_lights = lights["brake"].as_f64().map_or(settings.brake_lights, |v| v as f32);
    let point = j["focus_point"].as_array().filter(|a| a.len() == 3).map(|a| {
        Vec3::new(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32)
    });
    *tap = crate::focus::FocusTap { car: j["focus_car"].as_u64().map(|c| c as u8), point };
    if let (Some(sky), Some(cond)) = (j["sky"].as_u64(), cond.as_mut()) {
        if cond.sky != sky as usize {
            cond.sky = sky as usize;
            cond.dirty = true;
        }
    }
    info!("opened shot {} ({} at {:.2} s)", s.file.display(), if s.photo { "photo" } else { "video" }, s.t);
}

//! Export a camera path as a "shot" for offline rendering in Blender.
//!
//! The studio bakes everything per frame (camera, every car's pose, every
//! rigged part's local transform, rim blur state) into `shot.json`, writes
//! the generated track as OBJ if there's no track model, then runs
//! `blender -b --python tools/render_blender.py -- shot.json` in the
//! background. Blender renders PNG frames and ffmpeg joins them into an MP4.

use bevy::prelude::*;
use bevy::render::mesh::{Indices, VertexAttributeValues};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::track::{rot_to_bevy, to_bevy};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub enum Engine {
    #[serde(rename = "EEVEE")]
    Eevee,
    #[serde(rename = "CYCLES")]
    Cycles,
}

#[derive(Resource, Clone)]
pub struct ExportSettings {
    pub fps: u32,
    /// slow motion: this many times slower than life, every frame of it rendered (1 = normal speed)
    pub slow: u32,
    pub width: u32,
    pub height: u32,
    pub engine: Engine,
    /// samples for the chosen engine (EEVEE and Cycles keep their own)
    pub samples: u32,
    pub eevee_samples: u32,
    pub cycles_samples: u32,
    /// Cycles: OpenImageDenoise
    pub denoise: bool,
    /// Cycles: the noise filter, and the rendering itself, on the processor instead of the graphics card
    pub denoise_cpu: bool,
    pub render_cpu: bool,
    pub motion_blur: bool,
    /// video motion blur: how long the shutter is open, as a share of a frame
    /// (0.5 = the film-standard 180° shutter, 1 = 360°, 0 = off)
    pub motion_blur_amount: f32,
    /// Photo shutter speed in seconds (0 = off, no motion blur).
    pub shutter: f32,
    /// Camera depth of field controls. Focus distance is in metres.
    pub aperture_fstop: f32,
    pub autofocus: bool,
    pub focus_distance: f32,
    /// Film exposure in stops (0 = as is).
    pub exposure: f32,
    /// Sun lamp exposure in stops, with Blender's light normalisation off
    /// (9.5 looks right with the game sky).
    pub sun_exposure: f32,
    /// index into MIRROR_MODES
    pub mirrors: u8,
    /// Headlight brightness multiplier (beams and lamp glass), 1 = as tuned.
    pub headlights: f32,
    /// Lights tab: tail lights (always on) and brake lights brightness
    pub tail_lights: f32,
    pub brake_lights: f32,
    /// headlight flashing: index into FLASH_MODES
    pub flash: u8,
    /// flash on every car, not only the one the camera follows
    pub flash_all: bool,
    /// rear rain light: index into RAIN_LIGHT_MODES
    pub rain_light: u8,
    /// which settings tab is open: 0 video, 1 photo, 2 lights
    pub tab: u8,
    /// headlights of the player car follow the replay's telemetry (on/off, flashes)
    pub light_sync: bool,
    /// per-car light overrides (Lights window); other cars use the fields above
    pub car_lights: std::collections::HashMap<u8, LightSet>,
    /// Only cars that come within this distance of the camera are exported.
    pub car_radius: f32,
    /// Wind noise on the camera mic (grows with the camera's speed), and its level.
    pub wind_noise: bool,
    pub wind_level: f32,
    /// Hide the generated track / track model (cars only, e.g. for testing).
    pub preview_frames: bool,
    /// Burn a telemetry HUD into the exported video frames.
    pub telemetry_overlay: bool,
    /// camera look for renders: 0 clean, 1 GoPro (driver's eye), 2 TV onboard, 3 custom, 4 iPhone
    pub look: u8,
    /// iPhone look: how much hand-held sway (1 = as measured from a real
    /// phone, 0 = tripod-steady). Viewport preview and render alike.
    pub phone_shake: f32,
    /// Finish the frames like the camera that would really be there: a car's own soft
    /// camera onboard, a fan's phone at the fence (tools/camera_finish.py). Videos only.
    pub real_camera: bool,
    /// how hard the engine (with the road's buzz) shakes a car's own camera: 1 = as measured on real onboards (tools/camera_shake.py)
    pub camera_shake: f32,
    /// the same for kerbs
    pub camera_shake_kerb: f32,
    /// Cycles: 0 = every pixel rendered, 1 = at 70 % and made full size after, 2 = at 60 % with few samples
    pub speed: u8,
    /// how much detail a car's own camera holds, in picture lines
    pub camera_lines: u32,
    /// the knobs of the custom look (saved in models/lmu/custom_look.json)
    pub custom_look: CustomLook,
    /// Photos keep their own settings, separate from videos.
    pub photo: PhotoSettings,
    /// Which tab the render panel shows (false = video, true = photo).
    pub photo_tab: bool,
}

/// A camera look tuned by hand (render panel → Camera look → Custom). The
/// built-in GoPro / TV looks are presets of the same knobs; Blender reads it
/// as `look_params` (tools/render_blender.py: look_params / finish_look).
#[derive(Clone, PartialEq, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct CustomLook {
    /// extra exposure (stops) at night, when the camera meters for the cockpit
    pub exposure_night: f32,
    /// extra exposure (stops) in daylight
    pub exposure_day: f32,
    /// lens barrel distortion (0 = rectilinear, 0.16 = GoPro fisheye-ish)
    pub distortion: f32,
    /// colour fringing at the edges
    pub dispersion: f32,
    pub saturation: f32,
    /// Blender Bright/Contrast "Contrast" (0 = none)
    pub contrast: f32,
    /// crushed black level (0 = none)
    pub black: f32,
    /// blue night cast strength (0 = neutral white balance)
    pub night_tint: f32,
    /// Blender view transform: "Standard" clips like a real sensor, "AgX" / "Filmic" keep highlights
    pub tonemap: String,
    /// film grain / sensor noise (ffmpeg noise strength)
    pub grain: u32,
    /// vignette angle in degrees (0 = off; GoPro ~43, TV ~36)
    pub vignette_deg: f32,
    /// unsharp-mask amount (camera sharpening; 0 = off)
    pub sharpen: f32,
    /// x264 quality when no bitrate is set (lower = better; 18 ≈ visually lossless)
    pub crf: u32,
    /// fixed video bitrate in Mbit/s (0 = use CRF). Real broadcast onboards are ~4-8.
    pub bitrate_mbps: f32,
    /// x264 speed preset: slower packs more quality into the same bitrate
    pub x264_preset: String,
    /// chroma: "yuv420p" (normal, plays everywhere) or "yuv444p" (no colour bleed)
    pub pix_fmt: String,
}

impl Default for CustomLook {
    fn default() -> Self {
        Self::preset(1)
    }
}

impl CustomLook {
    /// 1 GoPro, 2 TV onboard (same numbers as LOOKS in render_blender.py), else clean
    pub fn preset(n: u8) -> Self {
        let base = Self {
            exposure_night: 0.0,
            exposure_day: 0.0,
            distortion: 0.0,
            dispersion: 0.0,
            saturation: 1.0,
            contrast: 0.0,
            black: 0.0,
            night_tint: 0.0,
            tonemap: "AgX".into(),
            grain: 0,
            vignette_deg: 0.0,
            sharpen: 0.0,
            crf: 16,
            bitrate_mbps: 0.0,
            x264_preset: "slow".into(),
            pix_fmt: "yuv420p".into(),
        };
        match n {
            1 => Self {
                exposure_night: 3.6, exposure_day: 0.5, distortion: 0.16, dispersion: 0.012, saturation: 0.9,
                contrast: 5.0, black: 0.004, night_tint: 1.0, tonemap: "Standard".into(), grain: 7,
                vignette_deg: 42.9, crf: 21, ..base
            },
            2 => Self {
                exposure_night: 4.4, exposure_day: 0.2, distortion: 0.0, dispersion: 0.0, saturation: 0.85,
                contrast: 4.0, black: 0.003, night_tint: 1.0, tonemap: "Standard".into(), grain: 4,
                vignette_deg: 36.0, crf: 27, ..base
            },
            // a phone held up at the track, graded against a real iPhone 17 Pro
            // clip: bright and airy, lifted shadows, highlights kept, moderate
            // colour, crisp over-sharpened detail, distortion corrected in the phone
            4 => Self {
                exposure_night: 2.0, exposure_day: 0.6, distortion: 0.0, dispersion: 0.002, saturation: 0.92,
                contrast: 1.0, black: 0.0, night_tint: 0.3, tonemap: "AgX".into(), grain: 3,
                vignette_deg: 0.0, sharpen: 0.45, crf: 23, ..base
            },
            _ => base,
        }
    }

    pub fn path() -> PathBuf {
        crate::models_dir().join("lmu/custom_look.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Err(e) = std::fs::write(Self::path(), serde_json::to_string_pretty(self).unwrap_or_default()) {
            warn!("custom look not saved: {e}");
        }
    }
}

#[derive(Clone)]
pub struct PhotoSettings {
    pub width: u32,
    pub height: u32,
    pub engine: Engine,
    pub eevee_samples: u32,
    pub cycles_samples: u32,
    pub denoise: bool,
    pub denoise_cpu: bool,
    pub render_cpu: bool,
    /// shutter speed in seconds, 0 = off (frozen, no motion blur)
    pub shutter: f32,
    pub aperture_fstop: f32,
    pub autofocus: bool,
    pub focus_distance: f32,
    pub exposure: f32,
    pub sun_exposure: f32,
}

impl Default for PhotoSettings {
    fn default() -> Self {
        Self {
            width: 2560,
            height: 1440,
            engine: Engine::Cycles,
            eevee_samples: 15,
            cycles_samples: 50,
            denoise: false,
            denoise_cpu: false,
            render_cpu: false,
            shutter: 0.0,
            aperture_fstop: 2.8,
            autofocus: true,
            focus_distance: 30.0,
            exposure: 0.0,
            sun_exposure: 9.5,
        }
    }
}

impl ExportSettings {
    /// These settings with the photo ones swapped in.
    pub fn for_photo(&self, engine: Engine) -> Self {
        let p = &self.photo;
        let mut s = self.clone();
        s.width = p.width;
        s.height = p.height;
        s.engine = engine;
        s.eevee_samples = p.eevee_samples;
        s.cycles_samples = p.cycles_samples;
        s.denoise = p.denoise;
        s.denoise_cpu = p.denoise_cpu;
        s.render_cpu = p.render_cpu;
        s.aperture_fstop = p.aperture_fstop;
        s.autofocus = p.autofocus;
        s.focus_distance = p.focus_distance;
        s.exposure = p.exposure;
        s.sun_exposure = p.sun_exposure;
        // blur only from the shutter speed (camera held still, cars move)
        s.shutter = p.shutter;
        s.motion_blur = p.shutter > 0.0;
        s
    }
}

/// One car's lights (Lights window).
#[derive(Clone, Copy, PartialEq, Serialize)]
pub struct LightSet {
    pub headlights: f32,
    pub tail: f32,
    pub brake: f32,
    /// index into RAIN_LIGHT_MODES
    pub rain: u8,
    /// index into FLASH_MODES
    pub flash: u8,
    pub sync: bool,
}

impl ExportSettings {
    /// The "All cars" lights.
    pub fn default_lights(&self) -> LightSet {
        LightSet {
            headlights: self.headlights,
            tail: self.tail_lights,
            brake: self.brake_lights,
            rain: self.rain_light,
            flash: self.flash,
            sync: self.light_sync,
        }
    }
    pub fn set_default_lights(&mut self, l: LightSet) {
        self.headlights = l.headlights;
        self.tail_lights = l.tail;
        self.brake_lights = l.brake;
        self.rain_light = l.rain;
        self.flash = l.flash;
        self.light_sync = l.sync;
    }
}

#[derive(Serialize)]
struct ShotCarLights {
    headlights: f32,
    tail: f32,
    brake: f32,
    rain: &'static str,
    flash: &'static str,
    sync: bool,
}

pub const FLASH_MODES: [&str; 4] = ["Off", "From replay (your flashes)", "Auto (closing on a car)", "Pulse"];
const FLASH_KEYS: [&str; 4] = ["off", "replay", "auto", "pulse"];
pub const RAIN_LIGHT_MODES: [&str; 3] = ["Auto (when wet)", "On", "Off"];
const RAIN_LIGHT_KEYS: [&str; 3] = ["auto", "on", "off"];

#[derive(Serialize)]
struct ShotLights {
    headlights: f32,
    tail: f32,
    brake: f32,
    flash: &'static str,
    /// cars that flash (empty with flash_all)
    flash_cars: Vec<u8>,
    flash_all: bool,
    rain: &'static str,
    sync: bool,
    /// per-car overrides (car id -> lights)
    per_car: std::collections::HashMap<u8, ShotCarLights>,
    /// "From replay": the player car's telemetry headlight state per frame
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_headlights: Option<(u8, Vec<f32>)>,
}

pub const MIRROR_MODES: [&str; 4] = ["Off", "EEVEE", "Cycles", "Viewport (fast)"];
pub(crate) const MIRROR_KEYS: [&str; 4] = ["off", "eevee", "cycles", "viewport"];

fn env_num(k: &str) -> Option<u32> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            fps: std::env::var("LMU_STUDIO_FPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(60),
            slow: env_num("LMU_EXPORT_SLOW").unwrap_or(1).clamp(1, 16),
            // scripted renders: LMU_EXPORT_W/H, LMU_ENGINE=cycles, LMU_CYCLES_SAMPLES, LMU_DENOISE=1
            width: env_num("LMU_EXPORT_W").unwrap_or(1920),
            height: env_num("LMU_EXPORT_H").unwrap_or(1080),
            engine: if std::env::var("LMU_ENGINE").is_ok_and(|v| v.eq_ignore_ascii_case("cycles")) {
                Engine::Cycles
            } else {
                Engine::Eevee
            },
            samples: 64,
            eevee_samples: env_num("LMU_EEVEE_SAMPLES").unwrap_or(15),
            cycles_samples: env_num("LMU_CYCLES_SAMPLES").unwrap_or(50),
            denoise: std::env::var("LMU_DENOISE").is_ok_and(|v| v == "1"),
            denoise_cpu: std::env::var("LMU_GPU_DENOISE").is_ok_and(|v| v == "0"),
            render_cpu: std::env::var("LMU_CYCLES_CPU").is_ok_and(|v| !v.is_empty()),
            motion_blur: std::env::var("LMU_MOTION_BLUR").map_or(true, |v| v != "0"),
            motion_blur_amount: std::env::var("LMU_MOTION_BLUR_AMOUNT").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5),
            shutter: 0.0,
            headlights: std::env::var("LMU_HEADLIGHTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            tail_lights: 1.0,
            brake_lights: 1.0,
            flash: 0,
            flash_all: false,
            rain_light: 0,
            tab: std::env::var("LMU_UI_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            light_sync: true,
            car_lights: Default::default(),
            mirrors: std::env::var("LMU_MIRRORS")
                .ok()
                .and_then(|v| MIRROR_KEYS.iter().position(|k| k.eq_ignore_ascii_case(&v)))
                .unwrap_or(1) as u8,
            aperture_fstop: std::env::var("LMU_APERTURE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(4.0),
            autofocus: true,
            focus_distance: 30.0,
            exposure: std::env::var("LMU_EXPOSURE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0),
            sun_exposure: 9.5,
            car_radius: std::env::var("LMU_CAR_RADIUS").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(400.0),
            // scripted renders: LMU_WIND=1.2 turns wind noise on at 120%
            wind_noise: std::env::var("LMU_WIND").ok().and_then(|v| v.parse::<f32>().ok()).is_some_and(|w| w > 0.0),
            phone_shake: std::env::var("LMU_PHONE_SHAKE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.5),
            real_camera: std::env::var("LMU_REAL_CAMERA").map_or(true, |v| v != "0"),
            camera_lines: env_num("LMU_CAMERA_LINES").unwrap_or(540),
            camera_shake_kerb: std::env::var("LMU_CAMERA_SHAKE_KERB").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0),
            camera_shake: std::env::var("LMU_CAMERA_SHAKE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0),
            speed: 1,
            wind_level: std::env::var("LMU_WIND").ok().and_then(|v| v.parse::<f32>().ok()).filter(|w| *w > 0.0).unwrap_or(1.0),
            preview_frames: false,
            telemetry_overlay: false,
            look: std::env::var("LMU_CAMLOOK")
                .ok()
                .map(|v| match v.as_str() { "gopro" => 1, "tv" => 2, "custom" => 3, "iphone" => 4, _ => 0 })
                .unwrap_or(0),
            custom_look: CustomLook::load(),
            photo: PhotoSettings::default(),
            photo_tab: false,
        }
    }
}

#[derive(Default, Clone)]
pub struct JobState {
    pub running: bool,
    pub stage: String,
    pub done: u32,
    pub total: u32,
    pub out_dir: Option<PathBuf>,
    pub video: Option<PathBuf>,
    pub error: Option<String>,
    pub started: Option<std::time::Instant>,
    /// Set by the Cancel button; the watcher thread stops Blender.
    pub cancel: bool,
    /// Samples done / total in the frame being rendered (from Blender's log).
    pub sample: Option<(u32, u32)>,
    /// Newest finished image (frame or photo), for the live preview.
    pub preview: Option<PathBuf>,
    /// Mirror pre-pass: (done, total, seconds) while it runs.
    pub mirror: Option<(u32, u32, f32)>,
    /// Seconds spent on the frames rendered so far (Blender's own clock,
    /// from the first frame: scene build and mirrors don't count).
    pub frame_secs: f32,
    /// Seconds left, as Blender last worked it out (tools/render_eta.py), and when that was.
    pub eta: Option<(f32, std::time::Instant)>,
}

impl JobState {
    /// Seconds left now.
    pub fn left(&self) -> Option<f32> {
        if let Some((l, at)) = self.eta {
            return Some((l - at.elapsed().as_secs_f32()).max(1.0));
        }
        (self.done > 0 && self.frame_secs > 0.0)
            .then(|| self.frame_secs / self.done as f32 * self.total.saturating_sub(self.done) as f32)
    }
}

/// Shared with the Blender reader thread.
#[derive(Resource, Default, Clone)]
pub struct RenderJob(pub Arc<Mutex<JobState>>);

/// Set by the UI; picked up by the export system. `.1`: render a single
/// photo of the current view with this engine instead of the camera path.
#[derive(Resource, Default)]
pub struct ExportRequest(pub bool, pub Option<Engine>);

// ------------------------------------------------------------- shot format

#[derive(Serialize)]
struct Tf {
    pos: [f32; 3],
    rot: [f32; 4],
    scale: [f32; 3],
}

impl From<Transform> for Tf {
    fn from(t: Transform) -> Self {
        Self {
            pos: t.translation.to_array(),
            rot: t.rotation.to_array(),
            scale: t.scale.to_array(),
        }
    }
}

#[derive(Serialize)]
struct ShotTrack {
    /// Whole-track glTF model (absolute path) and its placement, if any.
    model: Option<String>,
    transform: Option<Tf>,
    /// Generated track as OBJ (absolute path) when there's no model.
    obj: Option<String>,
}

#[derive(Serialize)]
struct ShotCar {
    id: u8,
    name: String,
    number: String,
    team: String,
    vehicle: String,
    model: Option<String>,
    model_transform: Option<Tf>,
    livery: Option<String>,
    default_livery: Option<String>,
    color: [f32; 3],
    nodes: Vec<String>,
    sharp_rims: Vec<String>,
    blur_rims: Vec<String>,
    /// Per frame: the brake pedal 0..1, for brake lights / disc glow.
    brake: Vec<f32>,
    /// Per frame, left front, right front, left rear, right rear: how far each wheel sits above its modelled place (m) ...
    wheel_up: Vec<[f32; 4]>,
    /// ... and how fast it turns (rad/s)
    wheel_speed: Vec<[f32; 4]>,
    /// Bursts of the driver aids: [seconds into the shot, seconds long, 1 = ABS / 2 = traction control]
    aids: Vec<[f32; 3]>,
    /// Per frame: [rpm (0 = unknown), throttle 0..1, speed m/s] for engine audio.
    engine: Vec<[f32; 3]>,
    /// Per frame: null when the car isn't on track, else
    /// [px,py,pz, qx,qy,qz,qw, fast, then per node: tx,ty,tz, qx,qy,qz,qw, sx,sy,sz].
    frames: Vec<Option<Vec<f32>>>,
    /// Photo mode only: the car's last HISTORY_S seconds at 30 fps up to the
    /// photo's moment ([px,py,pz, qx,qy,qz,qw] or null), so tyre smoke and
    /// skid marks that built up before the shot can be simulated.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    history: Vec<Option<[f32; 7]>>,
    /// Per frame: hide the driver's helmet (camera is in this car's cockpit).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    hide_helmet: Vec<bool>,
    /// The driver's hands follow the steering wheel (see hands.rs).
    #[serde(skip_serializing_if = "Option::is_none")]
    hands: Option<ShotHands>,
    /// the entry's race number drawn on a plate texture (replaces the
    /// placeholder "397" plate of player liveries)
    #[serde(skip_serializing_if = "Option::is_none")]
    plate: Option<String>,
    /// the LED panels on its sides (panels.rs)
    #[serde(skip_serializing_if = "Option::is_none")]
    panel: Option<crate::panels::ShotPanel>,
    /// live dash screen values (only for cars the camera rides in)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    dash: Vec<ShotDash>,
    /// Per frame: the driver's head (helmet) pose about the neck, car space
    /// (Bevy): [ox,oy,oz, qx,qy,qz,qw] (see head.rs / cams::head_pose).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    head: Vec<[f32; 7]>,
}

#[derive(Serialize)]
struct ShotDash {
    /// layout key = screen material name (tools/dash_layouts.json)
    key: String,
    /// per frame: field -> (text, rgb)
    frames: Vec<std::collections::HashMap<&'static str, (String, [u8; 3])>>,
}

#[derive(Serialize)]
struct ShotHands {
    /// driver mesh node names
    driver: Vec<String>,
    /// steering hub and column axis, car space (Bevy)
    hub: [f32; 3],
    axis: [f32; 3],
    rim: f32,
    /// per frame: wheel angle (radians about the axis)
    steer: Vec<f32>,
}

#[derive(Serialize)]
struct Shot<'a> {
    version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    replay_path: Option<String>,
    replay: String,
    track_name: String,
    /// frames per second of the replay's time: slow motion has more of them than the video plays
    fps: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    slow: Option<u32>,
    width: u32,
    height: u32,
    engine: Engine,
    samples: u32,
    denoise: bool,
    denoise_cpu: bool,
    cycles_cpu: bool,
    /// what the studio said it would take, seconds
    #[serde(skip_serializing_if = "Option::is_none")]
    expected_s: Option<f32>,
    motion_blur: bool,
    /// video shutter as a share of a frame (motion blur amount)
    #[serde(skip_serializing_if = "Option::is_none")]
    shutter_frac: Option<f32>,
    /// Photo shutter speed in seconds (motion blur spans it, centred on the moment).
    #[serde(skip_serializing_if = "Option::is_none")]
    shutter_s: Option<f32>,
    aperture_fstop: f32,
    autofocus: bool,
    focus_distance: f32,
    exposure: f32,
    sun_exposure: f32,
    /// wind noise level for the audio (0 = off)
    wind_noise: f32,
    /// kerb rumble strength and speed curve exponent relative to the game's own (Shake window)
    kerb_sound: f32,
    kerb_speed_exp: f32,
    /// "Cars within" (m): Blender draws cars out to this far from the camera
    car_radius: f32,
    /// iPhone look's hand-held sway strength
    phone_shake: f32,
    /// Per frame, videos: how much smoke or dust is in the picture, 0..1 (estimate.rs), for the time left
    #[serde(skip_serializing_if = "Vec::is_empty")]
    smoke: Vec<f32>,
    real_camera: bool,
    camera_shake: f32,
    camera_shake_kerb: f32,
    speed: &'static str,
    camera_lines: u32,
    /// per frame, when keys set their own (blended key to key): lens f-stop
    #[serde(skip_serializing_if = "Vec::is_empty")]
    aperture_frames: Vec<f32>,
    /// per frame, when keys set their own: iPhone-look sway strength
    #[serde(skip_serializing_if = "Vec::is_empty")]
    phone_shake_frames: Vec<f32>,
    preview: bool,
    out_dir: String,
    frame_count: usize,
    start_time: f32,
    /// Direction sunlight travels (Bevy space: Y up, -Z forward).
    sun_dir: [f32; 3],
    /// LMU sky step (0 clear .. 10 storm), cloud cover and rain 0..1, sun elevation (deg)
    sky: usize,
    clouds: f32,
    rain: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    wetness: Option<f32>,
    sun_elevation: f32,
    track: ShotTrack,
    /// Per frame: [px,py,pz, qx,qy,qz,qw, vertical fov degrees] (Bevy space).
    camera: Vec<[f32; 8]>,
    cars: &'a [ShotCar],
    /// Photo mode: render only this frame (1-based) to photo.png.
    still_frame: Option<usize>,
    /// "clean" | "gopro" | "tv": lens, tone mapping and grade of a real onboard camera
    look: &'static str,
    /// the custom look's knobs (only with look = "custom")
    #[serde(skip_serializing_if = "Option::is_none")]
    look_params: Option<CustomLook>,
    /// cockpit track-map sticker for this track (trackmap.rs)
    #[serde(skip_serializing_if = "Option::is_none")]
    trackmap: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    camera_style: Option<&'static str>,
    /// "off" | "eevee" | "cycles" | "viewport": how the mirrors are rendered
    mirrors: &'static str,
    headlights: f32,
    lights: ShotLights,
    #[serde(skip_serializing_if = "Option::is_none")]
    focus_car: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    focus_point: Option<[f32; 3]>,
    /// Per-video-frame [speed km/h, rpm, gear, throttle %, brake %, steering %, lap, lap elapsed seconds].
    #[serde(skip_serializing_if = "Option::is_none")]
    telemetry_hud: Option<Vec<[f32; 8]>>,
}

/// Everything the export needs from the app, gathered by the caller.
pub struct ExportInput<'a> {
    pub replay: &'a vcr::Replay,
    pub replay_name: &'a str,
    /// the replay file, so the shot.json can reopen it
    pub replay_path: Option<&'a Path>,
    pub odo: &'a crate::anim::Odometers,
    pub path: &'a crate::path::CamPath,
    /// Camera at a replay time (path incl. live TV / onboard / chase keys).
    pub camera_at: &'a dyn Fn(f32) -> Option<(Vec3, Quat, f32)>,
    pub track: Option<&'a crate::track::TrackModel>,
    pub track_model: Option<(String, Transform)>,
    /// car id -> (model file, model transform)
    pub car_models: std::collections::HashMap<u8, (String, Transform)>,
    /// car id -> (livery.json, the base model's default livery.json) for game cars
    pub liveries: std::collections::HashMap<u8, (String, Option<String>)>,
    pub rigs: std::collections::HashMap<u8, &'a crate::anim::Rig>,
    pub sun_dir: Vec3,
    /// weather: (LMU sky index, cloud cover 0..1, rain 0..1, sun elevation degrees)
    pub weather: (usize, f32, f32, f32),
    pub repo: PathBuf,
    /// Photo mode: (replay time, camera transform, vertical fov degrees).
    pub still: Option<(f32, Transform, f32)>,
    /// tap to focus: keep this car / point sharp (None = autofocus setting)
    pub focus_car: Option<u8>,
    pub focus_point: Option<Vec3>,
    /// what the cars' LED panels say
    pub boards: Option<&'a crate::panels::Boards>,
    /// the car the camera follows (headlight flashing default)
    pub light_car: Option<u8>,
    /// "fan": trackside handheld telephoto (catch fence, shallow focus, pan blur)
    pub camera_style: Option<&'static str>,
    /// dash screens: per-car lap/gear stats and car id -> layout key
    pub dash: Option<(
        &'a std::collections::HashMap<u8, crate::dash_hud::CarStats>,
        &'a std::collections::HashMap<u8, Vec<String>>,
    )>,
}

/// Photo mode: seconds of each car's lead-up exported for tyre smoke / skid marks.
const PHOTO_HISTORY_S: f32 = 6.0;

pub fn export_and_render(
    input: ExportInput,
    settings: &ExportSettings,
    job: &RenderJob,
) -> Result<PathBuf, String> {
    let photo = input.still.is_some();
    // Photo shutter: render at a finer frame rate so the shutter spans
    // `steps` frames; `still_k` frames each side of the moment.
    let shutter = (photo && settings.motion_blur && settings.shutter > 0.0).then_some(settings.shutter);
    let (fps, still_k) = match shutter {
        Some(sh) => {
            // ~40 wheel turns a second flat out: keep each step under ~1/4 turn
            let steps = (sh * 40.0 * 4.0).ceil().clamp(4.0, 64.0);
            let f = ((steps / sh).ceil() as u32).clamp(settings.fps, 24000);
            (f, ((sh * f as f32) / 2.0).ceil() as usize + 1)
        }
        None if photo => (settings.fps, 1),
        None => (settings.fps * settings.slow.max(1), 1),
    };
    let stem = Path::new(input.replay_name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stamp = chrono_like_stamp();
    let out_dir = input.repo.join("renders").join(format!(
        "{}{}_{stamp}",
        if photo { "photo_" } else { "" },
        sanitize(&stem)
    ));

    let (times, camera): (Vec<f32>, Vec<[f32; 8]>) = if let Some((t, tf, fov)) = input.still {
        // frames around the moment so motion blur has something to work with;
        // with a shutter speed they're spaced finely enough that a spinning
        // wheel turns well under a quarter turn per step
        let dt = 1.0 / fps as f32;
        let (p, r) = (tf.translation, tf.rotation);
        let c = [p.x, p.y, p.z, r.x, r.y, r.z, r.w, fov];
        let times: Vec<f32> = (0..2 * still_k + 1)
            .map(|i| t + (i as f32 - still_k as f32) * dt)
            .collect();
        let m = times.len();
        (times, vec![c; m])
    } else {
        let (t0, t1) = input
            .path
            .span()
            .ok_or("add at least two keyframes first")?;
        if input.path.keys.len() < 2 || t1 - t0 < 0.05 {
            return Err("add at least two keyframes at different times".into());
        }
        // LMU_EXPORT_SPAN="260.3,267": only this part of the video (replay seconds)
        let span: Vec<f32> = std::env::var("LMU_EXPORT_SPAN")
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default();
        let (t0, t1) = if span.len() == 2 && span[1] > span[0] { (span[0], span[1]) } else { (t0, t1) };
        let n = ((t1 - t0) * fps as f32).ceil() as usize + 1;
        let times: Vec<f32> = (0..n)
            .map(|i| t0 + i as f32 / fps as f32)
            .collect();
        let camera = times
            .iter()
            .map(|&t| {
                let (p, r, f) = (input.camera_at)(t).or_else(|| input.path.sample(t)).unwrap();
                [p.x, p.y, p.z, r.x, r.y, r.z, r.w, f]
            })
            .collect();
        (times, camera)
    };
    let n = times.len();
    let t0 = times[0];
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let mut cars = Vec::new();
    for (id, car) in &input.replay.cars {
        // Keep only cars that get near the camera at some point.
        let near = times.iter().enumerate().step_by(5).any(|(i, &t)| {
            car.state_at(t).is_some_and(|s| {
                to_bevy(s.pos).distance(Vec3::new(camera[i][0], camera[i][1], camera[i][2]))
                    < settings.car_radius
            })
        });
        if !near {
            continue;
        }
        let drv = input.replay.driver(*id);
        let rig = input.rigs.get(id).copied();
        let frames = times
            .iter()
            .map(|&t| {
                let s = car.state_at(t)?;
                let p = to_bevy(s.pos);
                let q = rot_to_bevy(s.rot) * crate::anim::body_tilt(car, input.odo, t);
                let mut v = vec![p.x, p.y, p.z, q.x, q.y, q.z, q.w];
                if let Some(rig) = rig {
                    let (poses, fast) = crate::anim::pose(rig, car, input.odo, t);
                    v.push(if fast { 1.0 } else { 0.0 });
                    for tf in poses {
                        v.extend(tf.translation.to_array());
                        v.extend(tf.rotation.to_array());
                        v.extend(tf.scale.to_array());
                    }
                } else {
                    v.push(0.0);
                }
                Some(v)
            })
            .collect();
        let brake: Vec<f32> = times
            .iter()
            .map(|&t| {
                if car.state_at(t).is_some_and(|s| s.wheel != [0; 4]) {
                    return car.state_at(t).map_or(0.0, |s| s.brake);
                }
                let sp = |t: f32| {
                    let (a, b) = (car.state_at(t - 0.05), car.state_at(t + 0.05));
                    match (a, b) {
                        (Some(a), Some(b)) => Some(to_bevy(a.pos).distance(to_bevy(b.pos)) / 0.1),
                        _ => None,
                    }
                };
                match (sp(t - 0.1), sp(t + 0.1)) {
                    // m/s^2 of slowing down: brake lights from ~4, full at 15
                    (Some(a), Some(b)) => (((a - b) / 0.2 - 4.0) / 11.0).clamp(0.0, 1.0),
                    _ => 0.0,
                }
            })
            .collect();
        let engine: Vec<[f32; 3]> = times
            .iter()
            .map(|&t| {
                match (
                    car.state_at(t),
                    car.state_at(t - 0.05),
                    car.state_at(t + 0.05),
                ) {
                    (Some(s), Some(a), Some(b)) => {
                        let v = to_bevy(a.pos).distance(to_bevy(b.pos)) / 0.1;
                        [s.rpm, s.throttle, if v < 150.0 { v } else { 0.0 }]
                    }
                    (Some(s), _, _) => [s.rpm, s.throttle, 0.0],
                    _ => [0.0, 0.0, 0.0],
                }
            })
            .collect();
        let team = drv.map(|d| d.team.clone()).unwrap_or_default();
        let c = crate::team_color(&team).to_srgba();
        let model = input.car_models.get(id);
        cars.push(ShotCar {
            id: *id,
            name: drv.map(|d| d.name.clone()).unwrap_or_default(),
            number: drv.map(|d| d.number.clone()).unwrap_or_default(),
            team,
            vehicle: drv.map(|d| d.vehicle.clone()).unwrap_or_default(),
            model: model.map(|(f, _)| f.clone()),
            model_transform: model.map(|(_, t)| (*t).into()),
            livery: input.liveries.get(id).map(|l| l.0.clone()),
            default_livery: input.liveries.get(id).and_then(|l| l.1.clone()),
            color: [c.red, c.green, c.blue],
            nodes: rig
                .map(|r| r.nodes.iter().map(|n| n.name.clone()).collect())
                .unwrap_or_default(),
            // without blur rims there's nothing to swap: leave the sharp ones alone
            sharp_rims: rig
                .filter(|r| !r.blur_names.is_empty())
                .map(|r| r.sharp_names.clone())
                .unwrap_or_default(),
            blur_rims: rig.map(|r| r.blur_names.clone()).unwrap_or_default(),
            brake,
            wheel_up: match rig {
                Some(r) => times.iter().map(|&t| car.state_at(t).map_or([0.0; 4], |s| crate::anim::wheels_up(&r.susp, &s))).collect(),
                None => Vec::new(),
            },
            aids: {
                let (t0, t1) = (times[0], times[n - 1]);
                let s = &car.samples;
                let (a, b) = (s.partition_point(|x| x.t < t0), s.partition_point(|x| x.t <= t1));
                let mut out: Vec<[f32; 3]> = Vec::new();
                for kind in [1u8, 2] {
                    let mut on: Option<f32> = None;
                    for x in &s[a..b] {
                        match (x.aids & kind != 0, on) {
                            (true, None) => on = Some(x.t),
                            (false, Some(from)) => {
                                out.push([from - t0, x.t - from, kind as f32]);
                                on = None;
                            }
                            _ => {}
                        }
                    }
                    if let Some(from) = on {
                        out.push([from - t0, (t1 - from).max(0.02), kind as f32]);
                    }
                }
                out
            },
            wheel_speed: times.iter().map(|&t| car.state_at(t).map_or([0.0; 4], |s| s.wheel.map(|w| w as f32 / 16.0))).collect(),
            engine,
            frames,
            history: match input.still {
                Some((ts, _, _)) => (0..=(PHOTO_HISTORY_S * 30.0) as i32)
                    .map(|i| {
                        let t = ts - PHOTO_HISTORY_S + i as f32 / 30.0;
                        car.state_at(t).map(|st| {
                            let p = to_bevy(st.pos);
                            let q = rot_to_bevy(st.rot);
                            [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                        })
                    })
                    .collect(),
                None => Vec::new(),
            },
            hide_helmet: {
                let h: Vec<bool> = times
                    .iter()
                    .map(|&t| {
                        input.still.is_none()
                            && input.path.segment(t).is_some_and(|i| {
                                matches!(input.path.keys[i].cam, crate::path::KeyCam::Onboard { car, view: 0 } if car == *id)
                            })
                    })
                    .collect();
                if h.iter().any(|x| *x) { h } else { Vec::new() }
            },
            dash: input
                .dash
                .and_then(|(stats, keys)| {
                    let keys = keys.get(id)?;
                    // only when the camera sits inside this car at some point
                    let inside = times.iter().zip(camera.iter()).any(|(&t, c)| {
                        car.state_at(t)
                            .is_some_and(|s| to_bevy(s.pos).distance(Vec3::new(c[0], c[1], c[2])) < 3.0)
                    });
                    if !inside {
                        return None;
                    }
                    let blank = std::collections::HashMap::new();
                    let frames: Vec<_> = times
                        .iter()
                        .map(|&t| {
                            crate::dash_hud::values(input.replay, input.odo, stats, *id, t)
                                .map(|v| v.0)
                                .unwrap_or_else(|| blank.clone())
                        })
                        .collect();
                    Some(keys.iter().map(|k| ShotDash { key: k.clone(), frames: frames.clone() }).collect())
                })
                .unwrap_or_default(),
            plate: drv
                .and_then(|d| crate::plates::plate_file(&d.number))
                .map(|p| p.to_string_lossy().to_string()),
            panel: input.boards.zip(input.dash).and_then(|(b, (stats, _))| crate::panels::for_shot(b, stats, *id, &times)),
            hands: rig.filter(|r| !r.driver_names.is_empty()).and_then(|r| {
                let w = r.nodes.iter().find(|n| matches!(n.part, crate::anim::Part::SteeringWheel))?;
                Some(ShotHands {
                    driver: r.driver_names.clone(),
                    hub: w.car_pos.to_array(),
                    axis: w.axis.normalize_or(Vec3::Z).to_array(),
                    rim: 0.16,
                    steer: times.iter().map(|&t| crate::anim::steer_wheel_angle(&r.susp, car, t)).collect(),
                })
            }),
            head: if rig.is_some_and(|r| !r.helmet.is_empty()) {
                times
                    .iter()
                    .map(|&t| {
                        let (o, q) = crate::cams::head_pose(input.replay, *id, t, 1.0, crate::head::LOOK, Some(*id));
                        [o.x, o.y, o.z, q.x, q.y, q.z, q.w]
                    })
                    .collect()
            } else {
                Vec::new()
            },
        });
    }

    let track = match (&input.track_model, input.track) {
        (Some((file, tf)), _) => ShotTrack {
            model: Some(file.clone()),
            transform: Some((*tf).into()),
            obj: None,
        },
        (None, Some(tm)) => {
            let obj = out_dir.join("track.obj");
            write_track_obj(tm, &obj).map_err(|e| format!("writing track: {e}"))?;
            ShotTrack {
                model: None,
                transform: None,
                obj: Some(obj.to_string_lossy().into_owned()),
            }
        }
        _ => ShotTrack {
            model: None,
            transform: None,
            obj: None,
        },
    };

    let smoke = if photo {
        Vec::new()
    } else {
        crate::estimate::smoke(
            input.replay,
            &|t| {
                let i = ((t - times[0]) * fps as f32).round().max(0.0) as usize;
                let c = camera[i.min(n - 1)];
                Some((Vec3::new(c[0], c[1], c[2]), Quat::from_xyzw(c[3], c[4], c[5], c[6]), c[7]))
            },
            &times,
        )
    };
    let expected = crate::estimate::total(settings, n as u32, &smoke, crate::estimate::rides(input.path)).0;
    let shot = Shot {
        version: 1,
        replay: input.replay_name.to_string(),
        replay_path: input.replay_path.map(|p| p.to_string_lossy().into_owned()),
        track_name: input.replay.track.location.clone(),
        fps,
        slow: (!photo && settings.slow > 1).then_some(settings.slow),
        width: settings.width,
        height: settings.height,
        engine: settings.engine,
        samples: match settings.engine {
            Engine::Eevee => settings.eevee_samples,
            Engine::Cycles => settings.cycles_samples,
        },
        denoise: settings.denoise,
        denoise_cpu: settings.denoise_cpu,
        cycles_cpu: settings.render_cpu,
        expected_s: (!photo).then_some(expected.round()),
        motion_blur: settings.motion_blur && (photo || settings.motion_blur_amount > 0.005),
        shutter_frac: (!photo).then_some(settings.motion_blur_amount),
        shutter_s: shutter,
        aperture_fstop: settings.aperture_fstop,
        exposure: settings.exposure,
        sun_exposure: settings.sun_exposure,
        wind_noise: if settings.wind_noise { settings.wind_level } else { 0.0 },
        kerb_sound: crate::cams::shake().kerb_sound,
        // the game's kerb sound already grows with speed: 1 = as the game
        kerb_speed_exp: crate::cams::shake().kerb_speed - 1.0,
        car_radius: settings.car_radius,
        phone_shake: settings.phone_shake,
        smoke: smoke.iter().map(|x| (x * 100.0).round() / 100.0).collect(),
        real_camera: settings.real_camera && !photo,
        speed: if photo { "full" } else { ["full", "normal", "fast"][settings.speed.min(2) as usize] },
        camera_lines: settings.camera_lines,
        camera_shake: settings.camera_shake,
        camera_shake_kerb: settings.camera_shake_kerb,
        aperture_frames: if !photo && input.path.has_param(|k| k.aperture) {
            times.iter().map(|&t| input.path.param_at(t, |k| k.aperture, settings.aperture_fstop)).collect()
        } else {
            Vec::new()
        },
        phone_shake_frames: if !photo && input.path.has_param(|k| k.shake) {
            times.iter().map(|&t| input.path.param_at(t, |k| k.shake, settings.phone_shake)).collect()
        } else {
            Vec::new()
        },
        autofocus: settings.autofocus,
        focus_distance: settings.focus_distance,
        preview: settings.preview_frames,
        out_dir: out_dir.to_string_lossy().into_owned(),
        frame_count: n,
        start_time: t0,
        sun_dir: input.sun_dir.to_array(),
        sky: input.weather.0,
        clouds: input.weather.1,
        rain: input.weather.2,
        // water on the track from the player's telemetry (spray, wet look)
        wetness: crate::dash_hud::telemetry_wetness(t0),
        sun_elevation: input.weather.3,
        track,
        camera,
        cars: &cars,
        still_frame: photo.then_some(still_k + 1),
        look: match settings.look { 1 => "gopro", 2 => "tv", 3 => "custom", 4 => "iphone", _ => "clean" },
        look_params: (settings.look == 3).then(|| settings.custom_look.clone()),
        trackmap: {
            let p = input.repo.join("models/lmu/trackmaps").join(format!("{stem}.png"));
            p.exists().then(|| p.to_string_lossy().into_owned())
        },
        camera_style: input.camera_style,
        mirrors: MIRROR_KEYS[settings.mirrors as usize % MIRROR_KEYS.len()],
        headlights: settings.headlights,
        lights: ShotLights {
            headlights: settings.headlights,
            tail: settings.tail_lights,
            brake: settings.brake_lights,
            flash: FLASH_KEYS[settings.flash as usize % FLASH_KEYS.len()],
            flash_cars: input.light_car.into_iter().collect(),
            flash_all: settings.flash_all,
            rain: RAIN_LIGHT_KEYS[settings.rain_light as usize % RAIN_LIGHT_KEYS.len()],
            sync: settings.light_sync,
            per_car: settings
                .car_lights
                .iter()
                .map(|(id, l)| {
                    (*id, ShotCarLights {
                        headlights: l.headlights,
                        tail: l.tail,
                        brake: l.brake,
                        rain: RAIN_LIGHT_KEYS[l.rain as usize % RAIN_LIGHT_KEYS.len()],
                        flash: FLASH_KEYS[l.flash as usize % FLASH_KEYS.len()],
                        sync: l.sync,
                    })
                })
                .collect(),
            replay_headlights: (settings.flash == 1
                || settings.light_sync
                || settings.car_lights.values().any(|l| l.flash == 1 || l.sync))
                .then(|| crate::dash_hud::telemetry_channel("headlights", &times))
                .flatten(),
        },
        focus_car: input.focus_car,
        focus_point: input.focus_point.map(|p| p.to_array()),
        telemetry_hud: (!photo && settings.telemetry_overlay)
            .then(|| crate::dash_hud::telemetry_hud_frames(&times))
            .flatten(),
    };
    let shot_path = out_dir.join("shot.json");
    let text = serde_json::to_string(&shot).map_err(|e| e.to_string())?;
    std::fs::write(&shot_path, text).map_err(|e| e.to_string())?;
    // Keep the camera path next to the render so the shot can be redone.
    if let Some(p) = &input.path.file {
        let _ = std::fs::copy(p, out_dir.join("camera_path.json"));
    }
    info!(
        "exported {} frames, {} cars to {}",
        n,
        cars.len(),
        shot_path.display()
    );

    launch_blender(
        &input.repo,
        &shot_path,
        &out_dir,
        if photo { 1 } else { n as u32 },
        job,
    )?;
    if !photo {
        job.0.lock().unwrap().eta = Some((expected, std::time::Instant::now()));
    }
    Ok(out_dir)
}

/// AMD's smaller RX 6000 cards (6600, 6700 …) run the 6800's programs, but the noise filter only knows the 6800: told
/// the card is one, it runs there too instead of on the processor (0.15 s against 1 s for a small picture).
fn card_alias() -> Option<(&'static str, &'static str)> {
    let nodes = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
    nodes
        .flatten()
        .filter_map(|n| std::fs::read_to_string(n.path().join("properties")).ok())
        .filter_map(|t| t.lines().find_map(|l| l.strip_prefix("gfx_target_version ")?.trim().parse::<u32>().ok()))
        .any(|v| (100_301..=100_399).contains(&v))
        .then_some(("HSA_OVERRIDE_GFX_VERSION", "10.3.0"))
}

fn launch_blender(
    repo: &Path,
    shot: &Path,
    out_dir: &Path,
    total: u32,
    job: &RenderJob,
) -> Result<(), String> {
    let script = repo.join("tools").join("render_blender.py");
    if !script.exists() {
        return Err(format!("missing {}", script.display()));
    }
    let blender = std::env::var("BLENDER").unwrap_or_else(|_| find_blender().map_or("blender".into(), |b| b.to_string_lossy().into_owned()));
    // Run Blender in its own memory scope: started from the studio it would
    // otherwise share the studio's cap (the system then killed the studio, and
    // the render with it).
    let systemd = std::process::Command::new("systemd-run")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let mut cmd = if systemd {
        let uid = std::process::Command::new("id")
            .arg("-u")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "1000".into());
        let rt = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| format!("/run/user/{uid}"));
        let mut c = std::process::Command::new("systemd-run");
        c.env("XDG_RUNTIME_DIR", &rt)
            .env(
                "DBUS_SESSION_BUS_ADDRESS",
                std::env::var("DBUS_SESSION_BUS_ADDRESS")
                    .unwrap_or_else(|_| format!("unix:path={rt}/bus")),
            )
            .args(["--user", "--scope", "--quiet", "-p"])
            .arg(format!(
                "MemoryMax={}",
                std::env::var("LMU_BLENDER_MEM")
                    .unwrap_or_else(|_| format!("{:.0}G", crate::settings::AppSettings::load().blender_mem_gb))
            ))
            .args(["nice", "-n", "10"])
            // line-buffered stdout, so the "Sample n/m" progress reaches the log live
            .args(if std::path::Path::new("/usr/bin/stdbuf").exists() { vec!["stdbuf", "-oL"] } else { vec![] })
            .arg(&blender);
        c
    } else {
        std::process::Command::new(&blender)
    };
    // ⚙ Settings: trees, backdrop, texture cap (an LMU_* already set in the
    // studio's own environment wins)
    let mut envs = crate::settings::AppSettings::load().render_env();
    envs.extend(crate::sound::SoundSettings::load().render_env());
    envs.extend(crate::life::LifeSettings::load().render_env());
    envs.extend(card_alias().map(|(k, v)| (k, v.to_string())));
    for (k, v) in envs {
        if std::env::var(k).is_err() {
            cmd.env(k, v);
        }
    }
    let mut child = cmd
        .arg("-b")
        .arg("--factory-startup")
        .arg("--python")
        .arg(&script)
        .arg("--")
        .arg(shot)
        .stdout(
            std::fs::File::create(out_dir.join("blender_stdout.log"))
                .map(std::process::Stdio::from)
                .unwrap_or_else(|_| std::process::Stdio::null()),
        )
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn()
        .map_err(|e| format!("couldn't start {blender}: {e}"))?;

    {
        let mut s = job.0.lock().unwrap();
        *s = JobState {
            running: true,
            stage: "starting Blender".into(),
            total,
            out_dir: Some(out_dir.to_path_buf()),
            started: Some(std::time::Instant::now()),
            ..default()
        };
    }
    // Blender writes progress.log itself (so it survives the studio closing);
    // follow that file.
    let progress = out_dir.join("progress.log");
    let stdout_log = out_dir.join("blender_stdout.log");
    let frames_dir = out_dir.join("frames");
    let photo_png = out_dir.join("photo.png");
    let state = job.0.clone();
    let pgid = child.id();
    std::thread::spawn(move || {
        let mut seen = 0usize;
        let mut cancelled_at: Option<std::time::Instant> = None;
        loop {
            // Cancel: stop the whole Blender process group (systemd-run, nice
            // and Blender share it), politely first, then hard after 3 s.
            if state.lock().unwrap().cancel {
                let sig = match cancelled_at {
                    None => {
                        cancelled_at = Some(std::time::Instant::now());
                        Some("-TERM")
                    }
                    Some(t) if t.elapsed().as_secs() >= 3 => Some("-KILL"),
                    _ => None,
                };
                if let Some(sig) = sig {
                    let _ = std::process::Command::new("kill")
                        .args([sig, "--", &format!("-{pgid}")])
                        .status();
                }
            }
            let finished = matches!(child.try_wait(), Ok(Some(_)) | Err(_));
            if let Ok(text) = std::fs::read_to_string(&progress) {
                let mut s = state.lock().unwrap();
                for line in text.lines().skip(seen) {
                    seen += 1;
                    if let Some(rest) = line.strip_prefix("STUDIO_STAGE ") {
                        s.stage = rest.to_string();
                    } else if let Some(rest) = line.strip_prefix("STUDIO_MIRROR ") {
                        let v: Vec<f32> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                        if v.len() >= 3 {
                            s.mirror = Some((v[0] as u32, v[1] as u32, v[2]));
                        }
                    } else if let Some(rest) = line.strip_prefix("STUDIO_FRAME ") {
                        let mut it = rest.split_whitespace();
                        s.done = it.next().and_then(|v| v.parse().ok()).unwrap_or(s.done);
                        s.frame_secs = it.nth(1).and_then(|v| v.parse().ok()).unwrap_or(s.frame_secs);
                        s.mirror = None;
                        s.stage = "rendering".into();
                    } else if let Some(rest) = line.strip_prefix("STUDIO_LEFT ") {
                        s.eta = rest.trim().parse().ok().map(|l| (l, std::time::Instant::now()));
                    } else if let Some(rest) = line.strip_prefix("STUDIO_VIDEO ") {
                        s.video = Some(PathBuf::from(rest.trim()));
                    } else if let Some(rest) = line.strip_prefix("STUDIO_ERROR ") {
                        s.error = Some(rest.to_string());
                    }
                }
            }
            // live progress: samples in the current frame + newest image
            let sample = last_sample(&stdout_log);
            let quick = frames_dir.with_file_name("preview.png");
            let preview = newest_png(&frames_dir)
                .or_else(|| photo_png.exists().then(|| photo_png.clone()))
                .or_else(|| quick.exists().then_some(quick));
            {
                let mut s = state.lock().unwrap();
                if sample.is_some() {
                    s.sample = sample;
                }
                if preview.is_some() {
                    s.preview = preview;
                }
            }
            if finished {
                let ok = matches!(child.try_wait(), Ok(Some(st)) if st.success());
                // cancelled: make a video of the frames finished so far
                let partial = state.lock().unwrap().cancel && !frames_dir.with_file_name("photo.png").exists();
                let mut partial_video = None;
                if partial {
                    state.lock().unwrap().stage = "making a video of the frames done".into();
                    let script = frames_dir
                        .parent()
                        .and_then(|d| d.parent())
                        .and_then(|d| d.parent())
                        .map(|repo| repo.join("tools/partial_video.py"));
                    if let (Some(script), Some(dir)) = (script, frames_dir.parent()) {
                        if let Ok(o) = std::process::Command::new("python3").arg(&script).arg(dir).output() {
                            let text = String::from_utf8_lossy(&o.stdout);
                            partial_video = text
                                .lines()
                                .find_map(|l| l.strip_prefix("STUDIO_VIDEO "))
                                .map(|p| PathBuf::from(p.trim()));
                        }
                    }
                }
                let mut s = state.lock().unwrap();
                s.running = false;
                if s.cancel {
                    s.stage = if partial_video.is_some() {
                        "cancelled: video of the frames done".into()
                    } else {
                        "cancelled".into()
                    };
                    if partial_video.is_some() {
                        s.video = partial_video;
                    }
                    s.error = None;
                } else if ok && s.error.is_none() {
                    s.stage = "done".into();
                } else {
                    s.stage = "failed".into();
                    if s.error.is_none() {
                        s.error = Some("Blender stopped early (see blender_stdout.log)".into());
                    }
                }
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
    Ok(())
}

/// "Sample 64/185" (Cycles) or "Rendering 12 / 64 samples" (EEVEE) from the
/// end of Blender's log.
fn last_sample(log: &Path) -> Option<(u32, u32)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(log).ok()?;
    let len = f.metadata().ok()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(4096))).ok()?;
    let mut buf = String::new();
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).ok()?;
    buf.push_str(&String::from_utf8_lossy(&bytes));
    let parse = |s: &str| -> Option<(u32, u32)> {
        let (a, b) = s.split_once('/')?;
        let a: u32 = a.trim().rsplit(' ').next()?.parse().ok()?;
        let b: u32 = b.trim().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
        (b > 0).then_some((a.min(b), b))
    };
    for line in buf.lines().rev() {
        if let Some(i) = line.rfind("Sample ") {
            if let Some(v) = parse(&line[i + 7..]) {
                return Some(v);
            }
        }
        if let Some(i) = line.find("Rendering ") {
            if line.contains("samples") {
                if let Some(v) = parse(&line[i + 10..]) {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn newest_png(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "png"))
        // (a few frames from later on are rendered first: the newest isn't the highest number)
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}

/// Newest portable Blender in ~/opt/blender-*/ (official builds have EEVEE
/// Next, OpenImageDenoise and GPU Cycles), else the one on PATH.
pub(crate) fn find_blender() -> Option<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_default();
    let mut found: Vec<(Vec<u32>, PathBuf)> = std::fs::read_dir(Path::new(&home).join("opt"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let ver = name
                .strip_prefix("blender-")?
                .split('-')
                .next()?
                .to_string();
            let v: Vec<u32> = ver.split('.').filter_map(|x| x.parse().ok()).collect();
            let bin = e.path().join("blender");
            bin.exists().then_some((v, bin))
        })
        .collect();
    found.sort();
    // Steam's Blender (keeps itself up to date) when there's no portable one
    let steam = Path::new(&home).join(".steam/debian-installation/steamapps/common/Blender/blender");
    found
        .pop()
        .map(|(_, p)| p)
        .or_else(|| steam.exists().then_some(steam))
        .or_else(|| std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join("blender")).find(|b| b.is_file()))
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn chrono_like_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

/// Writes the generated track (asphalt, lines, kerbs, grass, barriers, terrain)
/// as OBJ + MTL in Bevy space (Y up); Blender imports it with Y-up conversion.
fn write_track_obj(tm: &crate::track::TrackModel, path: &Path) -> std::io::Result<()> {
    let meshes = crate::track::meshes(tm);
    let mut parts: Vec<(&str, Vec<Mesh>)> = vec![
        ("asphalt", vec![meshes.asphalt]),
        ("paint", {
            let mut v = meshes.lines;
            v.push(meshes.start_line);
            v
        }),
        ("kerb", meshes.kerbs),
        ("grass", meshes.grass),
        ("barrier", meshes.barriers),
    ];
    parts.push(("terrain", vec![crate::track::terrain(tm, 900.0, 15.0)]));

    let mtl_path = path.with_extension("mtl");
    let mut mtl = std::fs::File::create(&mtl_path)?;
    for (name, kd) in [
        ("asphalt", [0.10, 0.10, 0.11]),
        ("paint", [0.85, 0.85, 0.85]),
        ("kerb", [0.8, 0.8, 0.8]),
        ("grass", [0.16, 0.33, 0.10]),
        ("barrier", [0.6, 0.62, 0.65]),
        ("terrain", [0.20, 0.32, 0.13]),
    ] {
        writeln!(mtl, "newmtl {name}\nKd {} {} {}\n", kd[0], kd[1], kd[2])?;
    }

    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "mtllib {}",
        mtl_path.file_name().unwrap().to_string_lossy()
    )?;
    let mut base = 1u32;
    for (name, list) in parts {
        writeln!(f, "o {name}\nusemtl {name}")?;
        for m in list {
            let Some(VertexAttributeValues::Float32x3(pos)) = m.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            let cols = match m.attribute(Mesh::ATTRIBUTE_COLOR) {
                Some(VertexAttributeValues::Float32x4(c)) => Some(c),
                _ => None,
            };
            for (i, p) in pos.iter().enumerate() {
                match cols {
                    Some(c) => writeln!(
                        f,
                        "v {} {} {} {} {} {}",
                        p[0], p[1], p[2], c[i][0], c[i][1], c[i][2]
                    )?,
                    None => writeln!(f, "v {} {} {}", p[0], p[1], p[2])?,
                }
            }
            if let Some(Indices::U32(idx)) = m.indices() {
                for t in idx.chunks_exact(3) {
                    writeln!(f, "f {} {} {}", base + t[0], base + t[1], base + t[2])?;
                }
            }
            base += pos.len() as u32;
        }
    }
    Ok(())
}

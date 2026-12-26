//! Live cameras that follow a car, worked out from replay time alone so the
//! same shot comes out in the viewport, in path previews and in exports.

use crate::anim;
use crate::path::KeyCam;
use crate::track::{rot_to_bevy, to_bevy};
use bevy::prelude::*;

/// Onboard views: name, eye position in the car's frame (nose +Z, up +Y,
/// left +X, origin at the replay reference point ~0.35 m above the road),
/// where it looks (car frame), vertical FOV.
pub const ONBOARD: [(&str, [f32; 3], [f32; 3], f32); 7] = [
    ("Cockpit", [0.3, 0.74, -0.3], [0.0, -0.05, 1.0], 64.0),
    ("T-cam", [0.0, 0.92, -0.55], [0.0, -0.08, 1.0], 58.0),
    ("Bonnet", [0.0, 0.55, 1.0], [0.0, -0.04, 1.0], 58.0),
    ("Front wing", [0.0, -0.12, 2.2], [0.0, 0.0, 1.0], 62.0),
    ("Rear wing (back)", [0.0, 0.8, -2.3], [0.0, -0.1, -1.0], 60.0),
    ("Side pod", [1.12, 0.05, 0.55], [-0.08, 0.0, 1.0], 62.0),
    ("Rear wheel (back)", [1.1, 0.0, -1.2], [-0.1, 0.02, -1.0], 62.0),
];

/// A car's onboard cameras from the game (tools/index_cams.py -> models/lmu/cams.json).
#[derive(serde::Deserialize, Clone)]
pub struct CamView {
    pub id: String,
    pub name: String,
    pub pos: [f32; 3],
    pub ori: [f32; 3],
    pub fov: f32,
}

#[derive(serde::Deserialize, Clone)]
pub struct CarCams {
    /// cockpitinfo Eyepoint: the cockpit (and nose) view only
    pub eye: [f32; 3],
    /// cockpitinfo CameraTarget: "base for all other views"
    #[serde(default)]
    pub target: Option<[f32; 3]>,
    /// cockpitinfo CockpitVibrationMag
    #[serde(default)]
    pub vib: Option<f32>,
    pub views: Vec<CamView>,
}

/// The player's own cockpit view settings (UserData/player/Settings.JSON):
/// vertical FOV for the cockpit and seat adjustments.
#[derive(Clone, Copy, Default, Debug)]
pub struct PlayerCam {
    pub fov: Option<f32>,
    /// Cockpit Vibration Mult1 (position) / Mult2 (orientation), Head Physics
    pub vib_mult: [f32; 2],
    pub head_physics: f32,
    /// metres: forward (+) / back, up (+) / down
    pub seat_fwd: f32,
    pub seat_up: f32,
    /// degrees
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
}

impl PlayerCam {
    pub fn load() -> Self {
        let path = dirs_lmu().join("UserData/player/Settings.JSON");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        // the keys live in some section of the file: search them all
        let find = |key: &str| -> Option<f32> {
            fn walk(v: &serde_json::Value, key: &str) -> Option<f64> {
                match v {
                    serde_json::Value::Object(m) => m
                        .get(key)
                        .and_then(|x| x.as_f64())
                        .or_else(|| m.values().find_map(|x| walk(x, key))),
                    _ => None,
                }
            }
            walk(&v, key).map(|x| x as f32)
        };
        let fov = find("Vertical FOV Degrees").filter(|f| *f > 10.0 && (*f - 9.0).abs() > 0.01);
        Self {
            fov,
            vib_mult: [
                find("Cockpit Vibration Mult1").unwrap_or(1.0),
                find("Cockpit Vibration Mult2").unwrap_or(1.0),
            ],
            head_physics: find("Head Physics").unwrap_or(0.04),
            seat_fwd: find("Seat Adjustment Horizontal").unwrap_or(0.0),
            seat_up: find("Seat Adjustment Vertical").unwrap_or(0.0),
            pitch: find("Seat Pitch").unwrap_or(0.0),
            yaw: find("Seat Yaw").unwrap_or(0.0),
            roll: find("Seat Roll").unwrap_or(0.0),
        }
    }
}

fn dirs_lmu() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    std::path::PathBuf::from(std::env::var("LMU_DIR").unwrap_or(format!(
        "{home}/.steam/debian-installation/steamapps/common/Le Mans Ultimate"
    )))
}

/// An onboard camera in our car frame (nose +Z, left +X, up +Y).
#[derive(Clone)]
pub struct OnboardView {
    pub name: String,
    pub eye: Vec3,
    pub look: Quat,
    pub fov: f32,
    /// the camera as the game (or the generic set) has it, before tuning
    pub base: (Vec3, Quat, f32),
    /// car model the view belongs to: tweaks are saved per model
    pub model: String,
    /// cockpit vibration magnitude (cockpitinfo CockpitVibrationMag x the
    /// player's Cockpit Vibration Mult): [position m, orientation rad]
    pub vib: [f32; 2],
    /// head physics fraction (cockpit view only; 0 for other cameras)
    pub head: f32,
}

/// Camera shake settings (the 📳 Shake window), saved in models/lmu/shake.json.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Shake {
    /// amplitude multiplier on the game's vibration (0 = off)
    pub amp: f32,
    /// main frequency (Hz)
    pub freq: f32,
    /// head movement with braking / cornering (cockpit), multiplier
    pub head: f32,
    /// VR-style: the head turns to look into corners before the car does
    #[serde(default = "look_default")]
    pub look: f32,
    /// how the speed buzz grows with speed: 0 = the same at any speed,
    /// 1 = linear, 2 = with the square (the old fixed curve); equal at ~200 km/h
    #[serde(default = "speed_curve_default")]
    pub speed_curve: f32,
    /// vibration / kerb / hit shake turns the camera only (no position shake)
    #[serde(default)]
    pub rot_only: bool,
    /// kicks from the car body's real hits (kerb strikes, bumps; renders), multiplier
    #[serde(default = "look_default")]
    pub motion: f32,
    /// renders: trackside cameras sway like a real operator's (multiplier)
    #[serde(default = "look_default")]
    pub handheld: f32,
    /// renders: the operator's pan lags the car and overshoots (multiplier, 0 = off)
    #[serde(default = "look_default")]
    pub pan_lag: f32,
    /// renders: spark bursts when cars bottom out (multiplier, 0 = off)
    #[serde(default = "look_default")]
    pub sparks: f32,
    /// renders: gravel / dust flicks on hard kerb strikes (multiplier, 0 = off)
    #[serde(default = "look_default")]
    pub debris: f32,
    /// renders: rubbered racing line + marbles (multiplier, 0 = off)
    #[serde(default = "look_default")]
    pub rubber: f32,
    /// renders: dust cloud when a car runs through gravel (multiplier, 0 = off)
    #[serde(default = "look_default")]
    pub dust: f32,
    /// extra buzz while a tyre is on a kerb (camera), multiplier
    #[serde(default = "look_default")]
    pub kerb: f32,
    /// kerb rumble in the rendered sound, multiplier
    #[serde(default = "look_default")]
    pub kerb_sound: f32,
    /// how kerbs grow with speed: 0 = the same at any speed, 1 = linear,
    /// 2 = with the square (around 160 km/h they're equal)
    #[serde(default = "look_default")]
    pub kerb_speed: f32,
}

fn look_default() -> f32 {
    1.0
}

fn speed_curve_default() -> f32 {
    2.0
}

/// Triangles on the ground plane (x, z), in 2 m cells.
type Ground = std::collections::HashMap<(i32, i32), Vec<[Vec2; 3]>>;
static KERBS: std::sync::RwLock<Option<Ground>> = std::sync::RwLock::new(None);
/// gravel and sand (where cars throw up dust)
static LOOSE: std::sync::RwLock<Option<Ground>> = std::sync::RwLock::new(None);

/// Kerbs of a game track (their meshes aren't kept in memory): models/lmu/tracks/<location>.kerbs,
/// written by tools/kerb_tris.py.
pub fn load_kerbs(location: &str) -> usize {
    load_ground(location, "kerbs", &KERBS)
}

/// Its gravel traps and sand, from <location>.loose.
pub fn load_loose(location: &str) -> usize {
    load_ground(location, "loose", &LOOSE)
}

fn load_ground(location: &str, kind: &str, into: &std::sync::RwLock<Option<Ground>>) -> usize {
    let f = crate::models_dir().join(format!("lmu/tracks/{location}.{kind}"));
    if !f.exists() {
        let script = crate::models_dir().join("../tools/kerb_tris.py");
        let _ = std::process::Command::new("python3").arg(script).arg(location).status();
    }
    let v: Vec<f32> = std::fs::read(&f)
        .unwrap_or_default()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let tris = v.chunks_exact(6).map(|t| [Vec2::new(t[0], t[1]), Vec2::new(t[2], t[3]), Vec2::new(t[4], t[5])]);
    *into.write().unwrap() = Some(grid(tris));
    v.len() / 6
}

/// Kerbs of a track model that isn't the game's.
pub fn set_kerbs(tris: &[[Vec3; 3]]) {
    *KERBS.write().unwrap() = Some(grid(tris.iter().map(|t| t.map(|v| Vec2::new(v.x, v.z)))));
    *LOOSE.write().unwrap() = None;
}

fn grid(tris: impl Iterator<Item = [Vec2; 3]>) -> Ground {
    let mut g = Ground::default();
    for p in tris {
        let lo = p[0].min(p[1]).min(p[2]);
        let hi = p[0].max(p[1]).max(p[2]);
        if (hi - lo).max_element() > 60.0 {
            continue;
        }
        for x in (lo.x / 2.0).floor() as i32..=(hi.x / 2.0).floor() as i32 {
            for z in (lo.y / 2.0).floor() as i32..=(hi.y / 2.0).floor() as i32 {
                g.entry((x, z)).or_default().push(p);
            }
        }
    }
    g
}

/// Is ground point `p` (x, z) on that kind of ground?
fn on_ground(ground: &std::sync::RwLock<Option<Ground>>, p: Vec2) -> bool {
    let g = ground.read().unwrap();
    let Some(g) = g.as_ref() else { return false };
    let Some(ts) = g.get(&((p.x / 2.0).floor() as i32, (p.y / 2.0).floor() as i32)) else { return false };
    ts.iter().any(|t| {
        let s = |a: Vec2, b: Vec2| (b - a).perp_dot(p - a);
        let (d0, d1, d2) = (s(t[0], t[1]), s(t[1], t[2]), s(t[2], t[0]));
        (d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0) || (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0)
    })
}

/// Tyre contact patches (right, forward) in metres.
const WHEEL_SPOTS: [(f32, f32); 4] = [(0.95, 1.35), (-0.95, 1.35), (0.95, -1.3), (-0.95, -1.3)];

/// How many tyres of car `id` are on a kerb at `t`.
pub fn tyres_on_kerb(replay: &vcr::Replay, id: u8, t: f32) -> usize {
    tyres_on(&KERBS, replay, id, t)
}

/// ... and how many in gravel or sand.
pub fn tyres_on_loose(replay: &vcr::Replay, id: u8, t: f32) -> usize {
    tyres_on(&LOOSE, replay, id, t)
}

fn tyres_on(ground: &std::sync::RwLock<Option<Ground>>, replay: &vcr::Replay, id: u8, t: f32) -> usize {
    let Some(car) = replay.cars.get(&id) else { return 0 };
    let (Some(a), Some(b), Some(s)) = (car.state_at(t - 0.05), car.state_at(t + 0.05), car.state_at(t)) else { return 0 };
    let v = to_bevy(b.pos) - to_bevy(a.pos);
    let fwd = Vec2::new(v.x, v.z).normalize_or_zero();
    if fwd == Vec2::ZERO {
        return 0;
    }
    let right = Vec2::new(-fwd.y, fwd.x);
    let c = to_bevy(s.pos);
    let c = Vec2::new(c.x, c.z);
    WHEEL_SPOTS.iter().filter(|(r, f)| on_ground(ground, c + right * *r + fwd * *f)).count()
}

impl Default for Shake {
    fn default() -> Self {
        Self { amp: 1.0, freq: 14.0, head: 1.0, look: 1.0, speed_curve: 2.0, rot_only: false, motion: 1.0, handheld: 1.0, pan_lag: 1.0, sparks: 1.0, debris: 1.0, rubber: 1.0, dust: 1.0, kerb: 1.0, kerb_sound: 1.0, kerb_speed: 1.0 }
    }
}

static SHAKE: std::sync::RwLock<Option<Shake>> = std::sync::RwLock::new(None);

fn shake_path() -> std::path::PathBuf {
    crate::models_dir().join("lmu/shake.json")
}

pub fn shake() -> Shake {
    if let Some(s) = *SHAKE.read().unwrap() {
        return s;
    }
    let s: Shake = std::fs::read_to_string(shake_path())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    *SHAKE.write().unwrap() = Some(s);
    s
}

pub fn set_shake(s: Shake) {
    *SHAKE.write().unwrap() = Some(s);
    let _ = std::fs::write(shake_path(), serde_json::to_string_pretty(&s).unwrap_or_default());
}

/// Hand tuning of an onboard view (the camera tuner, models/lmu/cam_tweaks.json):
/// offset in the car frame (m: left, up, forward), extra rotation (degrees:
/// pitch, yaw, roll) and an optional FOV.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Default, PartialEq, Debug)]
pub struct Tweak {
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov: Option<f32>,
}

/// car model -> view name -> tweak
pub type Tweaks = std::collections::HashMap<String, std::collections::HashMap<String, Tweak>>;

pub fn tweaks_path() -> std::path::PathBuf {
    crate::models_dir().join("lmu/cam_tweaks.json")
}

pub fn load_tweaks() -> Tweaks {
    std::fs::read_to_string(tweaks_path())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_tweaks(t: &Tweaks) -> std::io::Result<()> {
    // drop untouched entries so the file stays readable
    let mut t = t.clone();
    for m in t.values_mut() {
        m.retain(|_, w| *w != Tweak::default());
    }
    t.retain(|_, m| !m.is_empty());
    std::fs::write(tweaks_path(), serde_json::to_string_pretty(&t).unwrap_or_default())
}

impl OnboardView {
    pub fn apply(&mut self, tw: Option<&Tweak>) {
        let w = tw.copied().unwrap_or_default();
        let (eye, look, fov) = self.base;
        self.eye = eye + Vec3::from_array(w.pos);
        let [p, y, r] = w.rot.map(f32::to_radians);
        self.look = look * Quat::from_euler(EulerRot::YXZ, y, p, r);
        self.fov = w.fov.unwrap_or(fov);
    }
}

/// Re-apply the saved tweaks to every car's views.
pub fn apply_tweaks(onb: &mut Onboards, tweaks: &Tweaks) {
    for views in onb.values_mut() {
        for v in views.iter_mut() {
            let tw = tweaks.get(&v.model).and_then(|m| m.get(&v.name));
            v.apply(tw);
        }
    }
}

/// Per car id: its onboard cameras.
pub type Onboards = std::collections::HashMap<u8, Vec<OnboardView>>;

/// The game's cameras in our frame. rFactor's car frame is x = left, y = up,
/// z = backwards, camera offsets relative to the driver's eyepoint, which is
/// measured from the road; our cars sit `ride` above the road.
pub fn convert(c: &CarCams, ride: f32, model: &str, player: &PlayerCam) -> Vec<OnboardView> {
    let mut v: Vec<&CamView> = c.views.iter().filter(|v| v.id != "TVCOCKPIT").collect();
    v.sort_by_key(|v| match v.id.as_str() {
        "COCKPIT" => 0,
        "NOSECAM" => 1,
        _ => 2,
    });
    let mut out: Vec<OnboardView> = v
        .iter()
        .map(|cv| {
            // The cockpit (and nose) view sits at the driver's eyepoint; every
            // other camera is placed from CameraTarget (cockpitinfo: "base for
            // all other views"). Measuring those from the eyepoint put e.g.
            // bumper cams 0.3-0.5 m off and dash cams above the roof.
            let at_eye = matches!(cv.id.as_str(), "COCKPIT" | "NOSECAM");
            let base = if at_eye { c.eye } else { c.target.unwrap_or(c.eye) };
            let mut rf = Vec3::from_array(base) + Vec3::from_array(cv.pos);
            let cockpit = cv.id == "COCKPIT";
            if cockpit {
                // the player's seat adjustment (rF z is backwards)
                rf += Vec3::new(0.0, player.seat_up, -player.seat_fwd);
            }
            let name = match cv.id.as_str() {
                "COCKPIT" => "Cockpit".to_string(),
                "NOSECAM" => "Nose / bonnet".to_string(),
                _ => {
                    let mut n = cv.name.clone();
                    if let Some(f) = n.get_mut(0..1) {
                        f.make_ascii_uppercase();
                    }
                    n
                }
            };
            let eye = Vec3::new(rf.x, rf.y - ride, -rf.z);
            let mut look = Quat::from_rotation_y(-cv.ori[1]) * Quat::from_rotation_x(-cv.ori[0]) * Quat::from_rotation_z(cv.ori[2]);
            let mut fov = cv.fov.clamp(20.0, 90.0);
            if cockpit {
                look = look
                    * Quat::from_euler(
                        EulerRot::YXZ,
                        -player.yaw.to_radians(),
                        -player.pitch.to_radians(),
                        player.roll.to_radians(),
                    );
                if let Some(f) = player.fov {
                    fov = f.clamp(15.0, 100.0);
                }
            }
            let mag = c.vib.unwrap_or(0.0015);
            OnboardView {
                name,
                eye,
                look,
                fov,
                base: (eye, look, fov),
                model: model.to_string(),
                vib: [mag * player.vib_mult[0], mag * player.vib_mult[1]],
                head: if cockpit { player.head_physics } else { 0.0 },
            }
        })
        .collect();
    add_mounts(&mut out);
    out
}

/// Real-world onboard camera mounts (from IMSA / WEC footage), placed from
/// each car's own cockpit eyepoint. Appended after the game's views so saved
/// camera paths keep their view numbers.
pub const MOUNT_NAMES: [&str; 4] = ["Helmet cam (GoPro)", "Cage cam (TV)", "Dash cam (TV)", "Nose cam (GoPro)"];

pub fn add_mounts(views: &mut Vec<OnboardView>) {
    let Some(ck) = views.iter().find(|v| v.name == "Cockpit").cloned() else { return };
    let eye = ck.base.0;
    // passenger side is opposite the driver (left = +X)
    let side = if eye.x >= 0.0 { -1.0 } else { 1.0 };
    let aim = |from: Vec3, to: Vec3| {
        let d = (to - from).normalize_or(Vec3::Z);
        // keep the horizon level: yaw then pitch, no roll
        let yaw = d.x.atan2(d.z);
        let pitch = (-d.y).asin();
        Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch)
    };
    let mk = |name: &str, eye: Vec3, look: Quat, fov: f32, vib: [f32; 2], head: f32| OnboardView {
        name: name.to_string(),
        eye,
        look,
        fov,
        base: (eye, look, fov),
        model: ck.model.clone(),
        vib,
        head,
    };
    // GoPro on the helmet: a little above and ahead of the eyes, wide, moves with the head
    let helmet = eye + Vec3::new(0.0, 0.07, 0.03);
    views.push(mk(MOUNT_NAMES[0], helmet, ck.base.1 * Quat::from_rotation_x(6f32.to_radians()), 74.0,
        [ck.vib[0] * 1.4, ck.vib[1] * 1.4], (ck.head * 1.6).max(0.06)));
    // cage cam: high behind the passenger seat, over the driver's shoulder at the wheel and screen
    let cage = eye + Vec3::new(side * 0.55, 0.10, -0.45);
    let wheel = eye + Vec3::new(0.0, -0.22, 0.55);
    views.push(mk(MOUNT_NAMES[1], cage, aim(cage, wheel + Vec3::new(0.0, 0.0, 0.6)), 62.0,
        [ck.vib[0] * 1.2, ck.vib[1] * 1.2], 0.0));
    // dash cam: up in the passenger-side top corner of the windscreen (clear of
    // every car's dash), looking down the road over the dash top
    let dash = eye + Vec3::new(side * 0.48, 0.08, 0.38);
    views.push(mk(MOUNT_NAMES[2], dash, aim(dash, dash + Vec3::new(-side * 0.10, -0.12, 1.0)), 66.0,
        [ck.vib[0] * 1.1, ck.vib[1] * 1.1], 0.0));
    // action camera in the grille: where the car's own front bumper view sits, but wide and tipped up a
    // little, so the road rushes in under the lens and the car ahead stands against the sky
    let bump = views.iter().find(|v| {
        let n = v.name.to_lowercase();
        (n.contains("bumper") || n == "nose cam") && (v.base.1 * Vec3::Z).z > 0.5
    });
    let nose = bump.map_or(Vec3::new(0.0, 0.28, 2.35), |v| v.base.0);
    let nose = Vec3::new(0.0, nose.y.clamp(0.28, 0.42), nose.z);
    views.push(mk(MOUNT_NAMES[3], nose, Quat::from_rotation_x(-3.5f32.to_radians()), 74.0,
        [ck.vib[0] * 1.3, ck.vib[1] * 1.3], 0.0));
}

/// Generic views for cars without camera data.
pub fn generic_views(model: &str) -> Vec<OnboardView> {
    let mut out: Vec<OnboardView> = ONBOARD
        .iter()
        .map(|(n, eye, look, fov)| {
            let d = Vec3::from_array(*look).normalize();
            let (eye, look) = (Vec3::from_array(*eye), Quat::from_rotation_arc(Vec3::Z, d));
            OnboardView {
                name: n.to_string(),
                eye,
                look,
                fov: *fov,
                base: (eye, look, *fov),
                model: model.to_string(),
                vib: [0.0015, 0.0015],
                head: if *n == "Cockpit" { 0.04 } else { 0.0 },
            }
        })
        .collect();
    add_mounts(&mut out);
    out
}

/// Names of a car's onboard views (generic ones when the car has no data).
pub fn view_names(onb: &Onboards, id: Option<u8>) -> Vec<String> {
    match id.and_then(|i| onb.get(&i)) {
        Some(v) if !v.is_empty() => v.iter().map(|x| x.name.clone()).collect(),
        _ => ONBOARD.iter().map(|x| x.0.to_string()).chain(MOUNT_NAMES.iter().map(|x| x.to_string())).collect(),
    }
}

/// Car position and rotation (with body tilt) at time `t`.
pub fn car_pose(replay: &vcr::Replay, odo: &anim::Odometers, id: u8, t: f32) -> Option<(Vec3, Quat)> {
    let car = replay.cars.get(&id)?;
    let s = car.state_at(t)?;
    Some((to_bevy(s.pos), rot_to_bevy(s.rot) * anim::body_tilt(car, odo, t)))
}

/// Locked to the car (BeamNG's relative camera): `pos` / `rot` in the car frame.
pub fn relative(
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    id: u8,
    pos: Vec3,
    rot: Quat,
    t: f32,
) -> Option<(Vec3, Quat)> {
    let (p, r) = car_pose(replay, odo, id, t)?;
    let (sp, sr) = shake_offset(replay, id, t, "relative", [0.0015, 0.0015], 0.0);
    Some((p + r * (pos + sp), (r * rot * sr).normalize()))
}

/// Camera shake for cameras fixed to a car, in the car frame (position) and
/// camera frame (rotation). Like LMU: a vibration that grows with speed
/// (aerodynamic buzz, magnitude per car from its cockpit file), plus, in the
/// cockpit, the head moving with braking / acceleration / cornering. Worked
/// out from replay time alone, so renders match the viewport.
pub fn shake_offset(replay: &vcr::Replay, id: u8, t: f32, view: &str, vib: [f32; 2], head: f32) -> (Vec3, Quat) {
    let set = shake();
    let Some(car) = replay.cars.get(&id) else { return (Vec3::ZERO, Quat::IDENTITY) };
    let vel = |t: f32| -> Option<Vec3> {
        let (a, b) = (car.state_at(t - 0.05)?, car.state_at(t + 0.05)?);
        Some((to_bevy(b.pos) - to_bevy(a.pos)) / 0.1)
    };
    let Some(v_now) = vel(t) else { return (Vec3::ZERO, Quat::IDENTITY) };
    let speed = v_now.length();
    if speed > 150.0 {
        return (Vec3::ZERO, Quat::IDENTITY); // teleport
    }
    let mut pos = Vec3::ZERO;
    let mut rot = Quat::IDENTITY;
    // vibration
    if set.amp > 0.0 {
        let n = view.to_lowercase();
        let k = if n == "cockpit" {
            0.7
        } else if n.contains("bumper") || n.contains("wing") || n.contains("splitter") || n.contains("nose cam") {
            2.0
        } else {
            1.2
        };
        let s = (speed / 55.0).clamp(0.02, 3.0).powf(set.speed_curve).min(3.0) * k * set.amp;
        let f = set.freq.max(0.5);
        let w = |m: [f32; 3], ph: f32| -> f32 {
            (t * f * m[0] * std::f32::consts::TAU + ph).sin() * 0.55
                + (t * f * m[1] * std::f32::consts::TAU + ph * 1.7).sin() * 0.3
                + (t * f * m[2] * std::f32::consts::TAU + ph * 2.3).sin() * 0.15
        };
        pos += Vec3::new(
            w([0.83, 1.29, 1.71], 0.3) * 0.4,
            w([1.0, 1.37, 0.71], 1.1),
            w([0.77, 1.19, 1.53], 2.0) * 0.3,
        ) * vib[0] * s;
        rot *= Quat::from_euler(
            EulerRot::YXZ,
            w([0.91, 1.23, 0.67], 0.7) * vib[1] * s * 0.5,
            w([1.11, 1.47, 0.79], 1.9) * vib[1] * s,
            w([0.87, 1.31, 0.73], 2.9) * vib[1] * s * 0.7,
        );
    }
    // kerbs: rattled while a tyre runs over one, ringing out for ~0.1 s after. This is what
    // shakes a real onboard camera; on the road it hardly moves. 1x = like real footage.
    if set.kerb > 0.0 {
        let on = (0..5).map(|i| (tyres_on_kerb(replay, id, t - i as f32 * 0.05) > 0) as u8 as f32 * (-(i as f32) * 0.05 / 0.12).exp()).fold(0.0, f32::max);
        if on > 0.02 {
            let n = view.to_lowercase();
            let kv = if n.contains("bumper") || n.contains("wing") || n.contains("splitter") || n.contains("nose cam") { 1.6 } else { 1.0 };
            let sp = (speed / 45.0).clamp(0.4, 1.4).powf(set.kerb_speed.min(1.5));
            let a = set.kerb * sp * on * kv;
            // unit noise around 8-13 Hz, made of sines that never line up
            let h = |f: [f32; 4], ph: f32| -> f32 {
                f.iter().enumerate().map(|(i, f)| (std::f32::consts::TAU * f * t + ph * (i as f32 + 1.0)).sin()).sum::<f32>() / 2f32.sqrt()
            };
            pos += Vec3::new(0.3 * h([8.3, 9.7, 11.9, 12.8], 1.1), h([8.9, 10.3, 11.3, 12.6], 2.3), 0.2 * h([7.9, 9.1, 10.9, 12.1], 0.7)) * 0.0025 * a;
            let d = 1f32.to_radians();
            rot *= Quat::from_euler(
                EulerRot::YXZ,
                0.06 * d * a * h([7.3, 8.9, 10.1, 11.7], 3.1),
                0.17 * d * a * h([8.1, 9.9, 11.1, 12.9], 0.4),
                0.12 * d * a * h([7.7, 9.3, 10.7, 12.2], 1.9),
            );
        }
    }
    if set.rot_only {
        pos = Vec3::ZERO; // vibrations turn the camera, they don't move it
    }
    if head > 0.0 && set.head > 0.0 {
        let (p, r) = head_pose(replay, id, t, (head / 0.04) * set.head, set.look * (head / 0.04).min(2.0), None);
        pos += p;
        rot = r * rot;
    }
    (pos, rot)
}

/// Head physics in the car frame (x left, y up, z forward): the head lags the
/// car, so it moves against the acceleration (forward under braking, outwards
/// in corners) and turns to look where the car will be heading. `g` scales the
/// lean, `look` the look-into-corner yaw. Used by the onboard camera and the
/// driver's helmet (the yaw turns about the neck, a little behind the eyes).
///
/// How the head looks around is measured: 38 minutes of a driver's headset at
/// Watkins Glen, lined up with the game's telemetry. He turns it with where the
/// car will be heading a second later (r = 0.82), never much past 13 degrees,
/// tips it into the corner by a third of that, and his eyes swing round 11 cm
/// in front of the neck; on top of it a slow drift, and now and then a glance.
/// `alive`: whose head it is, for the last two (None: a camera, it stays calm).
pub fn head_pose(replay: &vcr::Replay, id: u8, t: f32, g: f32, look: f32, alive: Option<u8>) -> (Vec3, Quat) {
    let Some(car) = replay.cars.get(&id) else { return (Vec3::ZERO, Quat::IDENTITY) };
    let vel = |t: f32| -> Option<Vec3> {
        let (a, b) = (car.state_at(t - 0.05)?, car.state_at(t + 0.05)?);
        Some((to_bevy(b.pos) - to_bevy(a.pos)) / 0.1)
    };
    let Some(v_now) = vel(t) else { return (Vec3::ZERO, Quat::IDENTITY) };
    if v_now.length() > 150.0 {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    let mut pos = Vec3::ZERO;
    let mut rot = Quat::IDENTITY;
    let mut acc = Vec3::ZERO;
    let mut wsum = 0.0;
    for i in 0..6 {
        let ti = t - i as f32 * 0.05;
        if let (Some(a), Some(b), Some(st)) = (vel(ti - 0.1), vel(ti + 0.1), car.state_at(ti)) {
            let w = 1.0 - i as f32 / 6.0;
            acc += rot_to_bevy(st.rot).inverse() * ((b - a) / 0.2) * w;
            wsum += w;
        }
    }
    if wsum > 0.0 && g > 0.0 {
        let a = acc / wsum; // car frame (m/s^2)
        pos += Vec3::new(
            (-a.x * 0.0012 * g).clamp(-0.03, 0.03),
            (-a.y * 0.0008 * g).clamp(-0.015, 0.015),
            (-a.z * 0.0012 * g).clamp(-0.03, 0.03),
        );
        rot *= Quat::from_euler(
            EulerRot::YXZ,
            0.0,
            (-a.z * 0.0012 * g).clamp(-0.05, 0.05),
            (a.x * 0.0008 * g).clamp(-0.03, 0.03),
        );
    }
    // how much the way it's heading changes over the next second
    let coming = |t: f32| -> f32 {
        let heading = |v: Vec3| v.x.atan2(v.z);
        let Some(v0) = vel(t).filter(|v| v.length() > 8.0) else { return 0.0 };
        let (h0, mut sum, mut n) = (heading(v0), 0.0, 0.0);
        for (dt, w) in [(0.7, 0.25), (1.0, 0.5), (1.3, 0.25)] {
            if let Some(v) = vel(t + dt).filter(|v| v.length() > 5.0) {
                sum += (heading(v) - h0 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) * w - std::f32::consts::PI * w;
                n += w;
            }
        }
        if n > 0.0 { sum / n } else { 0.0 }
    };
    if look > 0.0 {
        const MOST: f32 = 0.30; // (a hairpin: he can't turn it much further in a helmet with the neck brace)
        let yaw = MOST * (0.36 * coming(t) / MOST).tanh() * look;
        rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(-0.45 * yaw) * rot;
        // (the helmet turns about the neck by itself, a camera sits where the eyes are)
        let arm = if alive.is_some() { 0.012 } else { 0.11 };
        pos += Vec3::new(yaw.sin() * arm, 0.0, -(1.0 - yaw.cos()) * arm);
    }
    if let Some(who) = alive {
        let rnd = |k: f32| ((k * 12.9898 + who as f32 * 78.233).sin() * 43758.547).rem_euclid(1.0);
        let slow = |k: f32| -> f32 {
            (0..3).map(|i| {
                let i = i as f32;
                (t * std::f32::consts::TAU / (4.5 + 7.0 * i + 4.0 * rnd(k + i)) + 6.3 * rnd(k + 9.0 + i)).sin() * (0.35 + 0.25 * i)
            }).sum()
        };
        let quick = |k: f32| (t * (5.1 + 1.7 * rnd(k)) + 6.3 * rnd(k + 1.0)).sin() * (0.6 + 0.4 * (t * 0.9 + 6.3 * rnd(k + 2.0)).sin());
        // down, to the left, over
        let mut turn = Vec3::new(slow(1.0) * 0.017 + quick(5.0) * 0.007, slow(21.0) * 0.017 + quick(25.0) * 0.006, slow(41.0) * 0.022 + quick(45.0) * 0.009);
        // a look at the display or into a mirror on the straights, every half a minute or so
        let k = (t / 24.0 + rnd(3.0)).floor();
        let at = (k - rnd(3.0) + 0.15 + 0.6 * rnd(k + 60.0)) * 24.0;
        let long = 0.45 + 0.5 * rnd(k + 70.0);
        let x = (t - at) / 0.26;
        let y = (at + long - t) / 0.30;
        if x > 0.0 && y > 0.0 && coming(at + 0.2).abs() < 0.10 {
            let ease = |v: f32| { let v = v.clamp(0.0, 1.0); v * v * (3.0 - 2.0 * v) };
            let w = ease(x) * ease(y);
            turn += match (rnd(k + 80.0) * 5.0) as u32 {
                0 | 1 => Vec3::new(0.19, 0.03, 0.0),
                2 | 3 => Vec3::new(0.02, 0.27, 0.03),
                _ => Vec3::new(0.02, -0.25, -0.03),
            } * w;
        }
        rot = Quat::from_euler(EulerRot::YXZ, turn.y, turn.x, turn.z) * rot;
    }
    (pos, rot)
}

/// Behind the car, heading and height averaged over the last ~0.5 s.
pub fn chase(replay: &vcr::Replay, odo: &anim::Odometers, id: u8, t: f32) -> Option<(Vec3, Quat)> {
    let (p, r) = car_pose(replay, odo, id, t)?;
    let mut fwd = Vec3::ZERO;
    let mut y = 0.0;
    let mut n = 0.0;
    for i in 0..12 {
        let ti = t - i as f32 * 0.04;
        if let Some((pi, ri)) = car_pose(replay, odo, id, ti) {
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
    let tf = Transform::from_translation(base - fwd * 9.5 + Vec3::Y * 3.0)
        .looking_at(base + Vec3::Y * 1.0 + fwd * 4.0, Vec3::Y);
    Some((tf.translation, tf.rotation))
}

pub fn orbit(
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    id: u8,
    t: f32,
    yaw: f32,
    pitch: f32,
    dist: f32,
) -> Option<(Vec3, Quat)> {
    let (p, _) = car_pose(replay, odo, id, t)?;
    let rot = Quat::from_euler(EulerRot::YXZ, yaw, pitch.min(-0.05), 0.0);
    let tf = Transform::from_translation(p + Vec3::Y * 0.8 + rot * Vec3::Z * dist)
        .looking_at(p + Vec3::Y * 0.8, Vec3::Y);
    Some((tf.translation, tf.rotation))
}

/// Camera fixed to the car: the game's own onboard cameras when known.
pub fn onboard(
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    onb: &Onboards,
    id: u8,
    view: u8,
    t: f32,
) -> Option<(Vec3, Quat, f32)> {
    let (p, r) = car_pose(replay, odo, id, t)?;
    let generic;
    let views = match onb.get(&id) {
        Some(v) if !v.is_empty() => v,
        _ => {
            generic = generic_views("");
            &generic
        }
    };
    // view 200+: the added mounts by name (scripted paths: 200 = helmet GoPro,
    // 201 = cage TV, 202 = dash TV, 203 = nose GoPro) wherever they sit in this car's list
    let by_mount = (view >= 200)
        .then(|| MOUNT_NAMES.get((view - 200) as usize))
        .flatten()
        .and_then(|n| views.iter().find(|v| v.name == *n));
    let v = by_mount.unwrap_or(&views[view as usize % views.len()]);
    let (shake_pos, shake_rot) = shake_offset(replay, id, t, &v.name, v.vib, v.head);
    let look = v.look * shake_rot;
    let dir = r * (look * Vec3::Z);
    let up = r * (look * Vec3::Y);
    let tf = Transform::from_translation(p + r * (v.eye + shake_pos)).looking_to(dir, up);
    Some((tf.translation, tf.rotation, v.fov))
}


fn nearest(spots: &[Vec3], p: Vec3) -> usize {
    spots
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.distance(p).total_cmp(&b.1.distance(p)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Trackside TV camera: starts on the spot nearest the car at `start`, stays
/// on a spot until the car is 140 m past it, then cuts to the nearest one.
/// Zooms so the car fills a similar share of the frame.
pub fn tv(
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    spots: &[Vec3],
    id: u8,
    t: f32,
    start: f32,
) -> Option<(Vec3, Quat, f32)> {
    let (p, _) = car_pose(replay, odo, id, t)?;
    if spots.is_empty() {
        return None;
    }
    let start = start.max(t - 600.0).min(t);
    let mut tt = start;
    let mut cur = car_pose(replay, odo, id, tt).map_or_else(|| nearest(spots, p), |(q, _)| nearest(spots, q));
    while tt < t {
        tt = (tt + 0.25).min(t);
        if let Some((q, _)) = car_pose(replay, odo, id, tt) {
            if spots[cur].distance(q) > 140.0 {
                cur = nearest(spots, q);
            }
        }
    }
    let spot = spots[cur];
    let tf = Transform::from_translation(spot).looking_at(p + Vec3::Y * 0.7, Vec3::Y);
    let d = spot.distance(p).max(1.0);
    let fov = (2.0 * (7.0 / d).atan()).clamp(4f32.to_radians(), 55f32.to_radians()).to_degrees();
    Some((tf.translation, tf.rotation, fov))
}

/// A trackside fan with a handheld telephoto (real spectator footage): stands
/// ~22 m off the line, the lap split into 170 m stretches with one spot each
/// ~105 m in, so the car comes at the camera, pans past and the shot cuts at
/// the end of the stretch (sides alternate). The aim lags the car a little,
/// with a slow handheld wobble; zoomed so the car is about a third of the frame.
pub fn fan(replay: &vcr::Replay, odo: &anim::Odometers, spots: &[Vec3], id: u8, t: f32) -> Option<(Vec3, Quat, f32)> {
    const SEG: f32 = 170.0;
    let car = replay.cars.get(&id)?;
    let (p, _) = car_pose(replay, odo, id, t)?;
    let d = odo.at(car, t);
    let k = (d / SEG).floor();
    let odov = odo.0.get(&id)?;
    let i = odov.partition_point(|x| *x < k * SEG + 105.0).min(car.samples.len().saturating_sub(1));
    let ts = car.samples.get(i)?.t;
    let (sp, sr) = car_pose(replay, odo, id, ts)?;
    let fwd = (sr * Vec3::Z).with_y(0.0).normalize_or(Vec3::Z);
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
    let side = if (k as i64).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    // stand at the track's TV spot nearest the stretch (they see the track;
    // a blind sideways offset landed in pit buildings), else ~22 m off the line
    let spot = if spots.is_empty() {
        sp + right * side * 22.0 + Vec3::Y * 1.6
    } else {
        spots[nearest(spots, sp)]
    };
    let lag = car_pose(replay, odo, id, t - 0.12).map(|(q, _)| q).unwrap_or(p);
    let aim = lag.lerp(p, 0.6) + Vec3::Y * 0.6;
    let tf = Transform::from_translation(spot).looking_at(aim, Vec3::Y);
    let yaw = 0.004 * ((t * 1.3).sin() + 0.5 * (t * 3.7 + 1.0).sin() + 0.25 * (t * 9.1 + 2.0).sin());
    let pitch = 0.003 * ((t * 1.1 + 0.5).sin() + 0.5 * (t * 4.1 + 2.0).sin() + 0.25 * (t * 8.3).sin());
    let rot = tf.rotation * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
    let dist = spot.distance(p).max(1.0);
    let fov = (2.0 * (2.4 / dist).atan()).clamp(2f32.to_radians(), 38f32.to_radians()).to_degrees();
    Some((spot, rot, fov))
}

/// Your own TV camera: fixed where you put it, panning after the car like a
/// broadcast operator (aims a touch behind the car, so it leads the pan the
/// way a real one lags), zooming so the car fills `frame` metres of the
/// frame's height, with a slight hand-held drift on the long lens.
pub fn tv_custom(replay: &vcr::Replay, odo: &anim::Odometers, car: u8, pos: Vec3, frame: f32, t: f32) -> Option<(Vec3, Quat, f32)> {
    let (p, _) = car_pose(replay, odo, car, t)?;
    // the operator's pan lags the car by ~0.2 s, but they frame with lead
    // room: the aim runs ahead along the car's travel, so it sits a little
    // behind centre with space in front (and drifts when the car changes pace)
    let (q, _) = car_pose(replay, odo, car, t - 0.2).unwrap_or((p, Quat::IDENTITY));
    let (q2, _) = car_pose(replay, odo, car, t - 0.3).unwrap_or((q, Quat::IDENTITY));
    let vel = (q - q2) / 0.1;
    // lead room is a share of the framing, not a fixed time, so a long lens keeps the car in shot
    let dir = Vec3::new(vel.x, 0.0, vel.z).normalize_or_zero();
    let lead = (vel.length() * 0.05).min(1.0) * frame * 0.12;
    let aim = q.lerp(p, 0.5) + dir * lead + Vec3::Y * 0.6;
    let tf = Transform::from_translation(pos).looking_at(aim, Vec3::Y);
    // the zoom follows the distance slowly, the way a hand on the zoom rocker does
    let mut dsum = 0.0;
    let mut wsum = 0.0;
    for i in 0..10 {
        let ti = t - i as f32 * 0.12;
        if let Some((pi, _)) = car_pose(replay, odo, car, ti) {
            let w = 1.0 - i as f32 / 10.0;
            dsum += pos.distance(pi) * w;
            wsum += w;
        }
    }
    let dist = if wsum > 0.0 { dsum / wsum } else { pos.distance(p) }.max(1.0);
    let fov = (2.0 * (0.5 * frame.max(0.5) / dist).atan()).clamp(1.5f32.to_radians(), 70f32.to_radians());
    // drift grows with the zoom (a long lens shows every wobble)
    let k = (8f32.to_radians() / fov).clamp(0.3, 3.0);
    let yaw = 0.0015 * k * ((t * 1.3).sin() + 0.5 * (t * 3.7 + 1.0).sin() + 0.25 * (t * 9.1 + 2.0).sin());
    let pitch = 0.0011 * k * ((t * 1.1 + 0.5).sin() + 0.5 * (t * 4.1 + 2.0).sin() + 0.25 * (t * 8.3).sin());
    Some((pos, tf.rotation * Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0), fov.to_degrees()))
}

/// Pose and FOV (degrees, None = use the key's) of a live keyframe camera.
pub fn live(
    cam: &KeyCam,
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    spots: &[Vec3],
    fan_spots: &[Vec3],
    onb: &Onboards,
    t: f32,
    start: f32,
) -> Option<(Vec3, Quat, Option<f32>)> {
    match *cam {
        KeyCam::Free => None,
        KeyCam::Chase { car } => chase(replay, odo, car, t).map(|(p, r)| (p, r, None)),
        KeyCam::Orbit { car, yaw, pitch, dist } => {
            orbit(replay, odo, car, t, yaw, pitch, dist).map(|(p, r)| (p, r, None))
        }
        KeyCam::Tv { car, set } => crate::game_cams::pose(replay, car, set, t)
            .or_else(|| tv(replay, odo, spots, car, t, start))
            .map(|(p, r, f)| (p, r, Some(f))),
        KeyCam::Fan { car } => fan(replay, odo, fan_spots, car, t).map(|(p, r, f)| (p, r, Some(f))),
        // onboard keys keep the FOV they were keyed with (slider or the camera's own)
        KeyCam::Onboard { car, view } => onboard(replay, odo, onb, car, view, t).map(|(p, r, _)| (p, r, None)),
        KeyCam::Relative { car, pos, rot } => {
            relative(replay, odo, car, Vec3::from_array(pos), Quat::from_array(rot), t).map(|(p, r)| (p, r, None))
        }
        KeyCam::TvCustom { car, pos, frame } => {
            tv_custom(replay, odo, car, Vec3::from_array(pos), frame, t).map(|(p, r, f)| (p, r, Some(f)))
        }
    }
}

/// Camera along a keyframed path: live keys film their camera until the
/// next key; free keys are flown between smoothly.
pub fn path_pose(
    path: &crate::path::CamPath,
    replay: &vcr::Replay,
    odo: &anim::Odometers,
    spots: &[Vec3],
    fan_spots: &[Vec3],
    onb: &Onboards,
    t: f32,
) -> Option<(Vec3, Quat, f32)> {
    if let Some(i) = path.segment(t) {
        let k = path.keys[i];
        if k.cam.is_live() {
            if let Some((p, r, f)) = live(&k.cam, replay, odo, spots, fan_spots, onb, t, k.t) {
                return Some((p, r, f.unwrap_or(k.fov)));
            }
        }
    }
    path.sample(t)
}

/// The iPhone look's hand-held sway at replay time t (same make-up as the
/// render's phone_camera: slow body / arm sway and roll, the stabiliser's
/// float, a trace of hand tremor, ~1 cm drift). Camera-local offset.
pub fn phone_shake(t: f32, k: f32) -> (Vec3, Quat) {
    if k <= 0.0 {
        return (Vec3::ZERO, Quat::IDENTITY);
    }
    // four sines per band, fixed frequencies / phases, unit rms
    let band = |f: [f32; 4], ph: [f32; 4]| -> f32 {
        f.iter().zip(ph).map(|(f, p)| (std::f32::consts::TAU * f * t + p).sin()).sum::<f32>() / 2f32.sqrt()
    };
    let d = |x: f32| x.to_radians();
    let slow = |s: f32| [0.13 + s, 0.21 + s, 0.34 + s, 0.47 - s];
    // measured from a real iPhone 17 Pro clip (see render_blender.phone_camera)
    let yaw = k * (d(0.9) * band(slow(0.0), [0.3, 2.1, 4.0, 5.2])
        + d(0.3) * band([0.62, 0.97, 1.41, 1.83], [1.0, 3.3, 0.2, 4.4])
        + d(0.025) * band([2.3, 3.4, 4.6, 5.7], [2.2, 0.7, 5.1, 3.6]));
    let pitch = k * (d(0.9) * band(slow(0.02), [1.7, 0.4, 3.9, 2.8])
        + d(0.3) * band([0.58, 1.04, 1.33, 1.91], [4.1, 0.9, 2.6, 5.9])
        + d(0.02) * band([2.6, 3.7, 4.9, 5.8], [0.4, 3.0, 1.8, 4.9]));
    let roll = k * (d(0.1) * band([0.11, 0.19, 0.31, 0.46], [2.5, 5.0, 0.8, 3.7])
        + d(0.08) * band([0.66, 0.97, 1.43, 1.88], [3.4, 1.2, 4.6, 0.1]));
    let p = Vec3::new(
        band(slow(0.04), [0.9, 2.9, 4.8, 1.3]),
        band(slow(0.06), [3.1, 0.6, 2.2, 5.5]),
        band(slow(0.03), [1.9, 4.2, 0.3, 2.7]),
    ) * (0.012 * k);
    (p, Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll))
}

/// Other cars' places are stored ~1 cm coarse, which reads as constant 3 m/s^2 hits: the level
/// (up / sideways) a real hit of this car has to stand out of. Worked out once per car.
fn place_noise(replay: &vcr::Replay, id: u8) -> (f32, f32) {
    static SEEN: std::sync::Mutex<Vec<((usize, u32, u8), (f32, f32))>> = std::sync::Mutex::new(Vec::new());
    let Some(car) = replay.cars.get(&id) else { return (0.0, 0.0) };
    let key = (replay.cars.len(), (replay.end_time - replay.start_time).to_bits(), id);
    if let Some((_, v)) = SEEN.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return *v;
    }
    const DT: f32 = 1.0 / 30.0;
    let (mut up, mut side) = (Vec::new(), Vec::new());
    for i in 0..1500 {
        let t = replay.start_time + (replay.end_time - replay.start_time) * (i as f32 + 0.5) / 1500.0;
        let p: Vec<Vec3> = (0..11).filter_map(|j| car.state_at(t + (j as f32 - 5.0) * DT)).map(|s| to_bevy(s.pos)).collect();
        if p.len() < 11 || p[10].distance(p[0]) < 1.7 {
            continue;
        }
        let acc: Vec<Vec3> = p.windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]) / (DT * DT)).collect();
        let hp = acc[4] - acc.iter().sum::<Vec3>() / 9.0;
        let v = p[10] - p[0];
        up.push(hp.y.abs());
        side.push(hp.dot(Vec3::new(-v.z, 0.0, v.x).normalize_or_zero()).abs());
    }
    let med = |mut x: Vec<f32>| {
        x.sort_by(f32::total_cmp);
        4.5 * x.get(x.len() / 2).copied().unwrap_or(0.0)
    };
    let v = (med(up), med(side));
    let mut seen = SEEN.lock().unwrap();
    if seen.len() > 300 {
        seen.clear();
    }
    seen.push((key, v));
    v
}

/// The render's "car hits" (render_blender.car_motion_jolts) for the viewport: a camera riding in
/// a car gets kicked by sudden hits of its body, ringing for ~0.1 s. Camera-local offset.
pub fn hit_jolt(replay: &vcr::Replay, id: u8, t: f32) -> (Vec3, Quat) {
    let set = shake();
    let none = (Vec3::ZERO, Quat::IDENTITY);
    let Some(car) = replay.cars.get(&id).filter(|_| set.motion > 0.0) else { return none };
    const DT: f32 = 1.0 / 30.0;
    const W: usize = 9; // 0.3 s: slower motion is the suspension, not a hit
    const M: usize = 8; // ring length
    let n = W + M + 2;
    let mut p = Vec::with_capacity(n);
    for i in 0..n {
        let Some(s) = car.state_at(t + (i as f32 - (n - 1 - W / 2) as f32) * DT) else { return none };
        p.push(to_bevy(s.pos));
    }
    let acc: Vec<Vec3> = p
        .windows(3)
        .map(|w| (w[2] - 2.0 * w[1] + w[0]) / (DT * DT))
        .map(|a| if a.length() > 400.0 { Vec3::ZERO } else { a }) // teleport
        .collect();
    let vel = p[n - 1] - p[0];
    let right = Vec3::new(-vel.z, 0.0, vel.x).normalize_or_zero();
    let gate = |x: f32, thr: f32| x.signum() * (x.abs() - thr).max(0.0);
    let (mut ev, mut es) = (0.0, 0.0);
    let c = acc.len() - 1 - W / 2; // the acceleration now
    let (nv, ns) = place_noise(replay, id);
    for j in 0..M {
        let i = c - j;
        let hp = acc[i] - acc[i - W / 2..=i + W / 2].iter().sum::<Vec3>() / W as f32;
        let tt = j as f32 * DT;
        let ring = (-tt / 0.09).exp() * (std::f32::consts::TAU * 9.0 * tt + 0.5).sin() * DT;
        ev += gate(hp.y, nv.max(1.5)) * ring;
        es += gate(hp.dot(right), ns.max(8.0)) * ring;
    }
    let k = set.motion;
    let y = if set.rot_only { 0.0 } else { (ev * 0.027 * k).clamp(-0.05, 0.05) };
    let rot = Quat::from_rotation_x((ev * 0.023 * k).clamp(-0.06, 0.06)) * Quat::from_rotation_z((es * 0.012 * k).clamp(-0.04, 0.04));
    (Vec3::Y * y, rot)
}

/// The render's handheld trackside camera (render_blender.handheld_camera) for the viewport: a slow
/// wander, more sway while panning (`rate` deg/s). `fov` = vertical, radians.
pub fn handheld(t: f32, fov: f32, aspect: f32, rate: f32) -> Quat {
    let k = shake().handheld;
    if k <= 0.0 {
        return Quat::IDENTITY;
    }
    let band = |lo: f32, hi: f32, ph: f32| -> f32 {
        (0..4).map(|i| (std::f32::consts::TAU * (lo + (hi - lo) * [0.06, 0.37, 0.61, 0.97][i]) * t + ph * (i as f32 + 1.3)).sin()).sum::<f32>() / 2f32.sqrt()
    };
    let fov_h = 2.0 * ((fov / 2.0).tan() * aspect).atan();
    let (a, b) = (0.004 * fov_h * k, 0.012 * fov_h * k * (rate / 25.0).min(1.0));
    Quat::from_rotation_y(a * band(0.6, 2.0, 1.1) + b * band(1.8, 3.2, 0.4))
        * Quat::from_rotation_x(a * 0.7 * band(0.6, 2.0, 2.7) + b * 0.6 * band(1.8, 3.2, 3.9))
        * Quat::from_rotation_z(0.0025 * k * band(0.4, 1.2, 5.3))
}

/// `--shake-report <replay> <track location>`: how much the onboard camera shakes on and off the
/// kerbs, per car (no window, no graphics card needed).
pub fn shake_report(path: &std::path::Path, location: &str) {
    let r = match vcr::Replay::open(path) {
        Ok(r) => r,
        Err(e) => return println!("{}: {e}", path.display()),
    };
    println!("{} kerb triangles", load_kerbs(location));
    for &id in r.cars.keys() {
        let (mut on, mut off) = ((0.0f32, 0u32), (0.0f32, 0u32));
        let (mut hits, mut most) = (0.0f32, 0.0f32);
        let mut t = r.start_time + 60.0;
        while t < (r.start_time + 660.0).min(r.end_time) {
            t += 1.0 / 60.0;
            let Some(car) = r.cars.get(&id) else { continue };
            if !matches!((car.state_at(t - 0.1), car.state_at(t)), (Some(a), Some(b)) if (to_bevy(b.pos) - to_bevy(a.pos)).length() > 2.0) {
                continue;
            }
            let a = shake_offset(&r, id, t, "tvcockpit", [0.0015, 0.0015], 0.0).1.angle_between(Quat::IDENTITY).to_degrees();
            let s = if tyres_on_kerb(&r, id, t) > 0 { &mut on } else { &mut off };
            s.0 += a * a;
            s.1 += 1;
            let h = hit_jolt(&r, id, t).1.angle_between(Quat::IDENTITY).to_degrees();
            hits += h * h;
            most = most.max(h);
        }
        let rms = |s: (f32, u32)| (s.0 / s.1.max(1) as f32).sqrt();
        println!("car {id}: on kerbs {:.0}% of the time, shake {:.3} deg on, {:.3} deg off; car hits {:.3} deg, most {most:.2}", 100.0 * on.1 as f32 / (on.1 + off.1).max(1) as f32, rms(on), rms(off), rms((hits, on.1 + off.1)));
    }
}

/// `--head-report REPLAY CAR T0 T1`: how a driver's head moves, 20 times a second (s, km/h, degrees), to hold against a recorded one.
pub fn head_report(a: &[String]) {
    let r = vcr::Replay::open(std::path::Path::new(&a[0])).expect("replay");
    let (id, t0, t1): (u8, f32, f32) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    for i in 0..((t1 - t0) * 20.0) as i32 {
        let t = t0 + i as f32 / 20.0;
        let v = match (r.cars.get(&id).and_then(|c| c.state_at(t - 0.05)), r.cars.get(&id).and_then(|c| c.state_at(t + 0.05))) {
            (Some(a), Some(b)) => (to_bevy(b.pos) - to_bevy(a.pos)) / 0.1,
            _ => continue,
        };
        let (p, q) = head_pose(&r, id, t, 1.0, crate::head::LOOK, Some(id));
        let (y, x, z) = q.to_euler(EulerRot::YXZ);
        println!("{t:.2} {:.1} {:.4} {:.2} {:.2} {:.2} {:.1} {:.1} {:.1}", v.length() * 3.6, v.x.atan2(v.z), y.to_degrees(), x.to_degrees(), z.to_degrees(), p.x * 1e3, p.y * 1e3, p.z * 1e3);
    }
}

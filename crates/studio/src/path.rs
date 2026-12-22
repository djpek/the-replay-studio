//! Flashback-style camera paths: keyframes of camera pose + FOV at replay
//! times, smoothly interpolated. Saved per replay in `paths/<replay>.json`.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// What a keyframe films until the next keyframe. `Free` keys are fixed
/// poses the path flies smoothly between; the others are live cameras that
/// follow a car (a cut to that camera, like a TV director would make).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Default)]
pub enum KeyCam {
    #[default]
    Free,
    Chase { car: u8 },
    Orbit { car: u8, yaw: f32, pitch: f32, dist: f32 },
    /// `set`: 1-4 = the game's TV camera sets, 5 = its drone shots, 0 = the studio's own spots.
    Tv {
        car: u8,
        #[serde(default)]
        set: u8,
    },
    Onboard { car: u8, view: u8 },
    /// Trackside fan with a handheld telephoto (cams::fan).
    Fan { car: u8 },
    /// Locked to the car like BeamNG's relative camera: position and
    /// rotation (x y z w) in the car's frame.
    Relative { car: u8, pos: [f32; 3], rot: [f32; 4] },
    /// Your own TV camera: stands where you put it (`pos`, world) and pans
    /// and zooms to follow the car; `frame` = metres of height in frame.
    TvCustom { car: u8, pos: [f32; 3], frame: f32 },
}

impl KeyCam {
    pub fn is_live(&self) -> bool {
        !matches!(self, KeyCam::Free)
    }
    pub fn label(&self) -> &'static str {
        match self {
            KeyCam::Free => "free",
            KeyCam::Chase { .. } => "chase",
            KeyCam::Orbit { .. } => "orbit",
            KeyCam::Tv { set, .. } => match set {
                1 => "TV 1",
                2 => "TV 2",
                3 => "TV 3",
                4 => "TV 4",
                5 => "drone",
                _ => "TV",
            },
            KeyCam::Fan { .. } => "fan",
            KeyCam::Onboard { .. } => "onboard",
            KeyCam::Relative { .. } => "relative",
            KeyCam::TvCustom { .. } => "my TV",
        }
    }
}

/// How the camera moves from this key to the next.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum Ease {
    /// Smooth curve through the keys (keeps moving through middle keys).
    #[default]
    Smooth,
    /// Constant speed, straight line.
    Linear,
    /// Slow out of this key and slow into the next (stops at each key).
    EaseInOut,
    /// Stay on this key, then jump to the next.
    Hold,
}

impl Ease {
    pub const ALL: [Ease; 4] = [Ease::Smooth, Ease::Linear, Ease::EaseInOut, Ease::Hold];
    pub fn label(&self) -> &'static str {
        match self {
            Ease::Smooth => "Smooth",
            Ease::Linear => "Linear",
            Ease::EaseInOut => "Ease in/out",
            Ease::Hold => "Hold",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Key {
    /// Replay (session) time in seconds.
    pub t: f32,
    pub pos: [f32; 3],
    /// Quaternion x, y, z, w.
    pub rot: [f32; 4],
    /// Vertical field of view, degrees.
    pub fov: f32,
    #[serde(default)]
    pub cam: KeyCam,
    #[serde(default)]
    pub ease: Ease,
    /// this key's lens f-stop (None: the render panel's aperture)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture: Option<f32>,
    /// this key's iPhone-look hand-held sway (None: the panel's "Phone shake")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shake: Option<f32>,
}

impl Key {
    pub fn new(t: f32, tf: &Transform, fov_deg: f32) -> Self {
        Self {
            t,
            pos: tf.translation.to_array(),
            rot: tf.rotation.to_array(),
            fov: fov_deg,
            cam: KeyCam::Free,
            ease: Ease::Smooth,
            aperture: None,
            shake: None,
        }
    }
    pub fn pos(&self) -> Vec3 {
        Vec3::from_array(self.pos)
    }
    pub fn rot(&self) -> Quat {
        Quat::from_array(self.rot).normalize()
    }
}

#[derive(Resource, Default)]
pub struct CamPath {
    pub keys: Vec<Key>,
    pub selected: Option<usize>,
    /// Where this path is saved (set when a replay loads).
    pub file: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct PathFile {
    replay: String,
    keys: Vec<Key>,
}

impl CamPath {
    /// Add a key, replacing any key within 50 ms of the same time. Returns its index.
    pub fn add(&mut self, k: Key) -> usize {
        if let Some(i) = self.keys.iter().position(|x| (x.t - k.t).abs() < 0.05) {
            self.keys[i] = k;
        } else {
            self.keys.push(k);
        }
        self.sort();
        let i = self.keys.iter().position(|x| x == &k).unwrap_or(0);
        self.selected = Some(i);
        self.save();
        i
    }

    pub fn remove(&mut self, i: usize) {
        if i < self.keys.len() {
            self.keys.remove(i);
            self.selected = None;
            self.save();
        }
    }

    pub fn sort(&mut self) {
        self.keys.sort_by(|a, b| a.t.total_cmp(&b.t));
    }

    pub fn span(&self) -> Option<(f32, f32)> {
        Some((self.keys.first()?.t, self.keys.last()?.t))
    }

    /// A per-key value (aperture, shake) at time `t`: eased between the keys
    /// around `t`; a key without its own value counts as `default`.
    pub fn param_at(&self, t: f32, get: impl Fn(&Key) -> Option<f32>, default: f32) -> f32 {
        let k = &self.keys;
        let (Some(first), Some(last)) = (k.first(), k.last()) else { return default };
        let v = |x: &Key| get(x).unwrap_or(default);
        if t <= first.t {
            return v(first);
        }
        if t >= last.t {
            return v(last);
        }
        let i = self.segment(t).unwrap_or(0).min(k.len() - 2);
        let (a, b) = (&k[i], &k[i + 1]);
        if a.ease == Ease::Hold {
            return v(a);
        }
        let u = ((t - a.t) / (b.t - a.t).max(1e-4)).clamp(0.0, 1.0);
        let u = u * u * (3.0 - 2.0 * u);
        v(a) + (v(b) - v(a)) * u
    }

    /// Whether any key has its own value for this parameter.
    pub fn has_param(&self, get: impl Fn(&Key) -> Option<f32>) -> bool {
        self.keys.iter().any(|k| get(k).is_some())
    }

    /// Index of the key whose segment contains `t` (the last key at or before it).
    pub fn segment(&self, t: f32) -> Option<usize> {
        let first = self.keys.first()?;
        if t < first.t {
            return None;
        }
        Some(self.keys.partition_point(|x| x.t <= t).saturating_sub(1))
    }

    /// Camera position, rotation and FOV (degrees) at replay time `t`.
    /// Positions follow a time-aware Catmull-Rom curve through the keys;
    /// rotations slerp with smoothed speed; FOV eases between keys.
    pub fn sample(&self, t: f32) -> Option<(Vec3, Quat, f32)> {
        let k = &self.keys;
        let first = k.first()?;
        let last = k.last()?;
        if k.len() == 1 || t <= first.t {
            return Some((first.pos(), first.rot(), first.fov));
        }
        if t >= last.t {
            return Some((last.pos(), last.rot(), last.fov));
        }
        let i = k.partition_point(|x| x.t <= t).clamp(1, k.len() - 1) - 1;
        let (a, b) = (&k[i], &k[i + 1]);
        let dt = (b.t - a.t).max(1e-4);
        let u = ((t - a.t) / dt).clamp(0.0, 1.0);
        match a.ease {
            Ease::Hold => return Some((a.pos(), a.rot(), a.fov)),
            Ease::Linear => {
                let (ra, mut rb) = (a.rot(), b.rot());
                if ra.dot(rb) < 0.0 {
                    rb = -rb;
                }
                return Some((a.pos().lerp(b.pos(), u), ra.slerp(rb, u), a.fov + (b.fov - a.fov) * u));
            }
            Ease::EaseInOut => {
                let s = u * u * (3.0 - 2.0 * u);
                let (ra, mut rb) = (a.rot(), b.rot());
                if ra.dot(rb) < 0.0 {
                    rb = -rb;
                }
                return Some((a.pos().lerp(b.pos(), s), ra.slerp(rb, s), a.fov + (b.fov - a.fov) * s));
            }
            Ease::Smooth => {}
        }

        // Tangents (units per second) from neighbouring keys.
        let tangent = |j: usize| -> Vec3 {
            let p = &k[j.saturating_sub(1)];
            let n = &k[(j + 1).min(k.len() - 1)];
            if n.t - p.t < 1e-4 {
                Vec3::ZERO
            } else {
                (n.pos() - p.pos()) / (n.t - p.t)
            }
        };
        // First/last key: stop smoothly (zero tangent) like an eased camera move.
        let ma = if i == 0 { Vec3::ZERO } else { tangent(i) } * dt;
        let mb = if i + 1 == k.len() - 1 {
            Vec3::ZERO
        } else {
            tangent(i + 1)
        } * dt;
        let (u2, u3) = (u * u, u * u * u);
        let pos = (2.0 * u3 - 3.0 * u2 + 1.0) * a.pos()
            + (u3 - 2.0 * u2 + u) * ma
            + (-2.0 * u3 + 3.0 * u2) * b.pos()
            + (u3 - u2) * mb;

        let s = u * u * (3.0 - 2.0 * u);
        let (ra, mut rb) = (a.rot(), b.rot());
        if ra.dot(rb) < 0.0 {
            rb = -rb;
        }
        let rot = ra.slerp(rb, s);
        let fov = a.fov + (b.fov - a.fov) * s;
        Some((pos, rot, fov))
    }

    pub fn load_for(&mut self, replay_file: &std::path::Path, dir: PathBuf) {
        let stem = replay_file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let file = dir.join(format!("{stem}.json"));
        self.keys.clear();
        self.selected = None;
        if let Ok(text) = std::fs::read_to_string(&file) {
            if let Ok(pf) = serde_json::from_str::<PathFile>(&text) {
                self.keys = pf.keys;
                self.sort();
                info!(
                    "loaded {} camera keyframe(s) from {}",
                    self.keys.len(),
                    file.display()
                );
            }
        }
        self.file = Some(file);
    }

    /// Keys from a saved camera path (a render's camera_path.json) without
    /// changing where edits are saved. False if it couldn't be read.
    pub fn load_keys(&mut self, file: &std::path::Path) -> bool {
        let Ok(pf) = std::fs::read_to_string(file)
            .map_err(|_| ())
            .and_then(|t| serde_json::from_str::<PathFile>(&t).map_err(|_| ()))
        else {
            return false;
        };
        self.keys = pf.keys;
        self.selected = None;
        self.sort();
        true
    }

    pub fn save(&self) {
        let Some(file) = &self.file else { return };
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let replay = file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let pf = PathFile {
            replay,
            keys: self.keys.clone(),
        };
        if let Ok(text) = serde_json::to_string_pretty(&pf) {
            let _ = std::fs::write(file, text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(t: f32, x: f32) -> Key {
        Key {
            t,
            pos: [x, 0.0, 0.0],
            rot: [0.0, 0.0, 0.0, 1.0],
            fov: 50.0,
            cam: KeyCam::Free,
            ease: Ease::Smooth,
            aperture: None,
            shake: None,
        }
    }

    #[test]
    fn passes_through_keys() {
        let p = CamPath {
            keys: vec![key(0.0, 0.0), key(1.0, 10.0), key(3.0, 20.0)],
            ..default()
        };
        for k in &p.keys {
            let (pos, _, _) = p.sample(k.t).unwrap();
            assert!((pos.x - k.pos[0]).abs() < 1e-3);
        }
        let (mid, _, _) = p.sample(0.5).unwrap();
        assert!(mid.x > 0.0 && mid.x < 10.0);
    }
}

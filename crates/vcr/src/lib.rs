//! Reader for Le Mans Ultimate `.Vcr` replay files.
//!
//! LMU uses a modified rFactor 2 replay layout:
//!
//! ```text
//! "//[[gMb1.002f (c)2016 ...]]\n"     free text header, ends at 0x0A
//! "IRSR"                              tag
//! u32  format word (0x80000008)
//! u32  absolute offset of the trailer (end of the time slices)
//! u32  0
//! time slices until the trailer:
//!     f32 time, u16 event count, then per event:
//!         u32 header  (driver = bits 0-7, size = bits 8-16, type = bits 17-22, flag = bit 29, class = bits 30-31)
//!         u8  unknown
//!         [size] payload
//! trailer: event JSON, scene/AIW/location strings, settings, driver list, start/end time
//! ```
//!
//! Class 0, types 7..=16 with a 65-byte payload are per-car state updates: the
//! last 24 bytes are position (x, y, z) and rotation (x, y, z) as `f32`.

use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum VcrError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("not an LMU replay: {0}")]
    BadMagic(&'static str),
    #[error("truncated replay at offset {0:#x}")]
    Truncated(usize),
}

/// One recorded state of a car.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub t: f32,
    pub pos: [f32; 3],
    pub rot: [f32; 3],
    /// Raw first info word (steer / throttle / pit / rpm bits in rF2).
    pub info1: u32,
    /// Raw second info word (accel / lights / damage bits in rF2).
    pub info2: u32,
    /// Engine speed, rpm (payload u16 at 6, raw / 2.89 — matches known redlines:
    /// 992 GT3 R ~9400, M4 GT3 ~7100). 0 when the car doesn't report it.
    pub rpm: f32,
    /// Throttle 0..1 (payload byte 5, 0..250).
    pub throttle: f32,
    /// Brake 0..1 (payload byte 36, 0..~200).
    pub brake: f32,
}

impl Sample {
    pub fn in_pit_lane(&self) -> bool {
        (self.info1 >> 17) & 1 == 1
    }
}

#[derive(Debug, Clone, Default)]
pub struct CarTrack {
    pub id: u8,
    pub samples: Vec<Sample>,
}

impl CarTrack {
    /// Interpolated state at time `t`. Returns `None` before the car's first
    /// sample or after its last. Large gaps (teleports to the garage) snap.
    pub fn state_at(&self, t: f32) -> Option<Sample> {
        let s = &self.samples;
        if s.is_empty() || t < s[0].t || t > s[s.len() - 1].t {
            return None;
        }
        let i = s.partition_point(|x| x.t <= t);
        if i == 0 {
            return Some(s[0]);
        }
        if i >= s.len() {
            return Some(s[s.len() - 1]);
        }
        let (a, b) = (s[i - 1], s[i]);
        let dt = b.t - a.t;
        let dist2: f32 = (0..3).map(|k| (b.pos[k] - a.pos[k]).powi(2)).sum();
        if dt <= 0.0 || dt > 1.0 || dist2 > 60.0 * 60.0 {
            return Some(a);
        }
        let f = (t - a.t) / dt;
        let mut out = a;
        // Position: cubic Hermite with tangents from the neighbouring samples, so
        // cars sampled only a few times a second follow crests and dips instead
        // of cutting straight lines through them (floating / sinking).
        let ok = |p: &Sample, q: &Sample| {
            let d = q.t - p.t;
            d > 0.0 && d <= 1.0 && (0..3).map(|k| (q.pos[k] - p.pos[k]).powi(2)).sum::<f32>() < 60.0 * 60.0
        };
        let prev = (i >= 2 && ok(&s[i - 2], &a)).then(|| s[i - 2]);
        let next = (i + 1 < s.len() && ok(&b, &s[i + 1])).then(|| s[i + 1]);
        let (f2, f3) = (f * f, f * f * f);
        let (h00, h10, h01, h11) = (2.0 * f3 - 3.0 * f2 + 1.0, f3 - 2.0 * f2 + f, -2.0 * f3 + 3.0 * f2, f3 - f2);
        for k in 0..3 {
            let lin = (b.pos[k] - a.pos[k]) / dt;
            let ma = prev.map_or(lin, |p| (b.pos[k] - p.pos[k]) / (b.t - p.t)) * dt;
            let mb = next.map_or(lin, |n| (n.pos[k] - a.pos[k]) / (n.t - a.t)) * dt;
            out.pos[k] = h00 * a.pos[k] + h10 * ma + h01 * b.pos[k] + h11 * mb;
            out.rot[k] = lerp_angle(a.rot[k], b.rot[k], f);
        }
        out.rpm = a.rpm + (b.rpm - a.rpm) * f;
        out.throttle = a.throttle + (b.throttle - a.throttle) * f;
        out.brake = a.brake + (b.brake - a.brake) * f;
        out.t = t;
        Some(out)
    }

    /// True if the car actually moved (not parked in the garage the whole session).
    pub fn moved(&self) -> bool {
        let Some(first) = self.samples.first() else {
            return false;
        };
        self.samples.iter().any(|s| {
            (0..3)
                .map(|k| (s.pos[k] - first.pos[k]).powi(2))
                .sum::<f32>()
                > 100.0 * 100.0
        })
    }
}

fn lerp_angle(a: f32, b: f32, f: f32) -> f32 {
    let mut d = b - a;
    while d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    }
    while d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    a + d * f
}

#[derive(Debug, Clone, Default)]
pub struct Driver {
    pub id: u8,
    pub name: String,
    pub vehicle: String,
    pub vehicle_uid: String,
    pub team: String,
    pub number: String,
    pub entry_time: f32,
    pub exit_time: f32,
}

#[derive(Debug, Clone, Default)]
pub struct TrackInfo {
    pub event_json: String,
    pub scene: String,
    pub aiw: String,
    pub location: String,
    pub version: String,
    pub install_path: String,
    /// Session start time of day (minutes after midnight), from the settings
    /// block after the install path; None = the track's default.
    pub start_minutes: Option<u16>,
    /// Session time scale (1 = real time).
    pub time_scale: Option<u8>,
    /// eventType from the event JSON is "Hosted" (online: the local game
    /// settings don't describe it).
    pub hosted: bool,
}

#[derive(Debug, Clone, Default)]
pub struct EventStats {
    /// (class, type) -> count
    pub counts: BTreeMap<(u8, u8), u32>,
}

#[derive(Debug, Clone, Default)]
pub struct Replay {
    pub header: String,
    pub format: u32,
    pub frame_count: usize,
    pub start_time: f32,
    pub end_time: f32,
    pub cars: BTreeMap<u8, CarTrack>,
    pub drivers: Vec<Driver>,
    pub track: TrackInfo,
    pub stats: EventStats,
    /// The file was cut off mid-write; frames up to the cut are still loaded.
    pub truncated: bool,
}

impl Replay {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, VcrError> {
        let data = std::fs::read(path)?;
        Self::parse(&data)
    }

    pub fn driver(&self, id: u8) -> Option<&Driver> {
        self.drivers.iter().find(|d| d.id == id)
    }

    pub fn parse(d: &[u8]) -> Result<Self, VcrError> {
        let nl = d
            .iter()
            .position(|&b| b == b'\n')
            .ok_or(VcrError::BadMagic("no header line"))?;
        let header = String::from_utf8_lossy(&d[..nl]).trim().to_string();
        let mut r = Reader { d, p: nl + 1 };
        if r.bytes(4)? != b"IRSR" {
            return Err(VcrError::BadMagic("missing IRSR tag"));
        }
        let format = r.u32()?;
        let mut trailer = r.u32()? as usize;
        let _zero = r.u32()?;
        let mut replay = Replay {
            header,
            format,
            ..Default::default()
        };
        if trailer > d.len() || trailer < r.p {
            trailer = d.len(); // never finished writing: no trailer
            replay.truncated = true;
        }
        let mut first_t = None;
        let mut last_t = 0.0;

        // A replay cut off mid-write (game crash) still plays up to the cut.
        let mut r = Reader {
            d: &d[..trailer],
            p: r.p,
        };
        while r.p < trailer {
            let Ok(t) = r.f32() else {
                replay.truncated = true;
                break;
            };
            let Ok(n) = r.u16() else {
                replay.truncated = true;
                break;
            };
            first_t.get_or_insert(t);
            last_t = t;
            if parse_frame(&mut r, t, n, &mut replay).is_err() {
                replay.truncated = true;
                break;
            }
            replay.frame_count += 1;
        }
        replay.start_time = first_t.unwrap_or(0.0);
        replay.end_time = last_t;

        parse_trailer(&d[trailer..], &mut replay);
        Ok(replay)
    }
}

/// What the replay browser shows, read without parsing the whole file:
/// the header, the trailer (track, drivers) and the last ~4 MB of frames.
#[derive(Debug, Clone, Default)]
pub struct Summary {
    pub scene: String,
    pub location: String,
    pub start_time: f32,
    pub end_time: f32,
    pub drivers: usize,
    pub vehicles: Vec<String>,
    pub truncated: bool,
}

impl Summary {
    pub fn duration(&self) -> f32 {
        (self.end_time - self.start_time).max(0.0)
    }
}

pub fn summarize(path: impl AsRef<Path>) -> Result<Summary, VcrError> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len() as usize;
    let mut head = vec![0u8; size.min(4096)];
    f.read_exact(&mut head)?;
    let nl = head
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(VcrError::BadMagic("no header line"))?;
    let mut r = Reader { d: &head, p: nl + 1 };
    if r.bytes(4)? != b"IRSR" {
        return Err(VcrError::BadMagic("missing IRSR tag"));
    }
    let _format = r.u32()?;
    let trailer = r.u32()? as usize;
    let _zero = r.u32()?;
    let body = r.p;
    let mut s = Summary::default();
    s.start_time = r.f32().unwrap_or(0.0);
    let end = if trailer >= body && trailer <= size {
        trailer
    } else {
        s.truncated = true;
        size
    };
    if !s.truncated {
        let mut t = Vec::with_capacity(size - trailer);
        f.seek(SeekFrom::Start(trailer as u64))?;
        f.read_to_end(&mut t)?;
        let mut rep = Replay::default();
        parse_trailer(&t, &mut rep);
        s.scene = rep.track.scene;
        s.location = rep.track.location;
        s.drivers = rep.drivers.len();
        s.vehicles = rep.drivers.into_iter().map(|d| d.vehicle).collect();
    }
    // Last frame time: find an offset in the tail where the frame chain
    // parses cleanly and ends exactly at the end of the frame data.
    let w = (4usize << 20).min(end.saturating_sub(body));
    let mut d = vec![0u8; w];
    f.seek(SeekFrom::Start((end - w) as u64))?;
    f.read_exact(&mut d)?;
    s.end_time = s.start_time;
    'outer: for start in 0..w.saturating_sub(6) {
        let mut r = Reader { d: &d, p: start };
        let mut last: Option<f32> = None;
        let mut frames = 0;
        while r.p < w {
            let (Ok(t), Ok(n)) = (r.f32(), r.u16()) else { continue 'outer };
            if !(0.0..1.0e6).contains(&t) || n > 400 || last.is_some_and(|l| t < l) {
                continue 'outer;
            }
            for _ in 0..n {
                let Ok(h) = r.u32() else { continue 'outer };
                if r.bytes(1 + ((h >> 8) & 0x1ff) as usize).is_err() {
                    continue 'outer;
                }
            }
            last = Some(t);
            frames += 1;
        }
        if r.p == w && (frames >= 20 || start == 0) {
            if let Some(l) = last {
                s.end_time = l;
            }
            break;
        }
    }
    Ok(s)
}

fn parse_frame(r: &mut Reader, t: f32, n: u16, replay: &mut Replay) -> Result<(), VcrError> {
    for _ in 0..n {
        let h = r.u32()?;
        let _unk = r.u8()?;
        let drv = (h & 0xff) as u8;
        let size = ((h >> 8) & 0x1ff) as usize;
        let typ = ((h >> 17) & 0x3f) as u8;
        // Bit 29 is a flag (set in race sessions), not part of the class.
        let class = (h >> 30) as u8;
        let payload = r.bytes(size)?;
        *replay.stats.counts.entry((class, typ)).or_default() += 1;

        if class == 0 && (7..=16).contains(&typ) && size == 65 {
            let f = |o: usize| f32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            let pos = [f(41), f(45), f(49)];
            if pos.iter().any(|v| !v.is_finite() || v.abs() > 1.0e6) {
                continue; // "not placed yet" sentinel (1e18)
            }
            let u = |o: usize| u32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            replay
                .cars
                .entry(drv)
                .or_insert_with(|| CarTrack {
                    id: drv,
                    samples: Vec::new(),
                })
                .samples
                .push(Sample {
                    t,
                    pos,
                    rot: [f(53), f(57), f(61)],
                    info1: u(0),
                    info2: u(4),
                    rpm: {
                        let raw = u16::from_le_bytes([payload[6], payload[7]]) as f32;
                        if raw > 1000.0 { raw / 2.89 } else { 0.0 }
                    },
                    throttle: (payload[5] as f32 / 250.0).min(1.0),
                    brake: (payload[36] as f32 / 192.0).min(1.0),
                });
        }
    }
    Ok(())
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], VcrError> {
        let s = self
            .d
            .get(self.p..self.p + n)
            .ok_or(VcrError::Truncated(self.p))?;
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, VcrError> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, VcrError> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, VcrError> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, VcrError> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn str32(&mut self) -> Result<String, VcrError> {
        let n = self.u32()? as usize;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
    fn str8(&mut self) -> Result<String, VcrError> {
        let n = self.u8()? as usize;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
}

fn parse_trailer(t: &[u8], replay: &mut Replay) {
    let mut r = Reader { d: t, p: 0 };
    let mut info = TrackInfo::default();
    let ok = (|| -> Result<(), VcrError> {
        info.event_json = r.str32()?;
        info.scene = r.str32()?;
        info.aiw = r.str32()?;
        info.location = r.str32()?;
        info.version = r.str32()?;
        let _uid = r.str32()?;
        info.install_path = r.str32()?;
        Ok(())
    })();
    if ok.is_ok() {
        // settings block: [+2] u16 start minutes (0xFFFF = default), [+45] u8 time scale
        if let Some(b) = t.get(r.p..r.p + 46) {
            let m = u16::from_le_bytes([b[2], b[3]]);
            info.start_minutes = (m < 1440).then_some(m);
            info.time_scale = (1..=60).contains(&b[45]).then_some(b[45]);
        }
        info.hosted = info.event_json.contains("\"eventType\":\"Hosted\"");
        replay.track = info;
    }
    // The settings block between the path and the driver list isn't decoded
    // yet, so find the driver list by trying each offset for a count that
    // parses cleanly.
    let start = r.p;
    for off in start..t.len().saturating_sub(4) {
        let count = u16::from_le_bytes([t[off], t[off + 1]]) as usize;
        if count == 0 || count > 200 {
            continue;
        }
        let mut rr = Reader { d: t, p: off + 2 };
        if let Some(list) = try_drivers(&mut rr, count) {
            replay.drivers = list;
            return;
        }
    }
}

fn try_drivers(r: &mut Reader, count: usize) -> Option<Vec<Driver>> {
    let printable = |s: &str| !s.is_empty() && s.chars().all(|c| !c.is_control());
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let _flags = r.u16().ok()?;
        let id = r.u8().ok()?;
        let name = r.str8().ok()?;
        let vehicle = r.str8().ok()?;
        let vehicle_uid = r.str8().ok()?;
        let team = r.str8().ok()?;
        let number = r.str8().ok()?;
        let _unk = r.bytes(16).ok()?;
        let entry_time = r.f32().ok()?;
        let exit_time = r.f32().ok()?;
        let _pad = r.u8().ok()?;
        if !printable(&name) || !printable(&vehicle) {
            return None;
        }
        out.push(Driver {
            id,
            name,
            vehicle,
            vehicle_uid,
            team,
            number,
            entry_time,
            exit_time,
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_wraps() {
        let a = lerp_angle(3.0, -3.0, 0.5);
        assert!((a.abs() - std::f32::consts::PI).abs() < 0.2);
    }

    #[test]
    fn sample_replays() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../samples");
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().map(|x| x.eq_ignore_ascii_case("vcr")) != Some(true) {
                continue;
            }
            let r = Replay::open(&p).expect("parse");
            assert!(r.frame_count > 100, "{p:?}");
            assert!(!r.cars.is_empty());
            assert!(!r.drivers.is_empty(), "drivers missing in {p:?}");
        }
    }
}

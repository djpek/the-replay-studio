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
    /// Brake pedal 0..1 (payload byte 36, lower six bits).
    pub brake: f32,
    /// How far each wheel is pushed up into the body, in 1/2048 m (left front, right front, left rear, right rear;
    /// + = squeezed in). Zero is somewhere above where the wheel stands: a parked car has about -20 to -80.
    pub susp: [i16; 4],
    /// How fast each wheel turns, in 1/16 rad/s (0 = locked).
    pub wheel: [i16; 4],
    /// The steering wheel, -1..1 of its lock, + = right. 18 bits, with every kick of the force feedback in it.
    pub steer: f32,
    /// Driver aids at work (payload byte 36, top two bits): 1 = ABS, 2 = traction control cutting the engine.
    pub aids: u8,
    /// What has come off the car (payload byte 0): bits 0-3 the wheels (left front, right front, left rear, right rear),
    /// bit 5 the rear wing. Goes back to 0 in the garage.
    pub off: u8,
}

/// One `susp` step in metres.
pub const SUSP_M: f32 = 1.0 / 2048.0;

impl Sample {
    pub fn in_pit_lane(&self) -> bool {
        (self.info2 >> 17) & 1 == 1 // (seen in race replays: on from the pit entry line to the exit line)
    }
}

/// Something a car touched, as the game recorded it (class 0, type 17).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    pub t: f32,
    /// Where on the car, m from its origin: to its left, up, forwards.
    pub at: [f32; 3],
    /// How hard: under 100 a touch, thousands a crash.
    pub force: f32,
    /// The other car, or None for a wall, a kerb or a part that lies about.
    pub other: Option<u8>,
    /// First bytes of the id of the surface it touched.
    pub surface: u32,
}

/// A part that came off a car, on its way (class 1, type 4): the game keeps its real path for 55 s, four times a second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flying {
    pub t: f32,
    /// World position like a car's.
    pub pos: [f32; 3],
    /// Turn as a quaternion (w, x, y, z), the game's axes.
    pub quat: [f32; 4],
}

#[derive(Debug, Clone, Default)]
pub struct CarTrack {
    pub id: u8,
    pub contacts: Vec<Contact>,
    /// The rear wing once it is off.
    pub wing: Vec<Flying>,
    pub samples: Vec<Sample>,
    /// Brake discs, about ten times a second: time and temperature (deg C) of left front, right front, left rear, right rear.
    pub discs: Vec<(f32, [f32; 4])>,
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
        out.steer = a.steer + (b.steer - a.steer) * f;
        for k in 0..4 {
            out.susp[k] = (a.susp[k] as f32 + (b.susp[k] as f32 - a.susp[k] as f32) * f).round() as i16;
            out.wheel[k] = (a.wheel[k] as f32 + (b.wheel[k] as f32 - a.wheel[k] as f32) * f).round() as i16;
        }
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
    /// The session's damage multiplier, per cent: 100 in online races, 0 in a private practice without damage.
    pub damage: Option<u32>,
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
        let path = path.as_ref();
        if let Some(r) = open_parallel(path) {
            return Ok(r);
        }
        let data = std::fs::read(path)?;
        Self::parse(&data)
    }

    fn take(&mut self, tab: Tables) {
        for (class, types) in tab.counts.iter().enumerate() {
            for (typ, &c) in types.iter().enumerate().filter(|(_, &c)| c > 0) {
                *self.stats.counts.entry((class as u8, typ as u8)).or_default() += c;
            }
        }
        for (id, (samples, discs)) in tab.cars.into_iter().zip(tab.discs).enumerate().filter(|(_, (v, _))| !v.is_empty()) {
            let id = id as u8;
            let c = self.cars.entry(id).or_insert_with(|| CarTrack { id, ..Default::default() });
            c.samples.extend(samples);
            c.discs.extend(discs);
        }
        self.touches(&tab.contacts, &tab.wings);
    }

    /// A wheel that stands still has its angle in the place of its speed (hundreds of rad/s, the same in every sample): that's 0.
    fn still_wheels(&mut self) {
        for c in self.cars.values_mut() {
            let s = &mut c.samples;
            let raw: Vec<[i16; 4]> = s.iter().map(|x| x.wheel).collect();
            for i in 0..s.len() {
                let stands = |a: usize, b: usize| {
                    let (dt, d) = (s[b].t - s[a].t, (0..3).map(|k| (s[b].pos[k] - s[a].pos[k]).powi(2)).sum::<f32>().sqrt());
                    dt < 2.0 && d < 0.4 * dt.max(0.01)
                };
                let (p, n) = (i.saturating_sub(1), (i + 1).min(s.len() - 1));
                let rest = (p != i && stands(p, i)) || (n != i && stands(i, n));
                for k in 0..4 {
                    let same = (p != i && (raw[p][k] as i32 - raw[i][k] as i32).abs() <= 24) || (n != i && (raw[n][k] as i32 - raw[i][k] as i32).abs() <= 24);
                    if (raw[i][k] as i32).abs() > 6400 || (rest && same && raw[i][k].abs() > 40) {
                        s[i].wheel[k] = 0;
                    }
                }
            }
        }
    }

    fn touches(&mut self, contacts: &[(u8, Contact)], wings: &[(u8, Flying)]) {
        for (id, x) in contacts {
            if let Some(c) = self.cars.get_mut(id) {
                c.contacts.push(*x);
            }
        }
        for (id, x) in wings {
            if let Some(c) = self.cars.get_mut(id) {
                c.wing.push(*x);
            }
        }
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
        // (counted and collected in plain tables: a big race has tens of millions of records)
        let mut tab = Tables::new();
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
            if parse_frame(&mut r, t, n, &mut tab).is_err() {
                replay.truncated = true;
                break;
            }
            replay.frame_count += 1;
        }
        replay.take(tab);
        replay.start_time = first_t.unwrap_or(0.0);
        replay.end_time = last_t;

        parse_trailer(&d[trailer..], &mut replay);
        replay.still_wheels();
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

struct Tables {
    counts: [[u32; 64]; 4],
    cars: Vec<Vec<Sample>>,
    discs: Vec<Vec<(f32, [f32; 4])>>,
    contacts: Vec<(u8, Contact)>,
    wings: Vec<(u8, Flying)>,
}

/// 22, 20 and 22 bits of a place, in 1/64, 1/128 and 1/64 m
fn place(b: &[u8]) -> [f32; 3] {
    let (p, q) = (u32::from_le_bytes(b[..4].try_into().unwrap()), u32::from_le_bytes(b[4..8].try_into().unwrap()));
    let y = ((p >> 22) | (q >> 22) << 10) << 12;
    [((p << 10) as i32 >> 10) as f32 / 64.0, (y as i32 >> 12) as f32 / 128.0, ((q << 10) as i32 >> 10) as f32 / 64.0]
}

/// a turn in 32 bits: which of the four is the largest (top two bits), the other three with ten bits each
fn turn(v: u32) -> [f32; 4] {
    let c = |k: u32| (((v >> (10 * k)) & 1023) as f32 - 511.0) / 511.0 * std::f32::consts::FRAC_1_SQRT_2;
    let (a, b, d) = (c(0), c(1), c(2));
    let big = (1.0 - a * a - b * b - d * d).max(0.0).sqrt();
    match v >> 30 {
        0 => [big, a, b, d],
        1 => [a, big, b, d],
        2 => [a, b, big, d],
        _ => [a, b, d, big],
    }
}

impl Tables {
    fn new() -> Self {
        Tables { counts: [[0; 64]; 4], cars: (0..256).map(|_| Vec::new()).collect(), discs: (0..256).map(|_| Vec::new()).collect(), contacts: Vec::new(), wings: Vec::new() }
    }
}

/// A spot in `d` where a frame starts: one from which 40 frames in a row make sense.
fn find_frame(d: &[u8]) -> Option<usize> {
    'spot: for start in 0..d.len().min(4 << 20) {
        let mut r = Reader { d, p: start };
        let mut last: Option<f32> = None;
        for _ in 0..40 {
            let (Ok(t), Ok(n)) = (r.f32(), r.u16()) else { continue 'spot };
            if !(0.01..1.0e6).contains(&t) || n > 2000 || last.is_some_and(|l| t < l || t > l + 5.0) {
                continue 'spot;
            }
            for _ in 0..n {
                let Ok(h) = r.u32() else { continue 'spot };
                if r.bytes(1 + ((h >> 8) & 0x1ff) as usize).is_err() {
                    continue 'spot;
                }
            }
            last = Some(t);
        }
        return Some(start);
    }
    None
}

/// `job(0..k)` shared out over the cores; each core has a buffer to use.
fn share<T: Send>(cores: usize, k: usize, job: impl Fn(usize, &mut Vec<u8>) -> Option<T> + Sync) -> Vec<Option<T>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut got: Vec<(usize, Option<T>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..cores.min(k))
            .map(|_| {
                s.spawn(|| {
                    let (mut mine, mut buf) = (Vec::new(), Vec::new());
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= k {
                            return mine;
                        }
                        mine.push((i, job(i, &mut buf)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    got.sort_by_key(|g| g.0);
    got.into_iter().map(|g| g.1).collect()
}

/// A replay read by every core at once. First a frame's start is looked for at evenly spaced places in the file, then
/// each core parses from one of them to the next. A piece has to end exactly where the next one starts; if one doesn't
/// (a small or cut-off file, a spot mistaken for a frame) the answer is None and it's read in one go instead.
fn open_parallel(path: &Path) -> Option<Replay> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(path).ok()?;
    let size = f.metadata().ok()?.len() as usize;
    if size < 48 << 20 {
        return None;
    }
    let mut head = vec![0u8; 4096];
    f.read_exact_at(&mut head, 0).ok()?;
    let nl = head.iter().position(|&b| b == b'\n')?;
    let mut r = Reader { d: &head, p: nl + 1 };
    if r.bytes(4).ok()? != b"IRSR" {
        return None;
    }
    let format = r.u32().ok()?;
    let trailer = r.u32().ok()? as usize;
    r.u32().ok()?;
    let body = r.p;
    if trailer > size || trailer < body {
        return None;
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let k = ((trailer - body) / (6 << 20)).max(1);
    let mut at = share(cores, k, |i, buf| {
        if i == 0 {
            return Some(body);
        }
        let a = body + (trailer - body) / k * i;
        let len = (2 << 20).min(trailer - a);
        buf.resize(len, 0);
        f.read_exact_at(buf, a as u64).ok()?;
        find_frame(buf).map(|p| a + p)
    });
    at.push(Some(trailer));
    let at: Vec<usize> = at.into_iter().flatten().collect();
    if at.len() != k + 1 || at.windows(2).any(|w| w[1] <= w[0]) {
        return None;
    }
    // first time, last time, frames, tables of each piece
    let got = share(cores, k, |i, buf| {
        // (one buffer per core, used again and again: fresh memory costs more than the reading)
        let len = at[i + 1] - at[i];
        if buf.len() < len {
            buf.resize(len, 0);
        }
        f.read_exact_at(&mut buf[..len], at[i] as u64).ok()?;
        let mut r = Reader { d: &buf[..len], p: 0 };
        let mut tab = Tables::new();
        let (mut first, mut last, mut frames) = (None, 0.0, 0);
        while r.p < len {
            let (t, n) = (r.f32().ok()?, r.u16().ok()?);
            first.get_or_insert(t);
            last = t;
            parse_frame(&mut r, t, n, &mut tab).ok()?;
            frames += 1;
        }
        Some((first?, last, frames, tab))
    });
    let mut rep = Replay { header: String::from_utf8_lossy(&head[..nl]).trim().to_string(), format, ..Default::default() };
    let mut tabs = Vec::with_capacity(k);
    for (i, p) in got.into_iter().enumerate() {
        let (first, last, frames, tab): (f32, f32, usize, Tables) = p?;
        if i == 0 {
            rep.start_time = first;
        }
        rep.end_time = last;
        rep.frame_count += frames;
        tabs.push(tab);
    }
    // each car's samples joined up, a car per core
    let ids: Vec<usize> = (0..256).filter(|&id| tabs.iter().any(|t| !t.cars[id].is_empty())).collect();
    let cars = share(cores, ids.len(), |i, _| {
        let id = ids[i];
        let mut samples = Vec::with_capacity(tabs.iter().map(|t| t.cars[id].len()).sum());
        for t in &tabs {
            samples.extend_from_slice(&t.cars[id]);
        }
        let discs = tabs.iter().flat_map(|t| t.discs[id].iter().copied()).collect();
        Some(CarTrack { id: id as u8, samples, discs, ..Default::default() })
    });
    for c in cars {
        let c = c?;
        rep.cars.insert(c.id, c);
    }
    for t in &tabs {
        rep.touches(&t.contacts, &t.wings);
        for (class, types) in t.counts.iter().enumerate() {
            for (typ, &c) in types.iter().enumerate().filter(|(_, &c)| c > 0) {
                *rep.stats.counts.entry((class as u8, typ as u8)).or_default() += c;
            }
        }
    }
    // (giving back hundreds of MB takes a moment too: not while someone waits)
    std::thread::spawn(move || drop(tabs));
    let mut t = vec![0u8; size - trailer];
    f.read_exact_at(&mut t, trailer as u64).ok()?;
    parse_trailer(&t, &mut rep);
    rep.still_wheels();
    Some(rep)
}

fn parse_frame(r: &mut Reader, t: f32, n: u16, tab: &mut Tables) -> Result<(), VcrError> {
    for _ in 0..n {
        let h = r.u32()?;
        let _unk = r.u8()?;
        let drv = (h & 0xff) as u8;
        let size = ((h >> 8) & 0x1ff) as usize;
        let typ = ((h >> 17) & 0x3f) as u8;
        // Bit 29 is a flag (set in race sessions), not part of the class.
        let class = (h >> 30) as u8;
        let payload = r.bytes(size)?;
        tab.counts[class as usize][typ as usize] += 1;

        if class == 0 && (7..=16).contains(&typ) && size == 65 {
            let f = |o: usize| f32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            let pos = [f(41), f(45), f(49)];
            if pos.iter().any(|v| !v.is_finite() || v.abs() > 1.0e6) {
                continue; // "not placed yet" sentinel (1e18)
            }
            let u = |o: usize| u32::from_le_bytes(payload[o..o + 4].try_into().unwrap());
            tab.cars[drv as usize].push(Sample {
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
                    // the lower six bits; bit 6 is set through hard braking (ABS), bit 7 in 20-100 ms bursts while the
                    // throttle is cut without a gear change (traction control)
                    aids: payload[36] >> 6,
                    off: payload[0],
                    brake: (payload[36] & 63) as f32 / 63.0,
                    // 18 bits over bytes 3, 4 and the lowest two of 5 (throttle has the other six)
                    steer: ((payload[3] as i32 | (payload[4] as i32) << 8 | (payload[5] as i32 & 3) << 16) - 131072) as f32 / 131072.0,
                    // one u32 a wheel at 16, 20, 24, 28: 18 bits of turning speed (less 8192), 14 bits of travel, both signed
                    susp: std::array::from_fn(|k| (u(16 + 4 * k) as i32 >> 18) as i16),
                    wheel: std::array::from_fn(|k| {
                        ((((u(16 + 4 * k) << 14) as i32) >> 14) + 8192).clamp(i16::MIN as i32, i16::MAX as i32) as i16
                    }),
                });
        }
        if class <= 1 && typ == 17 && size == 33 {
            let p = place(payload);
            tab.contacts.push((drv, Contact {
                t,
                at: [p[0], p[1], -p[2]],
                force: f32::from_le_bytes(payload[8..12].try_into().unwrap()),
                other: (payload[32] < 104).then_some(payload[32]),
                surface: u32::from_be_bytes(payload[12..16].try_into().unwrap()),
            }));
        }
        // (the low bit of its number is set for a rear wing; the first of a path is where it sat on the car, the last nowhere)
        if class == 1 && typ == 4 && size == 24 && payload[1] == 0 && payload[0] & 1 == 1 {
            let pos = place(&payload[2..]);
            tab.wings.push((payload[0] >> 1, Flying { t, pos, quat: turn(u32::from_le_bytes(payload[10..14].try_into().unwrap())) }));
        }
        // four wheels of 4 bytes (load, slip), then 10 bits a disc, right rear first, left front last. Against LMU's own telemetry
        // (my car, Spa, 14 Dec): r = 0.92-0.94, telemetry = 1.36 x - 230
        if class == 0 && typ == 15 && (size == 24 || size == 37) {
            let v = payload[19..24].iter().rev().fold(0u64, |a, b| a << 8 | *b as u64);
            let c = |k: u32| ((v >> (10 * k)) & 1023) as f32 * 1.36 - 230.0;
            tab.discs[drv as usize].push((t, [c(3), c(2), c(1), c(0)].map(|x| x.max(20.0))));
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
        // settings block: [+2] u16 start minutes (0xFFFF = default), [+4] fuel and [+8] tyre wear multipliers, [+12] damage (%),
        // [+45] u8 time scale
        if let Some(b) = t.get(r.p..r.p + 46) {
            let m = u16::from_le_bytes([b[2], b[3]]);
            info.start_minutes = (m < 1440).then_some(m);
            info.time_scale = (1..=60).contains(&b[45]).then_some(b[45]);
            let d = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
            info.damage = (d <= 1000).then_some(d);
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

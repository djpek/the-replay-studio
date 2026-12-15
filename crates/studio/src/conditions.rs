//! Time of day and weather. LMU replays don't store them (the event stream
//! and trailer have no weather or clock), so they are set here: pre-filled
//! from the player's LMU session settings for this track and session
//! (UserData/player/Settings.JSON start times, Settings/<track>/<scene>s.wet
//! weather), changeable in the Conditions panel. The sun follows the time of
//! day using the track's latitude / date / time zone from its .gdb.

use bevy::prelude::*;

/// LMU's sky / weather steps (the .wet "Sky" values).
pub const SKIES: [&str; 11] = [
    "Clear",
    "Light clouds",
    "Partially cloudy",
    "Mostly cloudy",
    "Overcast",
    "Cloudy, drizzle",
    "Cloudy, light rain",
    "Overcast, light rain",
    "Overcast, rain",
    "Overcast, heavy rain",
    "Overcast, storm",
];

#[derive(Resource, Clone, Debug)]
pub struct Conditions {
    /// local time of day at the replay's start (hours, 0..24)
    pub hour: f32,
    /// clock speed (LMU time scale: 1 = real time)
    pub time_scale: f32,
    /// SKIES index
    pub sky: usize,
    /// solar time minus the track's clock time (hours: longitude, time zone, summer time)
    pub solar_offset: f32,
    /// compass offset for the sun (track models aren't aligned to north)
    pub north_deg: f32,
    pub lat: f32,
    /// day of the year
    pub day: f32,
    pub source: String,
    pub open: bool,
    /// set when changed, so the sun is updated
    pub dirty: bool,
    /// the replay itself said when the session started
    pub hour_from_replay: bool,
    /// LMU telemetry's weather has been applied
    pub telem_done: bool,
}

impl Default for Conditions {
    fn default() -> Self {
        Self {
            hour: 14.0,
            time_scale: 1.0,
            sky: 1,
            solar_offset: 0.0,
            north_deg: 0.0,
            lat: 45.0,
            day: 172.0,
            source: String::new(),
            open: false,
            dirty: true,
            hour_from_replay: false,
            telem_done: false,
        }
    }
}

impl Conditions {
    /// cloud cover 0..1
    pub fn clouds(&self) -> f32 {
        [0.0, 0.2, 0.4, 0.65, 0.95, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0][self.sky.min(10)]
    }
    /// rain intensity 0..1
    pub fn rain(&self) -> f32 {
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.3, 0.4, 0.65, 0.85, 1.0][self.sky.min(10)]
    }
    /// Sun direction (unit vector pointing from the sun to the scene, Bevy
    /// frame) at replay time `t` (seconds from the replay's start).
    pub fn sun_dir(&self, t: f32) -> Vec3 {
        let hour = (self.hour + self.solar_offset + t * self.time_scale / 3600.0).rem_euclid(24.0);
        let (el, az) = sun_position(self.lat, self.day, hour);
        // az: compass bearing (0 = north, 90 = east); track north = -Z turned by north_deg
        let b = (az + self.north_deg).to_radians();
        let to_sun = Vec3::new(b.sin() * el.cos(), el.sin(), -b.cos() * el.cos());
        -to_sun.normalize()
    }
    pub fn elevation_deg(&self, t: f32) -> f32 {
        let hour = (self.hour + self.solar_offset + t * self.time_scale / 3600.0).rem_euclid(24.0);
        sun_position(self.lat, self.day, hour).0.to_degrees()
    }
}

/// Solar elevation and azimuth (radians, degrees) for latitude, day of year
/// and local solar time.
pub fn sun_position(lat: f32, day: f32, hour: f32) -> (f32, f32) {
    let decl = (23.44f32).to_radians() * ((360.0 / 365.0) * (day - 81.0)).to_radians().sin();
    let ha = (15.0 * (hour - 12.0)).to_radians();
    let la = lat.to_radians();
    let sin_el = la.sin() * decl.sin() + la.cos() * decl.cos() * ha.cos();
    let el = sin_el.clamp(-1.0, 1.0).asin();
    let cos_az = ((decl.sin() - el.sin() * la.sin()) / (el.cos() * la.cos()).max(1e-4)).clamp(-1.0, 1.0);
    let mut az = cos_az.acos().to_degrees();
    if ha > 0.0 {
        az = 360.0 - az;
    }
    (el, az)
}

fn lmu_dir() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    std::path::PathBuf::from(format!("{home}/.steam/debian-installation/steamapps/common/Le Mans Ultimate/UserData"))
}

/// Track latitude, day of year and the .gdb's default start time from the
/// extracted location files.
fn track_info(location: &str, scene: &str) -> Option<(f32, f32, Option<f32>, f32)> {
    let home = std::env::var("HOME").unwrap_or_default();
    let stem = scene.trim_end_matches(".scn").trim_end_matches(".SCN").to_lowercase();
    let base = std::path::PathBuf::from(format!("{home}/lmu-analysis/batch_output/Locations/{location}/Extracted"));
    let mut found = None;
    for ver in std::fs::read_dir(&base).ok()?.flatten() {
        if let Ok(rd) = std::fs::read_dir(ver.path().join("files")) {
            for f in rd.flatten() {
                let n = f.file_name().to_string_lossy().to_lowercase();
                if n == format!("{stem}.gdb") || (found.is_none() && n.ends_with(".gdb")) {
                    found = Some(f.path());
                }
            }
        }
    }
    let text = std::fs::read_to_string(found?).ok()?;
    let val = |k: &str| -> Option<String> {
        text.lines()
            .find(|l| l.trim_start().to_lowercase().starts_with(&k.to_lowercase()))
            .and_then(|l| l.split_once('='))
            .map(|(_, v)| v.split("//").next().unwrap_or("").trim().to_string())
    };
    let lat = val("Latitude")?.parse().ok()?;
    let months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
    let day = val("RaceDate")
        .and_then(|d| {
            let dl = d.to_lowercase();
            let m = months.iter().position(|m| dl.starts_with(m))?;
            let dd: f32 = dl.split_whitespace().nth(1)?.trim_matches(',').parse().ok()?;
            Some([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][m] as f32 + dd)
        })
        .unwrap_or(172.0);
    let start = val("TestDaystart").and_then(|s| {
        let (h, m) = s.split_once(':')?;
        Some(h.trim().parse::<f32>().ok()? + m.trim().parse::<f32>().ok()? / 60.0)
    });
    // LMU's clock is the track's local time (with summer time); the sun
    // follows solar time: offset = longitude/15 - (timezone + DST)
    let lon: Option<f32> = val("Longitude").and_then(|v| v.parse().ok());
    let tz: Option<f32> = val("TimezoneRelativeGMT").and_then(|v| v.parse().ok());
    let dst = val("DSTRange")
        .and_then(|r| {
            let n: Vec<f32> = r.trim_matches(|c| c == '(' || c == ')').split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let (a, b) = (*n.first()?, *n.get(1)?);
            Some(if a <= b { day >= a && day <= b } else { day >= a || day <= b })
        })
        .unwrap_or(false);
    let solar = match (lon, tz) {
        (Some(lon), Some(tz)) => lon / 15.0 - tz - if dst { 1.0 } else { 0.0 },
        _ => 0.0,
    };
    Some((lat, day, start, solar))
}

/// Session time of day and clock speed from the replay itself; for sessions
/// set up on this PC (not online) the player's LMU settings and the track's
/// .wet file fill in the weather. LMU's telemetry of the session, when there is
/// one, then gives the actual weather (see apply_conditions).
/// `replay_start`: session time (s) of the replay's first frame.
pub fn from_lmu(info: &vcr::TrackInfo, replay_start: f32) -> Conditions {
    let mut c = Conditions::default();
    let mut src = vec![];
    let session = serde_json::from_str::<serde_json::Value>(&info.event_json)
        .ok()
        .and_then(|v| v.get("session").and_then(|s| s.as_str()).map(|s| s.to_uppercase()))
        .unwrap_or_default();
    if let Some((lat, day, start, solar)) = track_info(&info.location, &info.scene) {
        c.lat = lat;
        c.day = day;
        c.solar_offset = solar;
        if let Some(s) = start {
            c.hour = s;
        }
        src.push("track date/latitude");
    }
    // an online session's conditions come from the server, not this PC's settings
    let local = !info.hosted;
    if let Some(v) = local.then(|| std::fs::read_to_string(lmu_dir().join("player/Settings.JSON")).ok()).flatten()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    {
        let find = |key: &str| -> Option<f64> {
            fn walk(v: &serde_json::Value, key: &str) -> Option<f64> {
                match v {
                    serde_json::Value::Object(m) => {
                        m.get(key).and_then(|x| x.as_f64()).or_else(|| m.values().find_map(|x| walk(x, key)))
                    }
                    _ => None,
                }
            }
            walk(&v, key)
        };
        let key = if session.starts_with("QUAL") {
            "QualifyingStartingTime"
        } else if session.starts_with("RACE") {
            "RaceStartingTime"
        } else if session.starts_with("WARM") {
            "WarmupStartingTime"
        } else {
            "Practice1StartingTime"
        };
        // minutes after midnight; -1 = the track's default
        if let Some(m) = find(key).filter(|m| *m >= 0.0) {
            c.hour = (m / 60.0) as f32;
            src.push("LMU start time");
        }
        if session.starts_with("RACE") {
            if let Some(s) = find("RaceTimeScale").filter(|s| *s > 0.0) {
                c.time_scale = s as f32;
            }
        }
        // quick-race weather: 0 sun, 1 clouds, 2 rain (3 default / 4 scripted: the .wet file)
        if let Some(sky) = find("Weather").and_then(|w| match w as i64 { 0 => Some(0), 1 => Some(2), 2 => Some(6), _ => None }) {
            c.sky = sky;
            src.push("LMU weather setting");
        }
    }
    // weather: Settings/<track>/<scene>s.wet, block for this session, first slot
    let stem = info.scene.trim_end_matches(".scn").trim_end_matches(".SCN").to_lowercase();
    if let Some(rd) = local.then(|| std::fs::read_dir(lmu_dir().join("player/Settings")).ok()).flatten() {
        'outer: for d in rd.flatten() {
            if let Ok(files) = std::fs::read_dir(d.path()) {
                for f in files.flatten() {
                    let n = f.file_name().to_string_lossy().to_lowercase();
                    if n == format!("{stem}s.wet") {
                        if let Some(v) = std::fs::read_to_string(f.path())
                            .ok()
                            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                        {
                            let block = if session.starts_with("QUAL") {
                                "Qualifying"
                            } else if session.starts_with("RACE") {
                                "Race"
                            } else {
                                "Practice"
                            };
                            if let Some(sky) = v[block]["Weather"][0]["Sky"].as_u64() {
                                c.sky = (sky as usize).min(10);
                                src.push("LMU weather");
                            }
                        }
                        break 'outer;
                    }
                }
            }
        }
    }
    // the replay records the session's start time and time scale
    if let Some(s) = info.time_scale {
        c.time_scale = s as f32;
        src.push("replay time scale");
    }
    if let Some(m) = info.start_minutes {
        c.hour = m as f32 / 60.0;
        c.hour_from_replay = true;
        src.push("replay start time");
    }
    // c.hour is the session's start; the replay starts `replay_start` s in
    c.hour = (c.hour + replay_start * c.time_scale / 3600.0).rem_euclid(24.0);
    // overrides (testing / scripted renders)
    if let Some(h) = std::env::var("LMU_HOUR").ok().and_then(|v| v.parse::<f32>().ok()) {
        c.hour = h.rem_euclid(24.0);
        src.push("LMU_HOUR");
    }
    if let Some(w) = std::env::var("LMU_WEATHER").ok().and_then(|v| v.parse::<usize>().ok()) {
        c.sky = w.min(10);
        src.push("LMU_WEATHER");
    }
    c.source = if src.is_empty() { "defaults".into() } else { format!("from {}", src.join(", ")) };
    c.dirty = true;
    c
}

/// Keep the viewport sun, ambient light and sky colour in step with the time
/// of day and weather.
pub fn apply_conditions(
    mut cond: ResMut<Conditions>,
    playback: Res<crate::Playback>,
    loaded: Option<Res<crate::Loaded>>,
    mut sun: Query<(&mut Transform, &mut DirectionalLight)>,
    mut ambient: ResMut<AmbientLight>,
    mut clear: ResMut<ClearColor>,
    mut last: Local<f32>,
) {
    if let Some(l) = loaded.as_ref().filter(|_| !cond.telem_done) {
        if let Some((name, tod)) = crate::dash_hud::telemetry_weather(&l.path) {
            cond.telem_done = true;
            let n = name.to_lowercase();
            if let Some(i) = SKIES.iter().position(|s| s.to_lowercase() == n)
                .or_else(|| SKIES.iter().position(|s| n.starts_with(&s.to_lowercase())))
            {
                cond.sky = i;
                cond.source.push_str(&format!(", LMU telemetry weather ({name})"));
            } else {
                info!("telemetry weather {name:?}: no matching sky");
            }
            // the session's actual time of day (the replay's settings block holds
            // the race's start, which other sessions of the event don't share)
            if let Some((h, at)) = tod.filter(|_| std::env::var("LMU_HOUR").is_err()) {
                cond.hour = (h - (at - l.replay.start_time) * cond.time_scale / 3600.0).rem_euclid(24.0);
                cond.source.push_str(", LMU telemetry time");
            }
            cond.dirty = true;
        }
    }
    let t = loaded.as_ref().map(|l| playback.t - l.replay.start_time).unwrap_or(0.0);
    if !cond.dirty && (t - *last).abs() < 2.0 {
        return;
    }
    cond.dirty = false;
    *last = t;
    let d = cond.sun_dir(t);
    let el = cond.elevation_deg(t);
    let day = ((el + 4.0) / 12.0).clamp(0.0, 1.0); // twilight ramp
    let overcast = cond.clouds();
    for (mut tf, mut light) in &mut sun {
        *tf = Transform::IDENTITY.looking_to(d, Vec3::Y);
        light.illuminance = 9000.0 * day * (1.0 - 0.8 * overcast) + 2.0;
    }
    ambient.brightness = 80.0 + 520.0 * day * (1.0 - 0.3 * overcast);
    let sky_day = Color::srgb(0.55 - 0.15 * overcast, 0.70 - 0.15 * overcast, 0.88 - 0.25 * overcast);
    let sky_night = Color::srgb(0.02, 0.025, 0.05);
    clear.0 = sky_night.mix(&sky_day, day);
}

pub fn conditions_ui(
    mut contexts: bevy_egui::EguiContexts,
    mut cond: ResMut<Conditions>,
    loaded: Option<Res<crate::Loaded>>,
    playback: Res<crate::Playback>,
    job: Res<crate::export::RenderJob>,
) {
    use bevy_egui::egui;
    if job.0.lock().map(|s| s.running).unwrap_or(false) {
        return;
    }
    let Some(l) = loaded else { return };
    let ctx = contexts.ctx_mut();
    egui::Area::new(egui::Id::new("cond_btn"))
        .anchor(egui::Align2::LEFT_TOP, [270.0, 8.0])
        .show(ctx, |ui| {
            let label = format!("🌤 {:02}:{:02} {}", cond.hour as u32, ((cond.hour.fract()) * 60.0) as u32, SKIES[cond.sky]);
            if ui.button(label).on_hover_text("Time of day and weather for the viewport and renders: click to open").clicked() {
                cond.open = !cond.open;
            }
        });
    if !cond.open {
        return;
    }
    let mut open = true;
    let before = cond.clone();
    egui::Window::new("🌤 Conditions")
        .open(&mut open)
        .default_width(330.0)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Replays don't record time of day or weather: {} (they describe your last session set up here).",
                    cond.source
                ))
                .weak()
                .small(),
            );
            egui::Grid::new("cond").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Start time");
                let mut mins = (cond.hour * 60.0).round() as i32;
                ui.add(
                    egui::Slider::new(&mut mins, 0..=1439)
                        .custom_formatter(|v, _| format!("{:02}:{:02}", v as i32 / 60, v as i32 % 60))
                        .step_by(5.0),
                ).on_hover_text("Time of day when the replay starts (the sun moves on from here)");
                cond.hour = mins as f32 / 60.0;
                ui.end_row();
                ui.label("Time speed");
                ui.add(egui::Slider::new(&mut cond.time_scale, 0.0..=60.0).step_by(1.0).suffix("×")).on_hover_text("How fast the clock runs: 1× = real time, 60× = a minute every second, 0 = frozen");
                ui.end_row();
                ui.label("Weather");
                let mut sky = cond.sky;
                egui::ComboBox::from_id_salt("sky").width(200.0).selected_text(SKIES[sky]).show_ui(ui, |ui| {
                    for (i, s) in SKIES.iter().enumerate() {
                        ui.selectable_value(&mut sky, i, *s);
                    }
                }).response.on_hover_text("Sky and weather preset (clear, cloudy, overcast, rain …)");
                cond.sky = sky;
                ui.end_row();
                ui.label("Sun direction");
                ui.add(egui::Slider::new(&mut cond.north_deg, -180.0..=180.0).step_by(1.0).suffix("°"))
                    .on_hover_text("Track models aren't aligned to north: turn the sun around the track");
                ui.end_row();
            });
            let t = playback.t - l.replay.start_time;
            ui.label(egui::RichText::new(format!("sun {:.0}° above the horizon now", cond.elevation_deg(t))).small());
            if ui.button("↺ From the replay / LMU").on_hover_text("Reset the time and weather to what the replay's LMU session had").clicked() {
                let mut c = from_lmu(&l.replay.track, l.replay.start_time);
                c.open = true;
                *cond = c;
            }
        });
    if cond.hour != before.hour || cond.sky != before.sky || cond.north_deg != before.north_deg || cond.time_scale != before.time_scale {
        cond.dirty = true;
    }
    if !open {
        cond.open = false;
    }
}

//! `vcrdump <file.Vcr>` prints what's inside an LMU replay.
fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: vcrdump <replay.Vcr>");
    let t0 = std::time::Instant::now();
    let r = match vcr::Replay::open(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(1);
        }
    };
    if std::env::args().any(|a| a == "--time") {
        println!("{:?}", t0.elapsed());
        return;
    }
    // `vcrdump <file> --path <car id>`: CSV of that car's samples (LMU coordinates).
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--path") {
        let id: u8 = args
            .get(i + 1)
            .and_then(|v| v.parse().ok())
            .expect("--path <car id>");
        let car = r.cars.get(&id).expect("no such car in replay");
        println!("t,x,y,z");
        for s in &car.samples {
            println!("{:.3},{:.3},{:.3},{:.3}", s.t, s.pos[0], s.pos[1], s.pos[2]);
        }
        return;
    }
    // `vcrdump <file> --samples <out.bin>`: every car's samples. One JSON line (cars with their vehicle and sample
    // count), then per car t x y z rx ry rz rpm throttle brake as f32 (LMU coordinates).
    if let Some(i) = args.iter().position(|a| a == "--samples") {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(args.get(i + 1).expect("--samples <out.bin>")).expect("can't write the output file"));
        let cars: Vec<_> = r.drivers.iter().filter(|d| r.cars.contains_key(&d.id)).collect();
        let list: Vec<String> = cars
            .iter()
            .map(|d| format!("{{\"id\":{},\"vehicle\":{:?},\"number\":{:?},\"n\":{}}}", d.id, d.vehicle, d.number, r.cars[&d.id].samples.len()))
            .collect();
        writeln!(f, "[{}]", list.join(",")).unwrap();
        for d in &cars {
            for s in &r.cars[&d.id].samples {
                for v in [s.t, s.pos[0], s.pos[1], s.pos[2], s.rot[0], s.rot[1], s.rot[2], s.rpm, s.throttle, s.brake] {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
        return;
    }
    // `vcrdump <file> --bits <car id> <from> <to>`: when which bit of `info1` changes.
    if let Some(i) = args.iter().position(|a| a == "--bits") {
        let g = |k: usize| args.get(i + k).and_then(|x| x.parse::<f32>().ok()).expect("--bits <car id> <from> <to>");
        let mut was: Option<u32> = None;
        for x in r.cars[&(g(1) as u8)].samples.iter().filter(|x| x.t >= g(2) && x.t <= g(3)) {
            let v = if args.iter().any(|a| a == "2") && args.last().is_some_and(|a| a == "2") { x.info2 } else { x.info1 };
            if let Some(w) = was {
                let d: Vec<String> = (0..32).filter(|b| (v ^ w) >> b & 1 == 1).map(|b| format!("{b}={}", v >> b & 1)).collect();
                if !d.is_empty() {
                    println!("{:.2} {}", x.t, d.join(" "));
                }
            }
            was = Some(v);
        }
        return;
    }
    // `vcrdump <file> --hang <car id> <from> <to>`: time, height (m) and mean suspension travel (steps), a line per half second.
    if let Some(i) = args.iter().position(|a| a == "--hang") {
        let g = |k: usize| args.get(i + k).and_then(|x| x.parse::<f32>().ok()).expect("--hang <car id> <from> <to>");
        let (id, t0, t1) = (g(1) as u8, g(2), g(3));
        let mut next = t0;
        for x in &r.cars[&id].samples {
            if x.t >= next && x.t <= t1 {
                println!("{:.2} {:.3} {:.0} {:?}", x.t, x.pos[1], x.susp.iter().map(|v| *v as f32).sum::<f32>() / 4.0, x.susp);
                next = x.t + 0.5;
            }
        }
        return;
    }
    // `vcrdump <file> --wheels <car id> <out.bin>`: per sample t x y z rx ry rz, throttle, brake, steer, four springs, four wheel speeds (f32).
    if let Some(i) = args.iter().position(|a| a == "--wheels") {
        use std::io::Write;
        let id: u8 = args.get(i + 1).and_then(|x| x.parse().ok()).expect("--wheels <car id> <out.bin>");
        let mut f = std::io::BufWriter::new(std::fs::File::create(args.get(i + 2).expect("--wheels <car id> <out.bin>")).expect("can't write the output file"));
        for s in &r.cars[&id].samples {
            let mut v = vec![s.t, s.pos[0], s.pos[1], s.pos[2], s.rot[0], s.rot[1], s.rot[2], s.throttle, s.brake, s.steer];
            v.extend(s.susp.iter().map(|x| *x as f32));
            v.extend(s.wheel.iter().map(|x| *x as f32));
            for x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        return;
    }
    // `vcrdump <file> --susp`: how each car stands on its springs. Per car: vehicle, number, then for left front, right
    // front, left rear, right rear the travel (1/2048 m) standing still and at a typical moment, as JSON lines.
    if args.iter().any(|a| a == "--susp") {
        for d in &r.drivers {
            let Some(car) = r.cars.get(&d.id) else { continue };
            let s = &car.samples;
            let sp = |i: usize| -> Option<([f32; 3], f32)> {
                let (a, b) = (&s[i - 5], &s[i + 5]);
                let dt = b.t - a.t;
                if !(0.02..0.6).contains(&dt) { return None; }
                let v: [f32; 3] = std::array::from_fn(|k| (b.pos[k] - a.pos[k]) / dt);
                Some((v, v.iter().map(|x| x * x).sum::<f32>().sqrt()))
            };
            // straight and at a steady speed: travel = still + downforce * v^2
            let (mut n, mut sx, mut sxx) = (0f64, 0f64, 0f64);
            let (mut sy, mut sxy) = ([0f64; 4], [0f64; 4]);
            let mut all: [Vec<i16>; 4] = Default::default();
            for i in (20..s.len().saturating_sub(20)).step_by(3) {
                let (Some((v0, a)), Some((v1, b)), Some((_, v))) = (sp(i - 12), sp(i + 12), sp(i)) else { continue };
                if v < 18.0 || v > 100.0 || s[i].susp.iter().any(|x| x.abs() > 250) { continue; }
                for k in 0..4 { all[k].push(s[i].susp[k]); }
                let dt = s[i + 12].t - s[i - 12].t;
                let lon = (b - a) / dt;
                let turn = ((v0[0] * v1[2] - v0[2] * v1[0]) / (a * b).max(1.0)).abs() / dt * v;
                if lon.abs() > 2.5 || turn > 2.0 { continue; }
                let x = (v * v) as f64;
                n += 1.0; sx += x; sxx += x * x;
                for k in 0..4 { sy[k] += s[i].susp[k] as f64; sxy[k] += x * s[i].susp[k] as f64; }
            }
            if n < 300.0 { continue; }
            let den = n * sxx - sx * sx;
            let still: Vec<String> = (0..4).map(|k| format!("{:.1}", (sy[k] * sxx - sx * sxy[k]) / den)).collect();
            let mid: Vec<String> = all.iter_mut().map(|v| { v.sort_unstable(); v[v.len() / 2].to_string() }).collect();
            println!("{{\"vehicle\":{:?},\"number\":{:?},\"still\":[{}],\"mid\":[{}]}}", d.vehicle, d.number, still.join(","), mid.join(","));
        }
        return;
    }
    // `vcrdump <file> --positions <out.bin> <hz>`: where every car is, for tools/race_timing.py. One JSON
    // line (times, cars), then x y z as f32 per car and step in the studio's axes (NaN = not there).
    if let Some(i) = args.iter().position(|a| a == "--positions") {
        use std::io::Write;
        let out = args.get(i + 1).expect("--positions <out.bin> <hz>");
        let hz: f32 = args.get(i + 2).and_then(|v| v.parse().ok()).unwrap_or(5.0);
        let n = ((r.end_time - r.start_time) * hz) as usize + 1;
        let cars: Vec<_> = r.drivers.iter().filter(|d| r.cars.contains_key(&d.id)).collect();
        let q = |s: &str| format!("{:?}", s);
        let list: Vec<String> = cars
            .iter()
            .map(|d| format!("{{\"id\":{},\"name\":{},\"number\":{},\"team\":{}}}", d.id, q(&d.name), q(&d.number), q(&d.team)))
            .collect();
        let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("can't write the output file"));
        writeln!(f, "{{\"start\":{},\"hz\":{hz},\"n\":{n},\"scene\":{},\"event\":{},\"cars\":[{}]}}", r.start_time, q(&r.track.scene), q(&r.track.event_json), list.join(",")).unwrap();
        for d in &cars {
            for k in 0..n {
                let p = r.cars[&d.id].state_at(r.start_time + k as f32 / hz).map(|s| s.pos).unwrap_or([f32::NAN; 3]);
                for v in [p[0], p[1], -p[2]] {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
        return;
    }
    // `vcrdump <file> --pits`: every car's stops in the whole replay: where its box is and when it comes in, stands, goes and is
    // out of the pit lane again, and the longest it was up on its jacks (6 s and more: new tyres), as JSON.
    if args.iter().any(|a| a == "--pits") {
        let mut out = Vec::new();
        for (id, c) in &r.cars {
            let v = pit_stops(&c.samples, f32::MIN, f32::MAX);
            if v.is_empty() {
                continue;
            }
            let mid = &v[v.len() / 2];
            let t: Vec<String> = v
                .iter()
                .map(|p| {
                    let up = p.ups.iter().map(|u| u.1 - u.0).fold(0.0, f32::max);
                    format!("[{:.2},{:.2},{:.2},{:.2},{up:.1}]", p.enter, p.stop, p.go, p.leave)
                })
                .collect();
            out.push(format!("\"{id}\":{{\"box\":[{:.3},{:.3},{:.3}],\"visits\":[{}]}}", mid.at[0], mid.at[1], -mid.at[2], t.join(",")));
        }
        println!("{{{}}}", out.join(","));
        return;
    }
    // `vcrdump <file> --health <t0> <t1>`: per car what has come off (bits, see Sample::off) each time that changes, from the
    // start of the replay to t1, and the brake discs' temperatures between t0 and t1, as JSON.
    if let Some(i) = args.iter().position(|a| a == "--health") {
        let g = |k: usize, d: f32| args.get(i + k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let (t0, t1) = (g(1, f32::MIN), g(2, f32::MAX));
        let mut out = Vec::new();
        for (id, c) in &r.cars {
            let (mut last, mut ch) = (0u8, Vec::new());
            for s in c.samples.iter().take_while(|s| s.t <= t1) {
                if s.off != last {
                    ch.push(format!("[{:.3},{}]", s.t, s.off));
                    last = s.off;
                }
            }
            let discs: Vec<String> = c
                .discs
                .iter()
                .filter(|d| d.0 >= t0 && d.0 <= t1)
                .map(|(t, d)| format!("[{t:.2},{:.0},{:.0},{:.0},{:.0}]", d[0], d[1], d[2], d[3]))
                .collect();
            // how far each wheel turns per metre, middle of every 2 s driven fairly straight and quickly: a flat tyre is smaller
            let (mut roll, mut w, mut end) = (Vec::new(), Vec::new(), f32::MIN);
            for p in c.samples.windows(2).take_while(|p| p[0].t <= t1 + 30.0) {
                let (a, b) = (&p[0], &p[1]);
                if a.t > end {
                    if w.len() > 12 {
                        let m: Vec<String> = (0..4)
                            .map(|k| {
                                let mut v: Vec<f32> = w.iter().map(|x: &[f32; 4]| x[k]).collect();
                                v.sort_by(f32::total_cmp);
                                format!("{:.4}", v[v.len() / 2])
                            })
                            .collect();
                        roll.push(format!("[{:.0},{}]", end - 1.0, m.join(",")));
                    }
                    w.clear();
                    end = a.t + 2.0;
                }
                let dt = b.t - a.t;
                let v = (0..3).map(|k| (b.pos[k] - a.pos[k]).powi(2)).sum::<f32>().sqrt() / dt.max(1e-3);
                if dt > 0.004 && dt < 0.3 && v > 18.0 && v < 110.0 && a.steer.abs() < 0.06 && a.brake < 0.05 {
                    w.push(a.wheel.map(|x| x as f32 / 16.0 / v));
                }
            }
            let stops: Vec<String> = pit_stops(&c.samples, t0 - 150.0, t1 + 120.0)
                .iter()
                .map(|p| {
                    let u: Vec<String> = p.ups.iter().map(|(a, b)| format!("[{a:.2},{b:.2}]")).collect();
                    format!("[{:.2},{:.2},[{}],{:.2},{:.2}]", p.stop, p.go, u.join(","), p.enter, p.leave)
                })
                .collect();
            let (hits, moved) = knocks(&c.samples, t1);
            let all: Vec<String> = pit_stops(&c.samples, f32::MIN, t1 + 120.0)
                .iter()
                .map(|p| {
                    let u: Vec<String> = p.ups.iter().map(|(a, b)| format!("[{a:.2},{b:.2}]")).collect();
                    format!("[{:.2},{:.2},[{}]]", p.stop, p.go, u.join(","))
                })
                .collect();
            let hits: Vec<String> = hits.iter().map(|h| format!("[{:.2},{:.1},{:.1},{:.1}]", h[0], h[1], h[2], h[3])).collect();
            let touch: Vec<String> = c
                .contacts
                .iter()
                .filter(|x| x.t <= t1)
                .map(|x| {
                    let o = x.other.map_or(-1, |o| o as i32);
                    format!("[{:.3},{:.2},{:.2},{:.2},{:.0},{o},\"{:08x}\"]", x.t, x.at[0], x.at[1], x.at[2], x.force, x.surface)
                })
                .collect();
            let wing: Vec<String> = c
                .wing
                .iter()
                .filter(|w| w.t >= t0 - 60.0 && w.t <= t1 + 1.0)
                .map(|w| {
                    let (p, q) = (w.pos, w.quat);
                    format!("[{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4}]", w.t, p[0], p[1], p[2], q[0], q[1], q[2], q[3])
                })
                .collect();
            let moved: Vec<String> = moved.iter().map(|t| format!("{t:.2}")).collect();
            out.push(format!(
                "\"{id}\":{{\"damage\":{},\"stops\":[{}],\"stops_all\":[{}],\"off\":[{}],\"hits\":[{}],\"moved\":[{}],\"touch\":[{}],\"wing\":[{}],\"roll\":[{}],\"discs\":[{}]}}",
                r.track.damage.unwrap_or(100), stops.join(","), all.join(","), ch.join(","), hits.join(","), moved.join(","), touch.join(","), wing.join(","), roll.join(","), discs.join(",")
            ));
        }
        println!("{{{}}}", out.join(","));
        return;
    }
    println!("header : {}", r.header);
    println!(
        "track  : {} ({} v{})",
        r.track.scene, r.track.location, r.track.version
    );
    println!("event  : {}", r.track.event_json);
    println!("damage : {:?} %", r.track.damage);
    println!(
        "time   : {:.2} .. {:.2} s ({} frames)",
        r.start_time, r.end_time, r.frame_count
    );
    println!("drivers:");
    for d in &r.drivers {
        let samples = r.cars.get(&d.id).map(|c| c.samples.len()).unwrap_or(0);
        println!(
            "  [{:3}] #{:<3} {:<24} {:<28} {:<20} samples={}",
            d.id, d.number, d.name, d.team, d.vehicle, samples
        );
    }
    println!("events (class, type) -> count:");
    for ((c, t), n) in &r.stats.counts {
        println!("  ({c}, {t:2}) {n}");
    }
}

/// Knocks harder than tyres and brakes manage (about 3.5 g and a bit, over 0.1 s), from the start of the replay to `to`: when, the
/// change of speed to the car's left and forwards (m/s), how fast it went before. And when it was put somewhere else (back to its
/// garage: as new).
fn knocks(s: &[vcr::Sample], to: f32) -> (Vec<[f32; 4]>, Vec<f32>) {
    let (mut out, mut moved): (Vec<[f32; 4]>, Vec<f32>) = (Vec::new(), Vec::new());
    let mean = |i: usize, j: usize| -> Option<[f32; 2]> {
        let dt = s[j].t - s[i].t;
        (dt > 0.05 && dt < 0.22).then(|| [(s[j].pos[0] - s[i].pos[0]) / dt, (s[j].pos[2] - s[i].pos[2]) / dt])
    };
    let mut last = [0usize; 4];
    for i in 1..s.len() {
        if s[i].t > to {
            break;
        }
        let step = ((s[i].pos[0] - s[i - 1].pos[0]).powi(2) + (s[i].pos[2] - s[i - 1].pos[2]).powi(2)).sqrt();
        if step > 25.0 && step > 130.0 * (s[i].t - s[i - 1].t).max(0.02) {
            moved.push(s[i].t);
        }
        // the samples 0.13 and 0.03 s before, 0.03 and 0.13 s after
        for (k, d) in [-0.13f32, -0.03, 0.03, 0.13].iter().enumerate() {
            while last[k] + 1 < s.len() && s[last[k] + 1].t <= s[i].t + d {
                last[k] += 1;
            }
        }
        let (Some(a), Some(b)) = (mean(last[0], last[1]), mean(last[2], last[3])) else { continue };
        let (va, vb) = (a[0].hypot(a[1]), b[0].hypot(b[1]));
        let d = [b[0] - a[0], b[1] - a[1]];
        if va.max(vb) > 115.0 || d[0].hypot(d[1]) < 6.6 || moved.last().is_some_and(|m| s[i].t - m < 1.0) {
            continue;
        }
        if s[last[0]..=last[3]].windows(2).any(|w| (w[1].pos[0] - w[0].pos[0]).hypot(w[1].pos[2] - w[0].pos[2]) > 115.0 * (w[1].t - w[0].t).max(0.004)) {
            continue; // (a hiccup of the network, not a knock)
        }
        let (r, r1) = s[last[0]].rot[1].sin_cos();
        let now = [s[i].t, d[0] * r1 - d[1] * r, -d[0] * r - d[1] * r1, va];
        match out.last_mut() {
            Some(p) if now[0] - p[0] < 0.6 => {
                if now[1].hypot(now[2]) > p[1].hypot(p[2]) {
                    *p = now;
                }
            }
            _ => out.push(now),
        }
    }
    (out, moved)
}

/// A stop in the car's own pit box.
struct Stop {
    /// Into the pit lane, standing, driving off, out of the pit lane (s).
    enter: f32,
    stop: f32,
    go: f32,
    leave: f32,
    /// When it's up on its air jacks.
    ups: Vec<(f32, f32)>,
    at: [f32; 3],
}

/// Pit stops: standing still and lifted off its springs (on its air jacks) at least once.
fn pit_stops(s: &[vcr::Sample], from: f32, to: f32) -> Vec<Stop> {
    let (mut out, mut i) = (Vec::new(), 0usize);
    let still = |i: usize| {
        let j = s[i..].iter().position(|x| x.t >= s[i].t + 0.3).map(|k| i + k);
        j.is_some_and(|j| {
            let d = (0..3).map(|k| (s[j].pos[k] - s[i].pos[k]).powi(2)).sum::<f32>().sqrt();
            d < 0.32 && s[j].t - s[i].t < 1.5 // (on its jacks the game slides it into its place)
        })
    };
    while i < s.len() && s[i].t <= to {
        if s[i].t < from || !still(i) {
            i += 1;
            continue;
        }
        let a = i;
        while i + 1 < s.len() && (still(i + 1) || s[i + 1..].iter().take_while(|x| x.t < s[i].t + 1.2).enumerate().any(|(k, _)| still(i + 1 + k))) {
            i += 1;
        }
        let e = i;
        i += 1;
        if s[e].t - s[a].t < 3.0 || s[e].t - s[a].t > 400.0 {
            continue;
        }
        // standing the springs are pressed, on its jacks the wheels hang: halfway between the two (parked with its engine off it
        // sits a bit higher than when it rolled in, and the ground isn't the same height everywhere it stops)
        let hang = |x: &vcr::Sample| x.susp.iter().map(|v| *v as f32).sum::<f32>() / 4.0;
        let mut hs: Vec<f32> = s[a..=e].iter().map(hang).collect();
        hs.sort_by(f32::total_cmp);
        let (stand, full) = (hs[hs.len() - 1 - hs.len() / 50], hs[hs.len() / 50]);
        // a prototype's wheels hardly hang down at all (1 cm), but the whole car goes up by 6 to 10 cm at once
        let (low, high) = s[a..=e].iter().fold((f32::MAX, f32::MIN), |q, x| (q.0.min(x.pos[1]), q.1.max(x.pos[1])));
        let stiff = stand - full <= 60.0 && stand - full >= 6.0 && high - low > 0.05;
        let (mut ups, mut since) = (Vec::new(), None);
        for x in &s[a..=e] {
            let up = if stiff {
                hang(x) < full + 1.0 + 0.25 * (stand - full) && x.pos[1] > (low + high) / 2.0
            } else {
                stand - full > 60.0 && hang(x) < stand - 0.52 * (stand - full)
            };
            match (up, since) {
                (true, None) => since = Some(x.t),
                (false, Some(f)) => {
                    if x.t - f > 1.0 {
                        ups.push((f, x.t));
                    }
                    since = None;
                }
                _ => {}
            }
        }
        if let Some(f) = since {
            if s[e].t - f > 1.0 {
                ups.push((f, s[e].t));
            }
        }
        if ups.is_empty() {
            continue;
        }
        // in the pit lane = at the limiter's speed or slower (60 km/h, some places 80) right up to the stop
        let speed = |i: usize, k: usize| {
            let d = (0..3).map(|q| (s[k].pos[q] - s[i].pos[q]).powi(2)).sum::<f32>().sqrt();
            d / (s[k].t - s[i].t).max(1e-3)
        };
        let (mut enter, mut k) = (s[a].t, a);
        while let Some(i) = s[..k].iter().rposition(|x| x.t <= s[k].t - 0.5) {
            if speed(i, k) > 24.0 || s[a].t - s[i].t > 90.0 {
                break;
            }
            enter = s[i].t;
            k = i;
        }
        let (mut leave, mut k) = (s[e].t, e);
        while let Some(i) = s[k..].iter().position(|x| x.t >= s[k].t + 0.5).map(|q| q + k) {
            if speed(k, i) > 24.0 || s[i].t - s[e].t > 90.0 {
                break;
            }
            leave = s[i].t;
            k = i;
        }
        out.push(Stop { enter, stop: s[a].t, go: s[e].t, leave, ups, at: s[(a + e) / 2].pos });
    }
    out
}

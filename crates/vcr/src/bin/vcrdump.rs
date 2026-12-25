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
            out.push(format!("\"{id}\":{{\"off\":[{}],\"roll\":[{}],\"discs\":[{}]}}", ch.join(","), roll.join(","), discs.join(",")));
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

//! `vcrdump <file.Vcr>` prints what's inside an LMU replay.
fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: vcrdump <replay.Vcr>");
    let r = match vcr::Replay::open(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(1);
        }
    };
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

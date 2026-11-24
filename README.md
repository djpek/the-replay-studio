# LMU Replay Studio

Open Le Mans Ultimate replays (`.Vcr`) outside the game and fly cameras through them,
Flashback-style. No LMU install or running game needed: the replay file is read directly.

The track is rebuilt from the cars' own driving lines (centerline from the fastest clean
lap, edges from where every car actually drove, elevation from the recorded heights), so
any circuit works without needing LMU's (encrypted) track files.

## Status

- [x] `.Vcr` reader (`crates/vcr`): car positions/rotations at ~50 Hz, driver list, track
      info. Tested against 260 replays (practice, qualifying, race; LMU format 7 and 8).
- [x] Viewer (`crates/studio`): generated track + terrain, cars, free / chase / orbit / TV
      cameras, timeline scrubbing, speed control, name tags.
- [ ] Keyframed camera paths (Flashback-style)
- [ ] Offline frame-by-frame render to video with motion blur / DOF
- [ ] Decode more events (throttle, brakes, lights, pit stops) and better car models

## Build & run

```sh
cargo build --release
./target/release/lmu-replay-studio "path/to/replay.Vcr"   # or drop a .Vcr on the window
./target/release/vcrdump "path/to/replay.Vcr"             # print what's in a replay
```

Screenshot mode: `--screenshot out.png [--at <session seconds>] [--cam free|chase|orbit|tv] [--car <id>] [--clean]`

## Controls

| Key | Action |
| --- | --- |
| Space | play / pause |
| ← / → | -5 s / +5 s |
| [ / ] | slower / faster |
| 1 2 3 4 | free / chase / orbit / TV camera |
| Tab | next car |
| N | name tags |
| Right mouse | look (free) / orbit |
| WASD, Q/E | fly (Shift = fast, scroll = speed) |
| F12 | screenshot to `renders/` |

## Car models

Put `.glb` models in `models/` and map them in `models/cars.txt`
(`<text in LMU vehicle name> = <file.glb>`). Models must be in metres, wheels on y = 0,
nose towards +Z. Cars without a model are drawn as blocks. Model files are git-ignored and
not distributed with this repo; check each model's license before sharing renders.

## Replay format notes

See the doc comment at the top of `crates/vcr/src/lib.rs`. Short version: a text header,
`IRSR`, a format word, the trailer offset, then time slices of `f32 time, u16 count` and
events with a packed `u32` header (driver, size, type, flag, class). Class 0 types 7-16 with
a 65-byte payload are car states ending in position + rotation floats. The trailer holds
event JSON, track strings and the driver list.

## License

MIT

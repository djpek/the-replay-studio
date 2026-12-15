#!/usr/bin/env python3
"""Redo the sound of a finished render without rendering any frames again:
rebuild engine.wav with the 🔊 Sound settings, then swap it into video.mp4
(the picture is copied as it is) and update the Jellyfin copy.

  python3 tools/remix_audio.py <render dir> [sound.json]

sound.json defaults to ~/.config/lmu-replay-studio/sound.json (the studio's
Sound tab). The previous sound is kept as engine_prev.wav / video_prev.mp4,
and the settings used are saved as <render dir>/sound.json.
Progress lines go to <render dir>/remix.log.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.expanduser("~/.config/lmu-replay-studio/sound.json")

# Sound tab field -> engine_audio.py environment variable
ENV = {
    "squeal_volume": "LMU_SQUEAL_SYNTH",
    "squeal_pitch_hz": "LMU_SQUEAL_HZ",
    "slide_start_ms": "LMU_SLIP_START",
    "corner_squeal_g": "LMU_SQUEAL_G",
    "game_skid_gain": "LMU_SKID_GAIN",
    "kerb_gain": "LMU_KERB_GAIN",
    "kerb_synth": "LMU_KERB_SYNTH",
    "gearbox_whine": "LMU_WHINE",
    "focus_car": "LMU_AUDIO_FOCUS",
    "focus_max_m": "LMU_AUDIO_FOCUS_M",
    "mic": "LMU_MIC",
    "wind": "LMU_WIND",
    "wind_level": "LMU_WIND_LEVEL",
    "aero_whistle": "LMU_AERO_WHISTLE",
    "occlusion": "LMU_OCCLUSION",
    "mic_profile": "LMU_MIC_PROFILE",
    "onboard": "LMU_ONBOARD",
    "echo": "LMU_ECHO",
    "reverb": "LMU_REVERB",
}


def sound_env(settings):
    env = {}
    for k, var in ENV.items():
        v = settings.get(k)
        if v is None or v == "" or (k == "corner_squeal_g" and float(v) <= 0):
            continue
        if k == "focus_car" and str(v).lower() in ("none", "off", "-1"):
            continue
        env[var] = str(v)
    return env


def main():
    out = os.path.abspath(sys.argv[1])
    conf = sys.argv[2] if len(sys.argv) > 2 else CONF
    settings = json.load(open(conf)) if os.path.exists(conf) else {}
    log = open(os.path.join(out, "remix.log"), "w")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()
    video = os.path.join(out, "video.mp4")
    shot = os.path.join(out, "shot.json")
    if not os.path.exists(video) or not os.path.exists(shot):
        say("FAILED: no video.mp4 / shot.json in that render")
        sys.exit(1)
    env = dict(os.environ)
    for k in list(env):
        if k in ENV.values():
            del env[k]                        # only the Sound tab decides
    env.update(sound_env(settings))
    say("sound settings: " + " ".join(f"{k}={v}" for k, v in sound_env(settings).items()))
    acou = os.path.join(out, "acoustics.npz")
    tmodel = (json.load(open(shot)).get("track") or {}).get("model") or ""
    blender = os.path.expanduser("~/opt/blender-5.3.0-linux-x64/blender")
    if not os.path.exists(acou) and tmodel.endswith(".blend") and os.path.exists(tmodel) and os.path.exists(blender):
        say("tracing sound paths through the track (echoes, what's in the way; about a minute)...")
        subprocess.run(["nice", "-n", "10", blender, "-b", tmodel, "--python", os.path.join(HERE, "acoustic_paths.py"),
                        "--", shot, acou], stdout=log, stderr=subprocess.STDOUT)
    say("building the sound (about a minute)...")
    wav, tmp = os.path.join(out, "engine.wav"), os.path.join(out, "engine_new.wav")
    r = subprocess.run(["nice", "-n", "10", "python3", os.path.join(HERE, "engine_audio.py"), shot, tmp], env=env,
                       stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not os.path.exists(tmp):
        say("FAILED: engine_audio.py")
        sys.exit(1)
    if os.path.exists(wav):
        shutil.copy2(wav, os.path.join(out, "engine_prev.wav"))
    os.replace(tmp, wav)
    say("putting it into the video...")
    vtmp = os.path.join(out, "video_new.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", vtmp],
                       stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        say("FAILED: ffmpeg")
        sys.exit(1)
    # Jellyfin holds a hard link of the old video: drop it so the sync links the new one
    jdir = os.environ.get("LMU_JELLYFIN_DIR", os.path.expanduser("~/Videos/LMU Replay Studio"))
    for dp, _, fs in os.walk(os.path.join(jdir, "Videos")):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                if os.path.samefile(p, video):
                    os.remove(p)
                    say(f"replacing Jellyfin copy {f}")
            except OSError:
                pass
    shutil.copy2(video, os.path.join(out, "video_prev.mp4"))
    os.replace(vtmp, video)
    json.dump(settings, open(os.path.join(out, "sound.json"), "w"), indent=1)
    js = os.path.join(HERE, "jellyfin_sync.py")
    if os.path.exists(js):
        subprocess.run(["python3", js, out], stdout=log, stderr=subprocess.STDOUT)
    say("DONE " + video)


if __name__ == "__main__":
    main()

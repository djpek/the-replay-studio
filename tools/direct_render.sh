#!/bin/bash
# direct_render.sh <render dir> [fresh] : run Blender on its shot.json with a VRAM guard.
# Keeps already-rendered frames (resume) unless "fresh" is given.
cd "$(dirname "$0")/.."
d=$1
rm -f $d/progress.log $d/blender_stdout.log
[ "$2" = fresh ] && rm -f $d/frames/*.png
card=$(ls -d /sys/class/drm/card*/device/mem_info_vram_used | head -1 | xargs dirname)
V=$card/mem_info_vram_used
G=$card/gpu_busy_percent
export XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus
systemd-run --user --scope --quiet -p MemoryMax=26G nice -n 10 ~/opt/blender-5.3.0-linux-x64/blender -b --factory-startup --python tools/render_blender.py -- $d/shot.json > $d/blender_stdout.log 2>&1 &
sleep 3
peak=0; n=0; start=$(date +%s)
while pgrep -f "blender -b --factory" >/dev/null; do
  v=$(( $(cat $V) / 1048576 )); [ $v -gt $peak ] && peak=$v
  if [ $v -gt 7300 ]; then echo "VRAM $v MB - stopping blender"; pkill -f "blender -b --factory"; break; fi
  n=$((n+1)); [ $((n % 120)) -eq 0 ] && echo "$(( $(date +%s) - start ))s vram ${v}MB gpu $(cat $G)% $(tail -1 $d/progress.log 2>/dev/null | cut -c1-40)"
  sleep 0.25
done
echo "exit: peak vram $peak MB, $(( $(date +%s) - start )) s"
tail -3 $d/progress.log; tail -5 $d/blender_stdout.log

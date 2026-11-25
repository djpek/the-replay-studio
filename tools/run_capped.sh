#!/bin/bash
# Run a command in its own systemd scope with a memory cap, so if it runs out
# of RAM only it gets killed (not whatever app launched it).
#   tools/run_capped.sh [MAX, default 14G] -- command args...
max=30G
if [ "$1" != "--" ]; then max=$1; shift; fi
[ "$1" = "--" ] && shift
# systemd-run --user needs the session bus (missing when started from some tools)
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
exec systemd-run --user --scope --quiet -p MemoryMax="$max" -p MemorySwapMax=0 "$@"

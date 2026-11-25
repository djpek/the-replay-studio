#!/bin/bash
# Run a command in its own systemd scope with a memory cap, so if it runs out
# of RAM only it gets killed (not whatever app launched it).
#   tools/run_capped.sh [MAX, default 14G] -- command args...
max=14G
if [ "$1" != "--" ]; then max=$1; shift; fi
[ "$1" = "--" ] && shift
exec systemd-run --user --scope --quiet -p MemoryMax="$max" -p MemorySwapMax=0 "$@"

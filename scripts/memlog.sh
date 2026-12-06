#!/bin/bash
# Log the server's memory use every 10 seconds to results/mem.log (home folder, so it survives a restart). If the
# server is stopped for using too much memory, the last lines show when, and which programs were using it.
# Started by notebook cell 2, one copy per session:  setsid nohup bash scripts/memlog.sh &
#   total    = all memory charged to the server, including the file cache that Linux frees when needed
#   programs = memory the programs themselves hold (what counts towards the memory limit)
#   /tmp     = temporary disk in use (NRP allows 5 GB; a server far above it can be stopped at any time)
cd "$(dirname "$0")/.."
mkdir -p results
while true; do
    total=$(( $(cat /sys/fs/cgroup/memory.current) >> 20 ))
    programs=$(( $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) >> 20 ))
    tmp=$(du -sm /tmp 2>/dev/null | cut -f1)
    top=$(ps -eo rss=,comm= --sort=-rss | head -4 | awk '{printf "%s %d MB  ", $2, $1/1024}')
    echo "$(date '+%F %T') total $total MB, programs $programs MB, /tmp $tmp MB | $top"
    sleep 10
done >> results/mem.log

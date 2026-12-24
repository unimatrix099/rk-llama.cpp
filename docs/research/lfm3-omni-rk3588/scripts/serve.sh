#!/bin/bash
# Starts llama-server with LFM3-Omni for a configuration (NAME.env in ~/omni-tests) and waits until it answers.
# usage: serve.sh <cfg> [extra server args]     stop: kill $(cat ~/omni-tests/server.pid)
ulimit -n 65536
B=${B:-~/rk-llama.cpp-omni/build}
M=~/models/lfm3
O=~/omni-tests
cfg=$1; shift
cd $O
( ARGS=; MODEL=LFM3-Omni-2B-Q4_0; set -a; . ./$cfg.env; set +a
  exec taskset -c 4-7 $B/bin/llama-server --port ${PORT:-8099} -t 4 -c 8192 --no-webui -m $M/$MODEL.gguf \
    --mmproj $M/mmproj-LFM3-Omni-2B-Q8_0.gguf --jinja --reasoning off $ARGS "$@" > $O/server-$cfg.log 2>&1 ) &
echo $! > $O/server.pid
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:${PORT:-8099}/health > /dev/null && { echo "up after ${i}s, RSS $(ps -o rss= -p $(cat $O/server.pid) | awk '{printf "%.0f MiB", $1/1024}')"; exit 0; }
  kill -0 $(cat $O/server.pid) 2>/dev/null || { echo "server died"; tail -20 $O/server-$cfg.log; exit 1; }
  sleep 1
done
echo "did not start"; exit 1

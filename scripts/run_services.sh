#!/usr/bin/env bash
set -euo pipefail
cargo run -p fardbits -- &
FB_PID=$!
sleep 0.5
cargo run -p azim -- &
AZ_PID=$!
echo "fardbits pid=$FB_PID azim pid=$AZ_PID"
wait

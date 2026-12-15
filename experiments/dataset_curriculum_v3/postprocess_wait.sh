#!/usr/bin/env bash

set -euo pipefail

ROOT=results/dataset_curriculum_v3

PID=$(cat "$ROOT/controller.pid")

echo "Waiting for controller PID $PID"

while kill -0 "$PID" 2>/dev/null; do
    sleep 60
done

echo "Controller exited: $(date)"
echo "Starting integrity audit and postprocessing"

bash experiments/dataset_curriculum_v3/postprocess.sh

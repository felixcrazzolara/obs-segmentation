#!/usr/bin/env bash
set -e
port=8000
while lsof -ti :$port &>/dev/null; do
  ((port++))
done
echo "Starting backend on port $port"
conda run --no-capture-output -n obs-segmentation uvicorn backend.main:app --host 127.0.0.1 --port $port

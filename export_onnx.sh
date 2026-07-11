#!/usr/bin/env bash
set -e
conda run --no-capture-output -n obs-segmentation pip install -q onnx
conda run --no-capture-output -n obs-segmentation python export_onnx.py

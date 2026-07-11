#!/usr/bin/env bash
set -e
conda run --no-capture-output -n obs-segmentation pip install -q albumentations evaluate "accelerate>=1.1.0"
conda run --no-capture-output -n obs-segmentation python train.py

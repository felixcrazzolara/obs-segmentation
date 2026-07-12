#!/usr/bin/env bash
# Install the obs-backgroundremoval plugin from an existing build in /tmp.
# Safe to re-run after rebuilds.
#
# IMPORTANT: The conda environment's onnxruntime version must match ORT_VERSION below.
# If you change the version, reinstall: pip install onnxruntime==X.Y.Z
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR=/tmp/obs-backgroundremoval
ORT_DIR="$BUILD_DIR/onnxruntime"
PLUGIN_INSTALL="$HOME/.config/obs-studio/plugins/obs-backgroundremoval"
PLUGIN_BIN="$PLUGIN_INSTALL/bin/64bit"
PLUGIN_DATA="$PLUGIN_INSTALL/data"

if [ ! -f "$BUILD_DIR/build/obs-backgroundremoval.so" ]; then
    echo "ERROR: No build found at $BUILD_DIR/build. Run ./build_obs_plugin.sh first."
    exit 1
fi

mkdir -p "$PLUGIN_BIN/obs-backgroundremoval" "$PLUGIN_DATA/models"

# Plugin .so
cp "$BUILD_DIR/build/obs-backgroundremoval.so" "$PLUGIN_BIN/"
# Rewrite RUNPATH so OBS finds libonnxruntime.so.1 in $ORIGIN/obs-backgroundremoval/
# (the build bakes in the /tmp path which doesn't exist at runtime)
conda run --no-capture-output -n obs-segmentation patchelf \
    --set-rpath '$ORIGIN/obs-backgroundremoval:/usr/local/lib' \
    "$PLUGIN_BIN/obs-backgroundremoval.so"

# ORT runtime libs go in $ORIGIN/obs-backgroundremoval/ (matches RUNPATH in .so)
cp "$ORT_DIR/lib/libonnxruntime.so.${ORT_VERSION:-1.20.1}"   "$PLUGIN_BIN/obs-backgroundremoval/" 2>/dev/null || \
cp "$ORT_DIR/lib/libonnxruntime.so.1"*                        "$PLUGIN_BIN/obs-backgroundremoval/" 2>/dev/null || true
cp "$ORT_DIR/lib/libonnxruntime_providers_shared.so"          "$PLUGIN_BIN/obs-backgroundremoval/"
cp "$ORT_DIR/lib/libonnxruntime_providers_cuda.so"            "$PLUGIN_BIN/obs-backgroundremoval/" || true
# TensorRT provider: prefer conda conda-forge version, fall back to official GPU binary
cp "$CONDA_PREFIX/lib/python3.11/site-packages/onnxruntime/capi/libonnxruntime_providers_tensorrt.so" \
    "$PLUGIN_BIN/obs-backgroundremoval/" 2>/dev/null || \
cp /tmp/onnxruntime-linux-x64-gpu-1.20.1/lib/libonnxruntime_providers_tensorrt.so \
    "$PLUGIN_BIN/obs-backgroundremoval/" || true

# Data: models, effects, locale
cp -r "$BUILD_DIR/data/." "$PLUGIN_DATA/"

# Our custom model
cp "$SCRIPT_DIR/model/segformer_hat.onnx" "$PLUGIN_DATA/models/segformer_hat.onnx" 2>/dev/null || true

echo "Plugin installed to $PLUGIN_INSTALL"
echo "  bin/64bit/obs-backgroundremoval.so"
echo "  data/models/segformer_hat.onnx"

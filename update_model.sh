#!/usr/bin/env bash
# Export latest checkpoint to ONNX and deploy it to the OBS plugin.
#
# IMPORTANT: The conda environment must have onnxruntime==1.20.1 installed.
# The OBS plugin was built against this version and will not load with other versions.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_MODELS="$HOME/.config/obs-studio/plugins/obs-backgroundremoval/data/models"

echo "==> Exporting ONNX..."
conda run --no-capture-output -n obs-segmentation python "$SCRIPT_DIR/export_onnx.py"

echo "==> Copying to OBS plugin..."
cp "$SCRIPT_DIR/model/segformer_hat.onnx" "$PLUGIN_MODELS/segformer_hat.onnx"

echo "Done. Restart OBS to load the new model."

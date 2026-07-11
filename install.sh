#!/usr/bin/env bash
# One-time setup: Python env, TensorRT, SAM2 checkpoint.
set -e

# ── Python environment ────────────────────────────────────────────────────────
conda create -y -n obs-segmentation python=3.11 2>/dev/null || true
conda run --no-capture-output -n obs-segmentation pip install \
    torch torchvision --index-url https://download.pytorch.org/whl/cu124
conda run --no-capture-output -n obs-segmentation pip install -r requirements.txt
# IMPORTANT: Install onnxruntime from conda (includes native .so libraries).
# The pip wheel does not include libonnxruntime.so needed by the OBS plugin.
conda run --no-capture-output -n obs-segmentation conda install -c conda-forge -y onnxruntime=1.20.1
# Download TensorRT provider library for onnxruntime (conda build lacks this).
# Conda-forge onnxruntime was built without TensorRT support; we need the provider .so
# from the official ONNX Runtime GPU binary to use system TensorRT via OBS plugin.
if [ ! -f /tmp/onnxruntime-linux-x64-gpu-1.20.1/lib/libonnxruntime_providers_tensorrt.so ]; then
    cd /tmp
    wget -q --show-progress https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-gpu-1.20.1.tgz
    tar -xf onnxruntime-linux-x64-gpu-1.20.1.tgz
fi
conda run --no-capture-output -n obs-segmentation pip install \
    git+https://github.com/facebookresearch/sam2.git

# ── TensorRT (must match driver; driver 570 supports CUDA <= 12.8) ────────────
# TensorRT 10.9.0 is the latest version built for CUDA 12.8.
sudo apt-get install -y --allow-downgrades \
    libnvinfer10=10.9.0.34-1+cuda12.8 \
    libnvinfer-plugin10=10.9.0.34-1+cuda12.8 \
    libnvonnxparsers10=10.9.0.34-1+cuda12.8

# ── SAM2 checkpoint ───────────────────────────────────────────────────────────
mkdir -p checkpoints
if [ ! -f checkpoints/sam2.1_hiera_large.pt ]; then
    wget -q --show-progress -P checkpoints \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
fi

echo ""
echo "Installation complete."
echo ""
echo "=== Label Studio Setup (one-time) ====================================="
echo ""
echo "1. Start Label Studio:"
echo "   ./start_labelstudio.sh"
echo ""
echo "2. Open http://localhost:8080, create an account and log in."
echo ""
echo "3. New Project → Labeling Setup → paste this config:"
echo ""
echo '   <View>'
echo '     <Image name="image" value="$image"/>'
echo '     <BrushLabels name="label" toName="image">'
echo '       <Label value="person" background="#FF0000"/>'
echo '     </BrushLabels>'
echo '   </View>'
echo ""
echo "4. Settings → Storage → Local Files"
echo "   Path: $(pwd)/data/frames    Regex: .*\\.png"
echo ""
echo "5. Generate tasks file:"
echo "   conda run --no-capture-output -n obs-segmentation python scripts/export_labelstudio_tasks.py"
echo ""
echo "6. Import → Upload → select data/labelstudio_tasks.json"
echo ""
echo "======================================================================="
echo ""
echo "Then build and install the OBS plugin:"
echo "   ./build_obs_plugin.sh"

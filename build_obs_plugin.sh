#!/usr/bin/env bash
# Build obs-backgroundremoval with our custom SegFormer model and GPU support.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OBS_SRC=/tmp/obs-studio
OBS_PREFIX=/usr/local
BUILD_DIR=/tmp/obs-backgroundremoval
# IMPORTANT: The conda environment must use this same ONNX Runtime version.
# If you change this, also update requirements.txt or explicitly pip install onnxruntime==X.Y.Z
ORT_VERSION=1.20.1
ORT_DIR="$BUILD_DIR/onnxruntime"
ORT_TGZ="onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz"
PLUGIN_INSTALL="$HOME/.config/obs-studio/plugins/obs-backgroundremoval"
PLUGIN_BIN="$PLUGIN_INSTALL/bin/64bit"

# ── 1. Build deps ─────────────────────────────────────────────────────────────
echo "==> Installing build dependencies..."
sudo apt-get install -y \
    ninja-build pkg-config \
    libgl-dev libpulse-dev libasound2-dev \
    libx11-dev libx11-xcb-dev \
    libxcb-xfixes0-dev libxcb-shape0-dev libxcb-shm0-dev \
    libxcb-xinerama0-dev libxcb-composite0-dev libxcb-randr0-dev \
    libxcb-image0-dev libxcb-keysyms1-dev libxcb-xinput-dev \
    libxkbcommon-dev libxkbcommon-x11-dev \
    libwayland-dev \
    libjansson-dev libluajit-5.1-dev libspeexdsp-dev \
    zlib1g-dev libmbedtls-dev \
    libavcodec-dev libavformat-dev libavutil-dev libswresample-dev libswscale-dev \
    libcurl4-openssl-dev libsimde-dev uthash-dev \
    libjpeg-dev libpng-dev libtiff-dev \
    qt6-base-dev qt6-base-private-dev libqt6svg6-dev qt6-wayland \
    libpipewire-0.3-dev libv4l-dev libva-dev libpci-dev libffmpeg-nvenc-dev \
    nlohmann-json3-dev libqrcodegencpp-dev libdrm-dev

# ── 2. Build GLib 2.76 from source (PipeWire plugin requires >= 2.76) ────────
GLIB_VERSION=2.76.6
if ! pkg-config --atleast-version=2.76 gio-2.0 2>/dev/null; then
    echo "==> Installing GLib build deps..."
    sudo apt-get install -y python3-pip libffi-dev libmount-dev ninja-build
    sudo pip3 install --quiet --upgrade meson

    echo "==> Cloning GLib ${GLIB_VERSION}..."
    [ -d /tmp/glib/.git ] || git clone --depth 1 --branch "${GLIB_VERSION}" \
        https://gitlab.gnome.org/GNOME/glib.git /tmp/glib

    echo "==> Building GLib ${GLIB_VERSION}..."
    meson setup /tmp/glib/build /tmp/glib \
        --prefix=/usr/local \
        --buildtype=release \
        -Dtests=false
    ninja -C /tmp/glib/build
    sudo meson install -C /tmp/glib/build --no-rebuild
    sudo ldconfig
else
    echo "==> GLib >= 2.76 already installed, skipping."
fi

# ── 3. Build OpenCV 4.9 from source (cv::stackBlur requires >= 4.7) ──────────
OPENCV_VERSION=4.9.0
if ! pkg-config --atleast-version=4.7 opencv4 2>/dev/null; then
    echo "==> Cloning OpenCV ${OPENCV_VERSION}..."
    [ -d /tmp/opencv/.git ] || git clone --depth 1 --branch "${OPENCV_VERSION}" \
        https://github.com/opencv/opencv.git /tmp/opencv

    echo "==> Building OpenCV ${OPENCV_VERSION} (core + imgproc only)..."
    cmake -S /tmp/opencv -B /tmp/opencv/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DBUILD_LIST=core,imgproc \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
        -DWITH_CUDA=OFF -DWITH_GTK=OFF -DWITH_QT=OFF

    cmake --build /tmp/opencv/build --parallel "$(nproc)"
    sudo cmake --install /tmp/opencv/build
    sudo ldconfig
else
    echo "==> OpenCV >= 4.7 already installed, skipping."
fi

# ── 4. Build OBS 32.1.2 ───────────────────────────────────────────────────────
if [ ! -f "$OBS_PREFIX/bin/obs" ]; then
    echo "==> Cloning OBS 32.1.2..."
    [ -d "$OBS_SRC/.git" ] || git clone --depth 1 --branch 32.1.2 \
        https://github.com/obsproject/obs-studio.git "$OBS_SRC"

    # Fix custom FFmpeg build: version string must be numeric for OBS cmake
    if grep -q "N-[0-9]" /usr/local/include/libavutil/ffversion.h 2>/dev/null; then
        sudo sed -i 's/#define FFMPEG_VERSION "[^"]*"/#define FFMPEG_VERSION "7.0.0"/' \
            /usr/local/include/libavutil/ffversion.h
    fi

    echo "==> Initializing OBS submodules..."
    git -C "$OBS_SRC" submodule update --init plugins/obs-browser plugins/obs-websocket

    # Fix Qt6 enum-conversion error in OBS source
    sed -i 's/colorLabel->setFrameStyle(QFrame::Sunken | QFrame::Panel)/colorLabel->setFrameStyle(static_cast<int>(QFrame::Sunken) | static_cast<int>(QFrame::Panel))/' \
        "$OBS_SRC/shared/properties-view/properties-view.cpp"
    sed -i 's/fontLabel->setFrameStyle(QFrame::Sunken | QFrame::Panel)/fontLabel->setFrameStyle(static_cast<int>(QFrame::Sunken) | static_cast<int>(QFrame::Panel))/' \
        "$OBS_SRC/shared/properties-view/properties-view.cpp"

    echo "==> Building OBS..."
    cmake -S "$OBS_SRC" -B "$OBS_SRC/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_INSTALL_PREFIX="$OBS_PREFIX" \
        -DENABLE_FRONTEND=ON \
        -DENABLE_PLUGINS=ON \
        -DENABLE_SCRIPTING=OFF \
        -DENABLE_WAYLAND=ON \
        -DENABLE_PIPEWIRE=ON \
        -DENABLE_AJA=OFF \
        -DENABLE_BROWSER=OFF \
        -DENABLE_NEW_MPEGTS_OUTPUT=OFF \
        -DENABLE_NVENC=OFF \
        -DENABLE_QSV11=OFF \
        -DENABLE_WEBRTC=OFF \
        -DENABLE_WEBSOCKET=OFF \
        -DENABLE_VLC=OFF \
        -DCMAKE_PREFIX_PATH=/usr/local

    cmake --build "$OBS_SRC/build" --parallel "$(nproc)"
    sudo cmake --install "$OBS_SRC/build" || true
    sudo ldconfig
else
    echo "==> OBS already installed, skipping."
fi

# ── 5. Clone plugin source ────────────────────────────────────────────────────
if [ ! -d "$BUILD_DIR/.git" ]; then
    echo "==> Cloning obs-backgroundremoval 1.3.3..."
    git clone --depth 1 --branch 1.3.3 \
        https://github.com/royshil/obs-backgroundremoval.git "$BUILD_DIR"
else
    echo "==> obs-backgroundremoval already cloned, skipping."
fi

# ── 6. Download ONNX Runtime GPU ──────────────────────────────────────────────
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_TGZ}"
if [ ! -f "$ORT_DIR/lib/libonnxruntime.so" ]; then
    echo "==> Downloading ONNX Runtime ${ORT_VERSION} GPU..."
    wget -q --show-progress -P /tmp "$ORT_URL"
    mkdir -p "$ORT_DIR"
    tar -xf "/tmp/$ORT_TGZ" -C "$ORT_DIR" --strip-components=1
    rm "/tmp/$ORT_TGZ"
    [ -e "$ORT_DIR/lib64" ] || ln -s lib "$ORT_DIR/lib64"
    # ORT GPU tarball ships include/onnxruntime/ but cmake targets expect include/
    sed -i 's|"${_IMPORT_PREFIX}/include/onnxruntime"|"${_IMPORT_PREFIX}/include"|g' \
        "$ORT_DIR/lib/cmake/onnxruntime/onnxruntimeTargets.cmake" 2>/dev/null || true
else
    echo "==> ONNX Runtime already downloaded, skipping."
fi

# ── 7. Patch plugin ───────────────────────────────────────────────────────────
# OpenCV:: namespace aliases missing in system-fallback cmake branch (else block)
if ! grep -q "# PATCH: OpenCV aliases for system fallback" "$BUILD_DIR/CMakeLists.txt"; then
    # Insert aliases after find_package(OpenCV CONFIG REQUIRED) in the else() block
    sed -i '/^else()$/,/^endif()$/{
        /^  find_package(OpenCV CONFIG REQUIRED)$/{
            a\  # PATCH: OpenCV aliases for system fallback\n  add_library(OpenCV::opencv_core ALIAS opencv_core)\n  add_library(OpenCV::opencv_imgproc ALIAS opencv_imgproc)
        }
    }' "$BUILD_DIR/CMakeLists.txt"
fi

if ! grep -q "MODEL_SEGFORMER" "$BUILD_DIR/src/consts.h"; then
    echo "==> Patching plugin source for SegFormer..."
    sed -i 's|const char \*const MODEL_PPHUMANSEG.*|&\nconst char *const MODEL_SEGFORMER = "models/segformer_hat.onnx";|' \
        "$BUILD_DIR/src/consts.h"
    sed -i 's|obs_property_list_add_string(p_model_select, obs_module_text("PPHumanSeg"), MODEL_PPHUMANSEG);|&\n\tobs_property_list_add_string(p_model_select, obs_module_text("SegFormer (custom)"), MODEL_SEGFORMER);|' \
        "$BUILD_DIR/src/background-filter.cpp"
    sed -i 's|if (tf->modelSelection == MODEL_PPHUMANSEG) {|if (tf->modelSelection == MODEL_PPHUMANSEG \|\| tf->modelSelection == MODEL_SEGFORMER) {|' \
        "$BUILD_DIR/src/background-filter.cpp"
else
    echo "==> Plugin already patched, skipping."
fi

# Patch ort-session-utils.cpp with debug logging and inference timing
cp "$SCRIPT_DIR/src/ort-session-utils.cpp" \
    "$BUILD_DIR/src/ort-utils/ort-session-utils.cpp"

# ── 8. Export + copy ONNX model ───────────────────────────────────────────────
echo "==> Exporting segformer_hat.onnx..."
conda run --no-capture-output -n obs-segmentation python "$SCRIPT_DIR/export_onnx.py"
cp "$SCRIPT_DIR/model/segformer_hat.onnx" "$BUILD_DIR/data/models/segformer_hat.onnx"

# ── 9. Configure + build plugin ──────────────────────────────────────────────
LIBOBS_CMAKE=$(find "$OBS_PREFIX/lib" -name "libobsConfig.cmake" 2>/dev/null | head -1 | xargs dirname 2>/dev/null || true)
if [ -z "$LIBOBS_CMAKE" ]; then
    echo "ERROR: Could not find libobs cmake config under $OBS_PREFIX"
    exit 1
fi

echo "==> Configuring plugin..."
rm -rf "$BUILD_DIR/build"
cmake -S "$BUILD_DIR" -B "$BUILD_DIR/build" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$OBS_PREFIX;$ORT_DIR" \
    -Dlibobs_DIR="$LIBOBS_CMAKE" \
    -DOpenCV_DIR=/usr/local/lib/cmake/opencv4 \
    -DUSE_SYSTEM_ONNXRUNTIME=OFF \
    -DUSE_PKGCONFIG=OFF \
    -DENABLE_FRONTEND_API=OFF \
    -DENABLE_QT=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON

echo "==> Building plugin..."
cmake --build "$BUILD_DIR/build" --parallel "$(nproc)"

# ── 10. Install plugin ────────────────────────────────────────────────────────
echo "==> Installing plugin to $PLUGIN_INSTALL ..."
"$SCRIPT_DIR/install_obs_plugin.sh"

echo ""
echo "Done. Start OBS and select 'SegFormer (custom)' as the segmentation model."

# OBS Person Segmentation — Custom Background Removal

OBS's built-in background removal doesn't work well for everyone. This project
lets you train a segmentation model on your own webcam footage and deploy it
into OBS via the [obs-backgroundremoval](https://github.com/royshil/obs-backgroundremoval)
plugin — tuned to you.

---

## How It Works

```
Webcam → Capture frames → Annotate with SAM2 → Fine-tune SegFormer-B0 → Export ONNX → OBS
```

Record a couple images of yourself, annotate the frames, train — and you have a
model that knows exactly what you look like. If you don't like the outcome, you can always come back, capture and annotate additional photos and retrain model.

A local web UI drives the entire pipeline:

| Screen | What it does |
|---|---|
| **Capture** (`/`) | Streams your webcam, lets you save frames, shows live segmentation with the current model |
| **Annotate** (`/annotate`) | Point-click annotation via SAM2 — click your hat to include it in the mask |
| **Train** (`/train`) | Kicks off fine-tuning in the background, streams training logs live |
| **Eval** (`/eval`) | Runs IoU evaluation against your annotated frames, shows predicted vs ground-truth masks side-by-side |

The backend is a FastAPI server running inference on your GPU. SAM2 handles
annotation (one or two clicks per frame) and additional tools allow you to finetune the results. Training uses HuggingFace Transformers
on top of `s3nh/SegFormer-b0-person-segmentation`. The finished model is exported
to ONNX and dropped into OBS.

---

## Requirements

- Linux (Ubuntu recommended)
- NVIDIA RTX GPU with CUDA 12.4+
- [Conda](https://docs.conda.io/en/latest/miniconda.html)
- OBS Studio with [obs-backgroundremoval](https://github.com/royshil/obs-backgroundremoval) plugin

---

## Installation

```bash
# 1. Clone
git clone <this-repo>
cd obs-segmentation

# 2. Install Python env, SAM2, TensorRT, and ONNX Runtime
./install.sh

# 3. Build and install the OBS plugin (patches it to support custom ONNX models)
./build_obs_plugin.sh
```

`install.sh` will:
- Create a conda env `obs-segmentation` with PyTorch (CUDA 12.4)
- Install `onnxruntime==1.20.1` from conda-forge (required to match the plugin ABI)
- Download the SAM2 Large checkpoint (~2 GB)
- Install TensorRT 10.9 system packages

---

## Usage

### 1. Start the backend

```bash
./start_backend.sh
```

Open [http://localhost:8000](http://localhost:8000).

### 2. Capture frames

On the main page, point your webcam at yourself and click **Capture** to save
frames. As little as 30-50 frames with varied angles and lighting can yield pretty good results.

### 3. Annotate

Go to [http://localhost:8000/annotate](http://localhost:8000/annotate).

For each frame, click on yourself — SAM2 generates a precise mask from your
clicks. If necessary, adjust it manually. Save it. Frames with saved masks show a checkmark.

### 4. Train

Go to [http://localhost:8000/train](http://localhost:8000/train) and click
**Start Training**. Training logs stream live. On an RTX GPU, ~50 frames takes
roughly 5–10 minutes (30 epochs).

When training finishes the model reloads automatically — go back to the main
page to see the updated segmentation.

### 5. Evaluate

Go to [http://localhost:8000/eval](http://localhost:8000/eval) to see IoU
scores and a side-by-side comparison of predicted vs ground-truth masks.

### 6. Deploy to OBS

```bash
./update_model.sh
```

This exports the trained model to ONNX and copies it to OBS's model directory.
Restart OBS, then:

1. Add your webcam as a **Video Capture Device**.
2. Right-click → **Filters** → **+** → **Background Removal**.
3. Select your custom model under **Model**. It should be called 'SegFormer (custom)'.

---
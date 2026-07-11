# Fine-Tuning SegFormer-B0 for Person Segmentation (with Hat Support)

## Goal

Fine-tune `s3nh/SegFormer-b0-person-segmentation` on your own webcam images
(including your hat) so that the segmentation mask correctly includes the full
head + hat. Export to ONNX for use in **obs-backgroundremoval**.

---

## Pipeline Overview

```
Webcam frames → Annotate (LabelMe) → Fine-tune SegFormer-B0 → Export ONNX → OBS
```

---

## Step 1 — Capture Frames

Record a short clip of yourself wearing your hat in OBS, then extract ~100 frames
with ffmpeg:

```bash
ffmpeg -i your_clip.mp4 -vf fps=2 frames/frame_%04d.png
```

Tips for a good dataset:
- Include different angles (slightly left, right, straight on)
- Include different lighting conditions if possible
- Make sure the hat brim/top is clearly visible in most frames

---

## Step 2 — Annotate with LabelMe

Install LabelMe (free, open source):

```bash
pip install labelme
labelme
```

For each image:
1. Open image → `Edit > Create Polygons`
2. Draw a polygon around your **full silhouette including the hat**
3. Label it `person`
4. Save (produces a `.json` per image)

**Target:** ~50–100 annotated images is enough for fine-tuning.

Convert LabelMe JSON annotations to segmentation PNG masks:

```bash
pip install labelme2voc  # or use the script below
```

Or use this conversion script (`convert_masks.py`):

```python
import json, os
import numpy as np
from PIL import Image, ImageDraw

def labelme_to_mask(json_path, out_path):
    with open(json_path) as f:
        data = json.load(f)
    h, w = data["imageHeight"], data["imageWidth"]
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for shape in data["shapes"]:
        if shape["label"] == "person":
            pts = [tuple(p) for p in shape["points"]]
            draw.polygon(pts, fill=1)
    mask.save(out_path)

os.makedirs("masks", exist_ok=True)
for fn in os.listdir("frames"):
    if fn.endswith(".png"):
        jf = fn.replace(".png", ".json")
        if os.path.exists(f"annotations/{jf}"):
            labelme_to_mask(f"annotations/{jf}", f"masks/{fn}")
```

Your final dataset structure should look like:

```
dataset/
├── images/
│   ├── frame_0001.png
│   ├── frame_0002.png
│   └── ...
└── masks/
    ├── frame_0001.png   # grayscale: 0=background, 1=person
    ├── frame_0002.png
    └── ...
```

---

## Step 3 — Install Dependencies

```bash
pip install torch torchvision transformers datasets evaluate
pip install albumentations opencv-python pillow
```

---

## Step 4 — Fine-Tune the Model

Save as `train.py` and run it:

```python
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    TrainingArguments,
    Trainer,
)
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
import evaluate

# ── Config ──────────────────────────────────────────────────────────────────
IMAGES_DIR = "dataset/images"
MASKS_DIR  = "dataset/masks"
OUTPUT_DIR = "segformer-hat-finetuned"
BASE_MODEL = "s3nh/SegFormer-b0-person-segmentation"
IMG_SIZE   = 512
EPOCHS     = 30
LR         = 6e-5
BATCH_SIZE = 4

id2label = {0: "background", 1: "person"}
label2id = {"background": 0, "person": 1}

# ── Dataset ──────────────────────────────────────────────────────────────────
class SegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_paths = sorted([
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir) if f.endswith(".png")
        ])
        self.mask_paths = sorted([
            os.path.join(mask_dir, f)
            for f in os.listdir(mask_dir) if f.endswith(".png")
        ])
        self.transform = transform
        self.processor = SegformerImageProcessor.from_pretrained(BASE_MODEL)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask  = np.array(Image.open(self.mask_paths[idx]))

        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]

        # processor expects PIL or numpy
        image_pil = Image.fromarray(image)
        encoded = self.processor(
            images=image_pil,
            segmentation_maps=mask,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"].squeeze(),
            "labels": encoded["labels"].squeeze().long(),
        }

train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.7),
    A.GaussNoise(p=0.3),
])
val_transform = A.Compose([A.Resize(IMG_SIZE, IMG_SIZE)])

# 90/10 split
all_files = sorted(os.listdir(IMAGES_DIR))
split = int(0.9 * len(all_files))
# simple approach: use transform to differentiate train/val
full_ds = SegDataset(IMAGES_DIR, MASKS_DIR)
train_ds = SegDataset(IMAGES_DIR, MASKS_DIR, transform=train_transform)
val_ds   = SegDataset(IMAGES_DIR, MASKS_DIR, transform=val_transform)
# slice manually if needed — for small datasets just use full set for both
train_ds.image_paths = full_ds.image_paths[:split]
train_ds.mask_paths  = full_ds.mask_paths[:split]
val_ds.image_paths   = full_ds.image_paths[split:]
val_ds.mask_paths    = full_ds.mask_paths[split:]

# ── Model ────────────────────────────────────────────────────────────────────
model = SegformerForSemanticSegmentation.from_pretrained(
    BASE_MODEL,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# ── Metrics ──────────────────────────────────────────────────────────────────
metric = evaluate.load("mean_iou")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    return metric.compute(
        predictions=preds,
        references=labels,
        num_labels=2,
        ignore_index=255,
    )

# ── Training ─────────────────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    remove_unused_columns=False,
    fp16=True,  # use your RTX GPU
    logging_steps=5,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
print("✅ Training complete. Model saved to", OUTPUT_DIR)
```

Run it:

```bash
python train.py
```

Training 30 epochs on ~100 images takes **roughly 5–10 minutes** on an RTX GPU.

---

## Step 5 — Export to ONNX

Save as `export_onnx.py`:

```python
import torch
from transformers import SegformerForSemanticSegmentation

OUTPUT_DIR  = "segformer-hat-finetuned"
ONNX_PATH   = "segformer_hat.onnx"
IMG_SIZE    = 512

model = SegformerForSemanticSegmentation.from_pretrained(OUTPUT_DIR)
model.eval()

dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

torch.onnx.export(
    model,
    (dummy,),
    ONNX_PATH,
    opset_version=12,
    input_names=["pixel_values"],
    output_names=["logits"],
    dynamic_axes={
        "pixel_values": {0: "batch"},
        "logits":       {0: "batch"},
    },
)
print("✅ ONNX model saved to", ONNX_PATH)
```

```bash
python export_onnx.py
```

---

## Step 6 — Test Inference (Optional)

Quick sanity check before loading into OBS:

```python
import onnxruntime as ort
import numpy as np
from PIL import Image

session = ort.InferenceSession("segformer_hat.onnx", providers=["CUDAExecutionProvider"])

img = Image.open("test_frame.png").resize((512, 512)).convert("RGB")
x = np.array(img).transpose(2, 0, 1).astype(np.float32)[None] / 255.0

logits = session.run(None, {"pixel_values": x})[0]  # (1, 2, 128, 128)
mask = logits.argmax(axis=1)[0]  # 0=bg, 1=person

# Upsample back to 512x512
from PIL import Image as PILImage
import numpy as np
mask_img = PILImage.fromarray((mask * 255).astype(np.uint8)).resize((512, 512))
mask_img.save("test_mask.png")
print("✅ Mask saved to test_mask.png")
```

---

## Step 7 — Use in OBS via obs-backgroundremoval

The obs-backgroundremoval plugin supports custom ONNX models. Copy your
`segformer_hat.onnx` file into the plugin's model directory:

- **Windows:** `C:\Program Files\obs-studio\data\obs-plugins\obs-backgroundremoval\models\`
- **Linux:** `~/.config/obs-studio/plugins/obs-backgroundremoval/models/`
- **macOS:** `~/Library/Application Support/obs-studio/plugins/obs-backgroundremoval/models/`

Then in OBS:
1. Add a **Video Capture Device** source (your webcam)
2. Right-click → **Filters** → **+** → **Background Removal**
3. Under **Model**, select your custom ONNX file
4. Set **Model Input Size** to `512`
5. Adjust **Threshold** and **Feather** sliders to taste

---

## Step 8 — Automated Model Updates with `update_model.sh`

After training, you can quickly export and deploy a new model to OBS in one command:

```bash
./update_model.sh
```

This script:
1. Exports the latest trained checkpoint to ONNX format
2. Copies it to `~/.config/obs-studio/plugins/obs-backgroundremoval/data/models/segformer_hat.onnx`
3. Tells you to restart OBS to load the new model

**Requires:** The conda environment must have `onnxruntime==1.20.1` installed (this version is pinned to match the plugin build).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Hat still clipped | Add more annotated frames with hat brim clearly visible; try from slightly above angle |
| Flickering mask edges | Increase **Smooth Silhouette** in obs-backgroundremoval filter settings |
| ONNX export errors | Try `opset_version=11` instead of `12` |
| CUDA out of memory | Reduce `BATCH_SIZE` to `2` or `IMG_SIZE` to `256` |
| `ignore_mismatched_sizes` warning | Normal when loading a 2-class head from a multi-class checkpoint — safe to ignore |

---

## Summary

| Step | Tool | Time estimate |
|---|---|---|
| Capture frames | OBS + ffmpeg | 10 min |
| Annotate | LabelMe | 30–60 min |
| Fine-tune | HuggingFace Transformers | 5–10 min (RTX GPU) |
| Export | torch.onnx | < 1 min |
| Deploy | obs-backgroundremoval | 5 min |

**Base model:** `s3nh/SegFormer-b0-person-segmentation`  
**HuggingFace Trainer docs:** https://huggingface.co/docs/transformers/en/tasks/semantic_segmentation  
**obs-backgroundremoval:** https://github.com/obs-backgroundremoval/obs-backgroundremoval

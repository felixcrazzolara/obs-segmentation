import asyncio
import base64
import io
import json
import subprocess
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import torch
import torch.nn.functional as F

MODEL_ID = "model"  # fine-tuned checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = SegformerImageProcessor()
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ROOT = Path(__file__).parent.parent
FRAMES_DIR = ROOT / "data" / "frames"
MASKS_DIR  = ROOT / "data" / "masks"

EVAL_CACHE = ROOT / "data" / "eval_cache.json"

app.mount("/frames", StaticFiles(directory=FRAMES_DIR), name="frames")
app.mount("/masks",  StaticFiles(directory=MASKS_DIR),  name="masks")


# ── SAM 2 (lazy-loaded on first annotation request) ─────────────────────────

_sam2_predictor = None
_sam2_current_frame: str | None = None


def get_sam2_predictor():
    global _sam2_predictor
    if _sam2_predictor is None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam2 = build_sam2(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            str(ROOT / "checkpoints" / "sam2.1_hiera_large.pt"),
            device=device,
        )
        _sam2_predictor = SAM2ImagePredictor(sam2)
    return _sam2_predictor


def encode_mask(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ── Annotation endpoints ──────────────────────────────────────────────────────

@app.get("/annotate")
def annotate_ui():
    return FileResponse(ROOT / "frontend" / "annotate.html")


@app.get("/annotate/frames")
def list_frames():
    frames = sorted(f.name for f in FRAMES_DIR.glob("*.png"))
    done   = {f.name for f in MASKS_DIR.glob("*.png")}
    return [{"name": f, "done": f in done} for f in frames]


class PredictRequest(BaseModel):
    frame:  str
    points: list[list[float]]  # [[x, y], ...]
    labels: list[int]          # 1=positive, 0=negative


@app.post("/annotate/predict")
def annotate_predict(req: PredictRequest):
    global _sam2_current_frame
    predictor = get_sam2_predictor()

    if req.frame != _sam2_current_frame:
        img = np.array(Image.open(FRAMES_DIR / req.frame).convert("RGB"))
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            predictor.set_image(img)
        _sam2_current_frame = req.frame

    coords = np.array(req.points, dtype=np.float32)
    labels = np.array(req.labels, dtype=np.int32)

    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        masks, scores, _ = predictor.predict(
            point_coords=coords,
            point_labels=labels,
            multimask_output=True,
        )

    best = masks[scores.argmax()]
    return {"mask": encode_mask(best)}


class SaveMaskRequest(BaseModel):
    frame: str
    mask:  str  # base64 PNG


@app.post("/annotate/save_mask")
def annotate_save_mask(req: SaveMaskRequest):
    img_bytes = base64.b64decode(req.mask.split(",", 1)[-1])
    mask = Image.open(io.BytesIO(img_bytes)).convert("L")
    # Resize mask to match the original frame resolution
    frame_img = Image.open(FRAMES_DIR / req.frame)
    if mask.size != frame_img.size:
        mask = mask.resize(frame_img.size, Image.NEAREST)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    mask.save(MASKS_DIR / req.frame)
    return {"status": "saved"}


# ── Live segmentation preview ─────────────────────────────────────────────────

@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


class FrameRequest(BaseModel):
    image: str


@app.post("/segment")
def segment(req: FrameRequest):
    img_bytes = base64.b64decode(req.image.split(",", 1)[-1])
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    orig_w, orig_h = image.size

    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits

    mask = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    mask = mask.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)

    return {"mask": encode_mask(mask)}


# ── Evaluation ────────────────────────────────────────────────────────────────

def _latest_checkpoint_mtime() -> float:
    p = ROOT / "model" / "model.safetensors"
    return p.stat().st_mtime if p.exists() else 0.0


def _run_eval() -> dict:
    frames = sorted(f.name for f in FRAMES_DIR.glob("*.png"))
    results = []
    for fname in frames:
        gt_path = MASKS_DIR / fname
        if not gt_path.exists():
            continue
        image = Image.open(FRAMES_DIR / fname).convert("RGB")
        orig_w, orig_h = image.size
        gt = np.array(Image.open(gt_path).convert("L")) > 127  # bool H×W

        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        pred = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        pred = pred.argmax(dim=1).squeeze().cpu().numpy().astype(bool)  # bool H×W

        intersection = (pred & gt).sum()
        union = (pred | gt).sum()
        iou = float(intersection / union) if union > 0 else 1.0

        results.append({
            "frame": fname,
            "iou": round(iou, 4),
            "pred": encode_mask(pred.astype(np.uint8)),
            "gt":   encode_mask(gt.astype(np.uint8)),
        })

    mean_iou = float(np.mean([r["iou"] for r in results])) if results else 0.0
    cache = {"mean_iou": round(mean_iou, 4), "checkpoint_mtime": _latest_checkpoint_mtime(), "results": results}
    EVAL_CACHE.write_text(json.dumps(cache))
    return cache


@app.get("/eval")
def eval_ui():
    return FileResponse(ROOT / "frontend" / "eval.html")


@app.get("/eval/data")
def eval_data():
    if EVAL_CACHE.exists():
        cache = json.loads(EVAL_CACHE.read_text())
        if cache.get("checkpoint_mtime", 0) >= _latest_checkpoint_mtime():
            return cache
    return _run_eval()


# ── Capture ───────────────────────────────────────────────────────────────────

class CaptureRequest(BaseModel):
    image: str  # base64 data URL


@app.post("/capture")
def capture(req: CaptureRequest):
    existing = sorted(FRAMES_DIR.glob("frame_*.png"))
    next_idx = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
    fname = f"frame_{next_idx:04d}.png"
    img_bytes = base64.b64decode(req.image.split(",", 1)[-1])
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    image.save(FRAMES_DIR / fname)
    return {"frame": fname}


# ── Training ──────────────────────────────────────────────────────────────────

_train_proc: subprocess.Popen | None = None
_train_log: list[str] = []   # all lines buffered so reconnecting clients see full history
_train_done: bool = False


def _drain_stdout():
    """Background thread: reads proc stdout into _train_log, then reloads model."""
    global model, _train_done
    for line in _train_proc.stdout:
        _train_log.append(line.rstrip())
    # Training finished — reload weights and bust eval cache
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()
    if EVAL_CACHE.exists():
        EVAL_CACHE.unlink()
    _train_done = True


@app.get("/train")
def train_ui():
    return FileResponse(ROOT / "frontend" / "train.html")


@app.get("/train/status")
def train_status():
    if _train_proc is None:
        return {"state": "idle"}
    if _train_proc.poll() is None:
        return {"state": "running"}
    return {"state": "done", "returncode": _train_proc.returncode}


@app.post("/train/start")
def train_start():
    global _train_proc, _train_log, _train_done
    if _train_proc is not None and _train_proc.poll() is None:
        return {"state": "already_running"}
    _train_log = []
    _train_done = False
    _train_proc = subprocess.Popen(
        ["conda", "run", "--no-capture-output", "-n", "obs-segmentation", "python", "train.py"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    import threading
    threading.Thread(target=_drain_stdout, daemon=True).start()
    return {"state": "started"}


@app.get("/train/logs")
async def train_logs():
    async def stream():
        pos = 0
        while True:
            while pos < len(_train_log):
                yield f"data: {_train_log[pos]}\n\n"
                pos += 1
            if _train_done and pos >= len(_train_log):
                yield "data: __DONE__\n\n"
                break
            await asyncio.sleep(0.2)

    return StreamingResponse(stream(), media_type="text/event-stream")

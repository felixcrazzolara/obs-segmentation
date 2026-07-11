"""
Export fine-tuned SegFormer as a drop-in replacement for pphumanseg_fp32.onnx.

The plugin preprocesses with: x = (pixel/256 - 0.5) / 0.5  →  x ∈ [-1, 1]
We undo that and apply ImageNet normalization before feeding SegFormer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

MODEL_DIR = "model"
ONNX_PATH = "model/segformer_hat.onnx"
IMG_SIZE  = 512

# Compensate for PPHumanSeg plugin preprocessing: x_in = (pixel/256 - 0.5) / 0.5
# pixel ≈ (x_in + 1) * 128  →  x_imagenet = (pixel/255 - mean) / std
# Simplifies to: x_imagenet = x_in * scale + bias  (per channel)
_std  = torch.tensor([0.229, 0.224, 0.225])
_mean = torch.tensor([0.485, 0.456, 0.406])
SCALE = (128 / (255 * _std)).view(1, 3, 1, 1)
BIAS  = (128 / (255 * _std) - _mean / _std).view(1, 3, 1, 1)


class SegFormerONNX(nn.Module):
    def __init__(self, segformer):
        super().__init__()
        self.segformer = segformer
        self.register_buffer("scale", SCALE)
        self.register_buffer("bias",  BIAS)

    def forward(self, x):
        # x: [1, 3, H, W] in [-1, 1] (PPHumanSeg plugin preprocessing)
        h, w = x.shape[2], x.shape[3]
        x = x * self.scale + self.bias          # → ImageNet-normalized
        x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        logits = self.segformer(pixel_values=x).logits   # [1, 2, H/4, W/4]
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        probs = F.softmax(logits, dim=1)                 # [1, 2, H, W]
        # Plugin reads output as CV_32FC2 with shape [H, W] — needs BHWC: [1, H, W, 2]
        return probs.permute(0, 2, 3, 1)                 # [1, H, W, 2]


segformer = SegformerForSemanticSegmentation.from_pretrained(MODEL_DIR).eval()
model = SegFormerONNX(segformer).eval()

dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)  # [0, 1] range

torch.onnx.export(
    model,
    (dummy,),
    ONNX_PATH,
    opset_version=12,
    input_names=["pixel_values"],
    output_names=["output"],
)
print(f"ONNX model saved to {ONNX_PATH}")

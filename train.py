import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    TrainingArguments,
    Trainer,
)
import albumentations as A
import torch
import evaluate

IMAGES_DIR = "data/frames"
MASKS_DIR  = "data/masks"
OUTPUT_DIR = "model"
BASE_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"
IMG_SIZE   = 512
EPOCHS     = 150
LR         = 6e-5
BATCH_SIZE = 4

id2label = {0: "background", 1: "person"}
label2id = {"background": 0, "person": 1}

train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.7),
    A.GaussNoise(p=0.3),
])
val_transform = A.Compose([A.Resize(IMG_SIZE, IMG_SIZE)])


class SegDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.transform   = transform
        self.processor   = SegformerImageProcessor(size={"height": IMG_SIZE, "width": IMG_SIZE})

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask  = np.array(Image.open(self.mask_paths[idx]).convert("L"))
        mask  = (mask > 127).astype(np.int32)  # 255 → 1, 0 → 0

        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"].astype(np.int32)

        encoded = self.processor(
            images=Image.fromarray(image),
            segmentation_maps=mask,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"].squeeze(),
            "labels":       encoded["labels"].squeeze().long(),
        }


all_images = sorted([os.path.join(IMAGES_DIR, f) for f in os.listdir(IMAGES_DIR) if f.endswith(".png")])
all_masks  = sorted([os.path.join(MASKS_DIR,  f) for f in os.listdir(MASKS_DIR)  if f.endswith(".png")])

train_ds = SegDataset(all_images, all_masks, transform=train_transform)
val_ds   = SegDataset(all_images, all_masks, transform=val_transform)
print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

model = SegformerForSemanticSegmentation.from_pretrained(
    BASE_MODEL,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,  # replaces the 150-class head with a 2-class head
)

metric = evaluate.load("mean_iou")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits_tensor = torch.from_numpy(logits)
    logits_tensor = torch.nn.functional.interpolate(
        logits_tensor, size=labels.shape[-2:], mode="bilinear", align_corners=False
    )
    preds = logits_tensor.argmax(dim=1).numpy()
    results = metric.compute(predictions=preds, references=labels, num_labels=2, ignore_index=255)
    # Convert numpy arrays to lists so the Trainer can JSON-serialize them
    return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in results.items()}

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    remove_unused_columns=False,
    fp16=True,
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
print(f"Model saved to {OUTPUT_DIR}/")

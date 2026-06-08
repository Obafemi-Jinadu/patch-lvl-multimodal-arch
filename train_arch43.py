import os
import copy
import time
from torch.utils.data import Dataset, DataLoader
from arch_11_lora_43 import Text2BBox, dense_single_box_loss

import math
from typing import Dict, Tuple, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as ops
from tqdm import tqdm
import sys
sys.path.insert(0, "/media/obafemi/My Passport/underwater/UOT100_footage/UVOT400")

from refcocog_full import refer, build_samples, RefCOCOgDataset, refcoco_collate_fn

# =========================================================
# Config
# NOTE: when changing IMG resolution also update refcocog_full.py make_transform().
#   T.RandomResize([(252, 196)]) → H=196, W=252  (landscape, matches COCO 4:3)
# =========================================================
IMG_W        = 252
IMG_H        = 196
BATCH_SIZE   = 48
NUM_EPOCHS   = 60
LR           = 1e-4
LR_STEP_SIZE = 20
LR_STEP_GAMMA = 0.3
GRAD_CLIP    = 1.0
USE_AMP      = True

# Loss hyperparameters
LAMBDA_L1          = 5.0    # final box L1
LAMBDA_MATCHED_L1  = 2.0    # matched/intermediate box L1
LAMBDA_GIOU        = 1.0    # matched box CIoU
LAMBDA_FINAL_GIOU  = 3.0    # final box CIoU — heavier because this is what gets evaluated
LAMBDA_SCORE       = 1.0
LAMBDA_BG          = 0.5    # stronger negative suppression vs arch_38's 0.25
LAMBDA_CLS         = 1.0
LAMBDA_INTER       = 0.25    # deep supervision on intermediate decoder boxes/ was 0.5
COST_L1            = 1.0
COST_GIOU          = 1.0
COST_SCORE         = 0.5    # score is now a real matching signal vs arch_38's 0.1

EMA_DECAY    = 0.9999
SAVE_EVERY   = 10
CKPT_PREFIX  = "arch43"
RESUME_CKPT  = ""

# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# EMA
# =========================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay       = decay
        self.num_updates = 0
        self.module = copy.deepcopy(model)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        # ramp decay from ~0 at step 0 so early validation isn't polluted by random-init weights
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        self.num_updates += 1
        for ema_p, p in zip(self.module.parameters(), model.parameters()):
            ema_p.copy_(ema_p * d + p.detach() * (1.0 - d))
        for ema_b, b in zip(self.module.buffers(), model.buffers()):
            ema_b.copy_(b)

    def state_dict(self):
        return {"module": self.module.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        if isinstance(sd, dict) and "module" in sd:
            self.module.load_state_dict(sd["module"])
            self.num_updates = sd.get("num_updates", 0)
        else:
            self.module.load_state_dict(sd)


# =========================================================
# History
# =========================================================
history = {
    "train_loss": [], "train_ciou": [],
    "val_loss": [], "val_ciou": [], "val_top1_giou": [],
    "val_mean_iou_top1": [], "val_acc50_top1": [], "val_acc75_top1": [],
    "val_acc50_final": [], "val_acc75_final": [],
    "lr": [],
}


# =========================================================
# IoU evaluation helpers
# =========================================================
def cxcywh_to_xyxy_eval(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def compute_diag_iou(pred_cxcywh: torch.Tensor, gt_cxcywh: torch.Tensor) -> torch.Tensor:
    pred_xyxy = cxcywh_to_xyxy_eval(pred_cxcywh).clamp(0.0, 1.0)
    gt_xyxy   = cxcywh_to_xyxy_eval(gt_cxcywh).clamp(0.0, 1.0)
    return ops.box_iou(pred_xyxy, gt_xyxy).diag()


# =========================================================
# Training epoch
# =========================================================
def train_one_epoch(model, ema, train_loader, optimizer, scaler, device, epoch):
    model.train()
    running_loss   = 0.0
    running_ciou   = 0.0
    running_top1g  = 0.0
    running_l1     = 0.0
    running_fin_l1 = 0.0
    running_inter  = 0.0

    pbar = tqdm(train_loader, desc=f"Train [{epoch+1}]")

    for step, batch in enumerate(pbar):
        images               = batch["images"].to(device, non_blocking=True)
        texts                = batch["texts"]
        gt_boxes_cxcywh_norm = batch["bbox_cxcywh"].to(device, non_blocking=True)
        B                    = images.shape[0]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images, texts)

            patch_coords_norm = model._make_coords(
                image_h=images.shape[-2],
                image_w=images.shape[-1],
                device=images.device,
            ).unsqueeze(0).expand(B, -1, -1)

            loss, stats = dense_single_box_loss(
                outputs=outputs,
                gt_boxes_cxcywh_norm=gt_boxes_cxcywh_norm,
                patch_coords_norm=patch_coords_norm,
                image_h=images.shape[-2],
                image_w=images.shape[-1],
                lambda_l1=LAMBDA_L1,
                lambda_matched_l1=LAMBDA_MATCHED_L1,
                lambda_giou=LAMBDA_GIOU,
                lambda_final_giou=LAMBDA_FINAL_GIOU,
                lambda_score=LAMBDA_SCORE,
                lambda_bg=LAMBDA_BG,
                lambda_cls=LAMBDA_CLS,
                lambda_inter=LAMBDA_INTER,
                cost_l1=COST_L1,
                cost_giou=COST_GIOU,
                cost_score=COST_SCORE,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)

        running_loss   += loss.item()
        running_ciou   += stats["mean_ciou"]
        running_top1g  += stats["mean_giou_top1"]
        running_l1     += stats["loss_l1"]
        running_fin_l1 += stats["loss_final_l1"]
        running_inter  += stats["loss_inter"]

        n = step + 1
        pbar.set_postfix(
            loss=f"{running_loss/n:.4f}",
            ciou=f"{running_ciou/n:.4f}",
            top1g=f"{running_top1g/n:.4f}",
            inter=f"{running_inter/n:.4f}",
        )

    n = len(train_loader)
    return {
        "loss":           running_loss   / n,
        "mean_ciou":      running_ciou   / n,
        "mean_giou_top1": running_top1g  / n,
        "loss_l1":        running_l1     / n,
        "loss_final_l1":  running_fin_l1 / n,
        "loss_inter":     running_inter  / n,
    }


# =========================================================
# Validation epoch (uses EMA model)
# =========================================================
def validate_one_epoch(ema_model, val_loader, device, epoch):
    ema_model.eval()

    running_loss   = 0.0
    running_ciou   = 0.0
    running_top1g  = 0.0
    running_l1     = 0.0
    running_fin_l1 = 0.0
    running_inter  = 0.0

    sum_iou_top1    = 0.0
    sum_acc50_top1  = 0.0
    sum_acc75_top1  = 0.0
    sum_iou_final   = 0.0
    sum_acc50_final = 0.0
    sum_acc75_final = 0.0
    samples         = 0

    pbar = tqdm(val_loader, desc=f"Val   [{epoch+1}]")

    with torch.no_grad():
        for step, batch in enumerate(pbar):
            images               = batch["images"].to(device, non_blocking=True)
            texts                = batch["texts"]
            gt_boxes_cxcywh_norm = batch["bbox_cxcywh"].to(device, non_blocking=True)
            B                    = images.shape[0]
            samples             += B

            with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                outputs = ema_model(images, texts)

                patch_coords_norm = ema_model._make_coords(
                    image_h=images.shape[-2],
                    image_w=images.shape[-1],
                    device=images.device,
                ).unsqueeze(0).expand(B, -1, -1)

                loss, stats = dense_single_box_loss(
                    outputs=outputs,
                    gt_boxes_cxcywh_norm=gt_boxes_cxcywh_norm,
                    patch_coords_norm=patch_coords_norm,
                    image_h=images.shape[-2],
                    image_w=images.shape[-1],
                    lambda_l1=LAMBDA_L1,
                    lambda_matched_l1=LAMBDA_MATCHED_L1,
                    lambda_giou=LAMBDA_GIOU,
                    lambda_final_giou=LAMBDA_FINAL_GIOU,
                    lambda_score=LAMBDA_SCORE,
                    lambda_bg=LAMBDA_BG,
                    lambda_cls=LAMBDA_CLS,
                    lambda_inter=LAMBDA_INTER,
                    cost_l1=COST_L1,
                    cost_giou=COST_GIOU,
                    cost_score=COST_SCORE,
                )

            running_loss   += loss.item()
            running_ciou   += stats["mean_ciou"]
            running_top1g  += stats["mean_giou_top1"]
            running_l1     += stats["loss_l1"]
            running_fin_l1 += stats["loss_final_l1"]
            running_inter  += stats["loss_inter"]

            top1_iou = compute_diag_iou(
                outputs["final_box_top1"].float(), gt_boxes_cxcywh_norm.float()
            )
            sum_iou_top1   += top1_iou.sum().item()
            sum_acc50_top1 += (top1_iou >= 0.5).float().sum().item()
            sum_acc75_top1 += (top1_iou >= 0.75).float().sum().item()

            final_iou = compute_diag_iou(
                outputs["final_box_norm"].float(), gt_boxes_cxcywh_norm.float()
            )
            sum_iou_final   += final_iou.sum().item()
            sum_acc50_final += (final_iou >= 0.5).float().sum().item()
            sum_acc75_final += (final_iou >= 0.75).float().sum().item()

            n = step + 1
            pbar.set_postfix(
                loss=f"{running_loss/n:.4f}",
                acc50t=f"{sum_acc50_top1/samples:.4f}",
                acc75t=f"{sum_acc75_top1/samples:.4f}",
                acc50f=f"{sum_acc50_final/samples:.4f}",
            )

        if (epoch + 1) % 10 == 0:
            print(
                f"\n  [sample] pred_top1={outputs['final_box_top1'][0].tolist()}"
                f"  pred_final={outputs['final_box_norm'][0].tolist()}"
                f"  gt={gt_boxes_cxcywh_norm[0].tolist()}"
                f"  matched_idx_mean={stats['matched_idx_mean']:.1f}"
            )

    n_steps = len(val_loader)
    return {
        "loss":           running_loss   / n_steps,
        "mean_ciou":      running_ciou   / n_steps,
        "mean_giou_top1": running_top1g  / n_steps,
        "loss_l1":        running_l1     / n_steps,
        "loss_final_l1":  running_fin_l1 / n_steps,
        "loss_inter":     running_inter  / n_steps,
        "mean_iou_top1":  sum_iou_top1   / samples,
        "acc50_top1":     sum_acc50_top1  / samples,
        "acc75_top1":     sum_acc75_top1  / samples,
        "mean_iou_final": sum_iou_final   / samples,
        "acc50_final":    sum_acc50_final  / samples,
        "acc75_final":    sum_acc75_final  / samples,
    }


# =========================================================
# Dataset
# =========================================================
data_root = "/media/obafemi/My Passport/underwater/UOT100_footage/UVOT400/data"
coco_root = os.path.join(data_root, "images", "mscoco", "images")

train_ids = refer.getRefIds(split="train")
val_ids   = refer.getRefIds(split="val")

train_samples = build_samples(refer, train_ids, coco_root)
val_samples   = build_samples(refer, val_ids, coco_root)

train_dataset = RefCOCOgDataset(train_samples, mode="train")
val_dataset   = RefCOCOgDataset(val_samples,   mode="val")

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=4, pin_memory=True, collate_fn=refcoco_collate_fn,
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=4, pin_memory=True, collate_fn=refcoco_collate_fn,
)


# =========================================================
# Model
# =========================================================
model = Text2BBox(
    img_w=IMG_W,
    img_h=IMG_H,
    decoder_dim=768,
    num_heads=8,
    num_decoder_layers=6,
    num_fusion_layers=4,
    dropout=0.1,
    freeze_text_encoder=True,
    freeze_vision_encoder=True,
    vision_model_name="dinov2_vitb14",
    text_model_name="ViT-B-16",
    return_intermediate_boxes=True,
    lora_r=16,
    lora_alpha=32,
).to(device)

param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {param_count:,}")

ema = ModelEMA(model, decay=EMA_DECAY)

#optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)  # was 0.01
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_STEP_GAMMA)
scaler    = torch.amp.GradScaler(device="cuda", enabled=USE_AMP)

print(f"Trainable params: {param_count:,}  lr={LR}")


# =========================================================
# Resume
# =========================================================
start_epoch      = 0
best_val_loss    = float("inf")
best_acc50_top1  = 0.0
best_acc75_top1  = 0.0
best_acc50_final = 0.0

if RESUME_CKPT and os.path.isfile(RESUME_CKPT):
    print(f"Resuming from {RESUME_CKPT}")
    ckpt = torch.load(RESUME_CKPT, map_location=device)
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    start_epoch      = ckpt["epoch"]
    history          = ckpt.get("history", history)
    best_val_loss    = ckpt.get("best_val_loss",    best_val_loss)
    best_acc50_top1  = ckpt.get("best_acc50_top1",  best_acc50_top1)
    best_acc75_top1  = ckpt.get("best_acc75_top1",  best_acc75_top1)
    best_acc50_final = ckpt.get("best_acc50_final", best_acc50_final)
    print(f"  Resumed at epoch {start_epoch+1}  "
          f"best_acc50_top1={best_acc50_top1:.4f}  best_acc50_final={best_acc50_final:.4f}")


def save_full_ckpt(path: str, epoch: int):
    torch.save({
        "model":            model.state_dict(),
        "ema":              ema.state_dict(),
        "optimizer":        optimizer.state_dict(),
        "scheduler":        scheduler.state_dict(),
        "scaler":           scaler.state_dict(),
        "epoch":            epoch,
        "history":          history,
        "best_val_loss":    best_val_loss,
        "best_acc50_top1":  best_acc50_top1,
        "best_acc75_top1":  best_acc75_top1,
        "best_acc50_final": best_acc50_final,
    }, path)


# =========================================================
# Training loop
# =========================================================
for epoch in range(start_epoch, NUM_EPOCHS):
    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  lr={optimizer.param_groups[0]['lr']:.2e}")

    train_stats = train_one_epoch(
        model=model, ema=ema, train_loader=train_loader,
        optimizer=optimizer, scaler=scaler, device=device, epoch=epoch,
    )
    val_stats = validate_one_epoch(
        ema_model=ema.module, val_loader=val_loader, device=device, epoch=epoch,
    )

    elapsed = time.time() - t0

    print(
        f"Train | loss={train_stats['loss']:.4f}  ciou={train_stats['mean_ciou']:.4f}  "
        f"top1g={train_stats['mean_giou_top1']:.4f}  inter={train_stats['loss_inter']:.4f}"
    )
    print(
        f"Val   | loss={val_stats['loss']:.4f}  ciou={val_stats['mean_ciou']:.4f}  "
        f"top1g={val_stats['mean_giou_top1']:.4f}"
    )
    print(
        f"Top1  | meanIoU={val_stats['mean_iou_top1']:.4f}  "
        f"Acc@0.5={val_stats['acc50_top1']:.4f}  Acc@0.75={val_stats['acc75_top1']:.4f}"
    )
    print(
        f"Final | meanIoU={val_stats['mean_iou_final']:.4f}  "
        f"Acc@0.5={val_stats['acc50_final']:.4f}  Acc@0.75={val_stats['acc75_final']:.4f}"
    )
    print(f"Time: {elapsed:.1f}s")

    scheduler.step()

    history["train_loss"].append(train_stats["loss"])
    history["train_ciou"].append(train_stats["mean_ciou"])
    history["val_loss"].append(val_stats["loss"])
    history["val_ciou"].append(val_stats["mean_ciou"])
    history["val_top1_giou"].append(val_stats["mean_giou_top1"])
    history["val_mean_iou_top1"].append(val_stats["mean_iou_top1"])
    history["val_acc50_top1"].append(val_stats["acc50_top1"])
    history["val_acc75_top1"].append(val_stats["acc75_top1"])
    history["val_acc50_final"].append(val_stats["acc50_final"])
    history["val_acc75_final"].append(val_stats["acc75_final"])
    history["lr"].append(optimizer.param_groups[0]["lr"])

    if (epoch + 1) % SAVE_EVERY == 0:
        path = f"{CKPT_PREFIX}_epoch{epoch+1}.pth"
        save_full_ckpt(path, epoch)
        print(f"  Saved periodic checkpoint → {path}")

    if val_stats["loss"] < best_val_loss:
        best_val_loss = val_stats["loss"]
        torch.save(ema.state_dict(), f"{CKPT_PREFIX}_best_loss.pth")
        print(f"  Saved best-loss EMA  (loss={best_val_loss:.4f})")

    if val_stats["acc50_top1"] > best_acc50_top1:
        best_acc50_top1 = val_stats["acc50_top1"]
        torch.save(ema.state_dict(), f"{CKPT_PREFIX}_best_acc50_top1.pth")
        print(f"  Saved best Acc@0.5 Top1 → {best_acc50_top1:.4f}")

    if val_stats["acc75_top1"] > best_acc75_top1:
        best_acc75_top1 = val_stats["acc75_top1"]
        torch.save(ema.state_dict(), f"{CKPT_PREFIX}_best_acc75_top1.pth")
        print(f"  Saved best Acc@0.75 Top1 → {best_acc75_top1:.4f}")

    if val_stats["acc50_final"] > best_acc50_final:
        best_acc50_final = val_stats["acc50_final"]
        torch.save(ema.state_dict(), f"{CKPT_PREFIX}_best_acc50_final.pth")
        print(f"  Saved best Acc@0.5 Final → {best_acc50_final:.4f}")

print("\nTraining complete.")
print(f"Best val loss:        {best_val_loss:.4f}")
print(f"Best Acc@0.5 Top1:    {best_acc50_top1:.4f}")
print(f"Best Acc@0.75 Top1:   {best_acc75_top1:.4f}")
print(f"Best Acc@0.5 Final:   {best_acc50_final:.4f}")

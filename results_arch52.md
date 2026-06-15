# arch_52 — Training Results (RefCOCOg-umd)

**Architecture:** DINOv2 ViT-B/14 + CLIP ViT-B-16 · BidirectionalFusion (4L) · CrossAttentionDecoder (6L) · LoRA r=16 α=32
**Changes vs arch_51:** Input resolution 336×252 → **448×336** (768 patches vs 432, +78%) · BATCH_SIZE 32 → 20 · λ_BG ablation: ran λ=1.0 (ep1–29, killed), restarted with **λ_BG=0.75** (current)
**Key hyperparams:** LR=1e-4 constant · weight_decay=0.05 · scale jitter · λ_inter=0.25 · CIoU · cost_score=0.5 · λ_BG=0.75
**Trainable parameters:** identical to arch_51

---

## Key Finding (in progress)

arch_52 (λ=1.0) **failed** — 383:1 negative:positive patch pressure ratio at 768 patches overwhelmed score head discriminability. Killed at ep29 with no advantage over arch_51.

arch_52 (λ=0.75) **broke the 80% Acc@0.5 barrier at epoch 25** — first time in any run. Val loss minimum (2.2282 at ep25) is 0.098 below arch_51's all-time minimum. Acc@0.75 crossed 70% at ep27 (70.18%), matching arch_51's milestone 4 epochs earlier. At ep28: **80.02% Top1 Acc@0.5**, **70.24% Acc@0.75**. Run still in first oscillation cycle — peak not yet reached.

---

## Per-Epoch Results (λ_BG=0.75 restart)

| Epoch | Train Loss | Val Loss | Top1 Acc@0.5 | Top1 Acc@0.75 | Final Acc@0.5 | Final Acc@0.75 |
|-------|------------|----------|--------------|---------------|---------------|----------------|
| 1     | —          | —        | —            | —             | —             | —              |
| 2     | —          | —        | —            | —             | —             | —              |
| 3     | —          | —        | 0.7535       | 0.5788        | —             | —              |
| 4     | —          | —        | —            | —             | —             | —              |
| 5     | —          | —        | 0.7582       | 0.6070        | —             | —              |
| 12    | —          | 2.3111   | 0.7806       | 0.6685        | —             | —              |
| 13    | —          | 2.3186   | 0.7829       | 0.6691        | —             | —              |
| 14    | —          | 2.2977   | 0.7862       | 0.6761        | —             | —              |
| 15    | —          | 2.2907   | 0.7849       | 0.6806        | —             | —              |
| 17    | 1.9092     | 2.2679   | 0.7896       | 0.6869        | 0.7878        | 0.6902         |
| 18    | 1.8642     | 2.2477   | 0.7935       | 0.6904        | 0.7904        | 0.6906         |
| 19    | 1.8409     | 2.2476   | 0.7945       | 0.6932        | 0.7911        | 0.6930         |
| 20    | 1.8115     | 2.2619   | 0.7896       | 0.6914        | 0.7904        | 0.6924         |
| 21    | 1.7890     | 2.2571   | 0.7927       | 0.6922        | 0.7927        | 0.6918         |
| 22    | —          | —        | —            | —             | —             | —              |
| 23    | —          | —        | —            | —             | —             | —              |
| 24    | 1.7343     | 2.2337   | 0.7996       | 0.6983        | 0.7970        | 0.6983         |
| **25**| **1.7112** | **2.2282**| **0.8000 ★**| **0.6969**   | **0.7978**    | **0.6967**     |
| 26    | 1.6801     | 2.2290   | 0.7978       | 0.6977        | 0.7970        | 0.6985         |
| **27**| **1.6724** | **2.2301**| **0.7974** | **0.7018 ★** | **0.7978**    | **0.7004**     |
| 28    | 1.6617     | 2.2296   | 0.8002       | 0.7024        | 0.7974        | 0.7026         |
| **29**| **1.6242** | **2.2400**| **0.8007 ★**| **0.7034 ★**| **0.7976**    | **0.7030**     |

★ All-time best. Run in progress.

---

## Peak Performance (to epoch 21)

| Metric         | Value      | Epoch |
|----------------|------------|-------|
| Top1 Acc@0.5   | **80.07%** | 29 ★  |
| Top1 Acc@0.75  | **70.34%** | 29 ★  |
| Final Acc@0.5  | **79.78%** | 24    |
| Final Acc@0.75 | **70.30%** | 29    |
| Val Loss (min) | 2.2282     | 25    |

---

## Head-to-Head vs arch_51 (same epoch)

| Epoch | arch_51 Acc@0.5 | arch_52 Acc@0.5 | Δ@0.5 | arch_51 Acc@0.75 | arch_52 Acc@0.75 | Δ@0.75 |
|-------|----------------|-----------------|-------|-----------------|-----------------|--------|
| 12    | 77.90%         | 78.06%          | +0.16% | 65.34%         | 66.85%          | +1.51% |
| 14    | 78.33%         | 78.62%          | +0.29% | 66.65%         | 67.61%          | +0.96% |
| 15    | 78.15%         | 78.49%          | +0.34% | 66.73%         | 68.06%          | +1.33% |
| 17    | 78.29%         | 78.96%          | +0.67% | 67.28%         | 68.69%          | +1.41% |
| 18    | 78.49%         | 79.35%          | +0.86% | 67.26%         | 69.04%          | +1.78% |
| 19    | 78.51%         | 79.45%          | +0.94% | 67.59%         | 69.32%          | +1.73% |
| 20    | 78.59%         | 78.96%          | +0.37% | 67.61%         | 69.14%          | +1.53% |
| 21    | 79.00%         | 79.27%          | +0.27% | 68.26%         | 69.22%          | +0.96% |
| 24    | 78.90%         | **79.96%**      | +1.06% | 68.53%         | **69.83%**      | +1.30% |
| 25    | 79.19%         | **80.00%**      | +0.81% | 68.73%         | 69.69%          | +0.96% |
| 26    | 79.49%         | 79.78%          | +0.29% | 69.22%         | 69.77%          | +0.55% |
| 27    | 79.31%         | 79.74%          | +0.43% | 69.02%         | **70.18%**      | +1.16% |
| 28    | 79.49%         | **80.02%**      | +0.53% | 69.14%         | **70.24%**      | +1.10% |
| 29    | 79.37%         | **80.07%**      | +0.70% | 69.24%         | **70.34%**      | +1.10% |

arch_51 all-time best: **79.68% Acc@0.5 / 70.47% Acc@0.75**
arch_52 at epoch 29: **80.07% Acc@0.5 / 70.34% Acc@0.75** — Acc@0.5 ceiling already +0.39% above arch_51's all-time best. Acc@0.75 within 0.13% of arch_51's all-time best, with ~70 epochs remaining.

---

## λ_BG=1.0 Failure (ep1–29, killed)

| Epoch range | Behavior |
|-------------|----------|
| ep1–10      | Tracked arch_51 closely, no clear advantage |
| ep11+       | arch_51 diverged ahead; arch_52 (λ=1.0) fell behind on Acc@0.5 |
| ep26–29     | No advantage on either metric; run killed |

**Root cause:** 768 patches × λ_BG=1.0 with `.mean()` loss → 383:1 negative:positive weight ratio. Swamped score head discriminability. Effective negative weight ≈ 1.001 per step (vs 0.753 at 432 patches). Fix: λ_BG=0.75 restores the negative:positive balance closer to arch_51's 161:1.

---

## Training Configuration

```
IMG_W        = 448
IMG_H        = 336
BATCH_SIZE   = 20
NUM_EPOCHS   = 100
LR           = 1e-4 (constant, no scheduler)
weight_decay = 0.05
GRAD_CLIP    = 1.0
EMA_DECAY    = 0.9999

Loss weights:
  λ_L1=5.0  λ_mL1=2.0  λ_fCIoU=3.0  λ_CIoU=1.0
  λ_score=1.0  λ_bg=0.75  λ_cls=1.0  λ_inter=0.25
  cost_score=0.5

refcocog_full.py transform (train, 448×336):
  RandomHorizontalFlip()
  RandomSelect(
    RandomResize([(448, 336)]),
    Compose([RandomResize([(504,378),(560,420)]), RandomSizeCrop(300,448), RandomResize([(448,336)])])
  )
```

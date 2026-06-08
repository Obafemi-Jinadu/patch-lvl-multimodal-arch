# arch_43 — Training Results (RefCOCOg-umd)

**Architecture:** DINOv2 ViT-B/14 + CLIP ViT-B-16 · BidirectionalFusion (4L) · CrossAttentionDecoder (6L) · LoRA r=16 α=32  
**Changes vs arch_38:** CIoU · cost-matrix matching (cost_score=0.5) · deep supervision (λ_inter=0.25) · scale jitter · weight_decay=0.05 · balanced BCE patch cls  
**Key hyperparams:** LR=1e-4 → 3e-5 @ epoch 21 (gamma=0.3) · weight_decay=0.05 · scale jitter · λ_inter=0.25 · CIoU · cost_score=0.5  
**Trainable parameters:** 156,372,547

---

## Per-Epoch Results

| Epoch | LR     | Train Loss | Train CIoU | Val Loss | Val CIoU | Top1 Acc@0.5 | Top1 Acc@0.75 | Final Acc@0.5 | Final Acc@0.75 |
|-------|--------|------------|------------|----------|----------|--------------|---------------|---------------|----------------|
| 1     | 1e-4   | 4.2665     | 0.7422     | 3.3595   | 0.8328   | 0.6109       | 0.3380        | 0.6031        | 0.3591         |
| 2     | 1e-4   | 3.2559     | 0.8303     | 2.8343   | 0.8585   | 0.7079       | 0.4714        | 0.6965        | 0.4873         |
| 3     | 1e-4   | 2.8596     | 0.8517     | 2.6260   | 0.8706   | 0.7324       | 0.5312        | 0.7308        | 0.5394         |
| 4     | 1e-4   | 2.6459     | 0.8638     | 2.5367   | 0.8763   | 0.7459       | 0.5560        | 0.7418        | 0.5600         |
| 5     | 1e-4   | 2.4796     | 0.8716     | 2.4495   | 0.8808   | 0.7580       | 0.5778        | 0.7588        | 0.5848         |
| 6     | 1e-4   | 2.3528     | 0.8788     | 2.3935   | 0.8841   | 0.7670       | 0.6060        | 0.7661        | 0.6054         |
| 7     | 1e-4   | 2.2402     | 0.8850     | 2.3667   | 0.8871   | 0.7704       | 0.6146        | 0.7663        | 0.6142         |
| 8     | 1e-4   | 2.1397     | 0.8894     | 2.3415   | 0.8900   | 0.7690       | 0.6232        | 0.7710        | 0.6232         |
| 9     | 1e-4   | 2.0625     | 0.8937     | 2.3436   | 0.8914   | 0.7694       | 0.6297        | 0.7696        | 0.6252         |
| 10    | 1e-4   | 1.9850     | 0.8975     | 2.3327   | 0.8928   | 0.7735       | 0.6350        | 0.7702        | 0.6342         |
| 11    | 1e-4   | 1.9212     | 0.9005     | 2.3103   | 0.8944   | 0.7800       | 0.6479        | 0.7770        | 0.6434         |
| 12    | 1e-4   | 1.8733     | 0.9029     | 2.3208   | 0.8952   | 0.7759       | 0.6489        | 0.7753        | 0.6458         |
| 13    | 1e-4   | 1.8138     | 0.9055     | 2.3134   | 0.8962   | 0.7780       | 0.6520        | 0.7763        | 0.6509         |
| 14    | 1e-4   | 1.7712     | 0.9087     | 2.3210   | 0.8964   | 0.7790       | 0.6530        | 0.7774        | 0.6509         |
| 15    | 1e-4   | 1.7204     | 0.9099     | 2.3278   | 0.8968   | 0.7808       | 0.6569        | 0.7776        | 0.6526         |
| 16    | 1e-4   | 1.6967     | 0.9122     | 2.3192   | 0.8971   | 0.7788       | 0.6577        | 0.7806        | 0.6554         |
| 17    | 1e-4   | 1.6536     | 0.9132     | 2.3297   | 0.8973   | 0.7786       | 0.6585        | 0.7778        | 0.6562         |
| 18    | 1e-4   | 1.6283     | 0.9156     | 2.3199   | 0.8980   | 0.7810       | 0.6560        | 0.7798        | 0.6556         |
| 19    | 1e-4   | 1.5953     | 0.9171     | 2.3201   | 0.8982   | **0.7815**   | **0.6646**    | 0.7810        | 0.6595         |
| 20    | 1e-4   | 1.5585     | 0.9186     | 2.3314   | 0.8985   | 0.7812       | 0.6622        | **0.7815**    | 0.6622         |
| 21†   | 3e-5   | 1.3464     | 0.9314     | 2.3665   | 0.8988   | 0.7802       | 0.6634        | 0.7774        | 0.6607         |
| 22†   | 3e-5   | 1.2550     | 0.9354     | 2.4052   | 0.8983   | 0.7796       | 0.6622        | 0.7788        | 0.6630         |

† LR step drop (1e-4 → 3e-5, gamma=0.3) at epoch 21.

---

## Peak Performance

| Metric          | Value  | Epoch |
|-----------------|--------|-------|
| Top1  Acc@0.5   | 78.15% | 19    |
| Top1  Acc@0.75  | 66.46% | 19    |
| Final Acc@0.5   | 78.15% | 20    |
| Final Acc@0.75  | 66.30% | 22    |
| Val CIoU        | 0.8988 | 21    |

---

## Findings

**1. Fast convergence.**  
61.09% → 73.24% in 3 epochs, 76.70% by epoch 6. The combination of balanced BCE + CIoU + cost-matrix matching + scale jitter produces a steep early ramp-up with no cold-start instability.

**2. Overfitting well-controlled.**  
Val loss plateaus in the 2.31–2.33 band from epoch 8 onwards — no divergence. Train/val CIoU gap stabilises at ~0.020 (train 0.919 vs val 0.899 by epoch 20). Scale jitter + weight_decay=0.05 are doing their job.

**3. LR drop (gamma=0.3 → 3e-5) is stable but no longer a free boost.**  
Post-drop train CIoU jumps (0.919 → 0.935) but val acc dips slightly (78.15% → 77.96–78.02%). The model arrives at the drop already well-optimised; less slack to fill. Healthy behaviour — not underfitting at drop time. Contrast with gamma=0.1 (→ 1e-5) which causes post-drop val loss to climb monotonically.

**4. Acc@0.75 is strong.**  
66.46% at epoch 19 indicates the model produces tight, precise boxes — not just coarse overlaps. This is consistent with CIoU supervision penalising centre-distance and aspect-ratio errors.

**5. Final vs Top1 box are near-identical.**  
The weighted top-k aggregation (final_box) and the argmax box (top1) converge to nearly the same prediction by epoch 10+, suggesting the top patch is already dominant and the soft weighting adds minimal noise.

**6. Plateau visible from epoch 19.**  
Val loss stops improving meaningfully after epoch 8; acc improvement slows to <0.3%/epoch after epoch 16. The architecture approaches its ceiling under this configuration — motivating arch_45 (intermediate DINOv2 block-5 features) as the next structural lever.

---

## Comparison vs Prior Versions

| Version | Peak Acc@0.5 | Notes |
|---------|-------------|-------|
| arch_38 | ~77.7%      | Baseline, GIoU, no scale jitter |
| arch_43 | 78.15%      | CIoU + cost-matrix + scale jitter + balanced BCE cls · gamma=0.3 |
| SOTA (SimVIG) | ~85–87% | Multi-dataset, larger backbone |

---

## Loss Function

### Overview

The training objective is a multi-term dense loss applied over all `N` patch predictions per image. A cost-matrix matching step first identifies the single best-matching patch per sample; subsequent losses supervise both that matched patch and the final aggregated box prediction.

### Total Loss

```
L = λ_L1       · L_final_L1
  + λ_mL1      · L_matched_L1
  + λ_fCIoU    · L_final_CIoU
  + λ_CIoU     · L_matched_CIoU
  + λ_score    · L_score
  + λ_cls      · L_cls
  + λ_inter    · L_inter
```

**Hyperparameter values (arch_43):**

| Symbol        | Value | Role |
|---------------|-------|------|
| λ_L1          | 5.0   | Final box regression |
| λ_mL1         | 2.0   | Matched patch box regression |
| λ_fCIoU       | 3.0   | Final box IoU quality (heavier — this is what gets evaluated) |
| λ_CIoU        | 1.0   | Matched patch IoU quality |
| λ_score       | 1.0   | Objectness/confidence supervision |
| λ_bg          | 0.5   | Weight on background patches in score loss |
| λ_cls         | 1.0   | Patch-level classification |
| λ_inter       | 0.25  | Deep supervision over intermediate decoder layers |

---

### Step 1 — Cost-Matrix Matching

Before any loss is computed, the single best patch `j*` is selected per sample by minimising a matching cost over all `N` patches:

```
j* = argmin_j [ C_L1   · ||b_j - b_gt||_1
              + C_GIoU · (1 - GIoU(b_j, b_gt))
              + C_score · (-sigmoid(s_j))       ]
```

- `b_j` — predicted box (cx,cy,w,h) normalised, from patch j
- `b_gt` — ground-truth box (cx,cy,w,h) normalised
- `s_j` — predicted score (patch logit) for patch j
- C_L1=1.0, C_GIoU=1.0, C_score=0.5

The score term (`-sigmoid(s_j)`) means patches the model is already confident about are preferentially selected, reinforcing the scoring head. GIoU (not CIoU) is used in the cost matrix — cheap to compute and sufficient for matching; CIoU is reserved for the actual loss.

---

### Step 2 — Box Regression Losses

**L_final_L1** and **L_final_CIoU** supervise the final output box — a weighted aggregation of the top-5 scoring patches:

```
final_box = sum_k( softmax(s_topk)_k · b_topk_k )   k=1..5

L_final_L1   = mean |final_box - b_gt|
L_final_CIoU = 1 - CIoU(final_box, b_gt)
```

**L_matched_L1** and **L_matched_CIoU** supervise the cost-matrix matched patch directly:

```
L_matched_L1   = mean |b_j* - b_gt|
L_matched_CIoU = 1 - CIoU(b_j*, b_gt)
```

**CIoU formula:**

```
CIoU(B, B_gt) = IoU(B, B_gt)
              - ρ²(center_B, center_Bgt) / c²
              - α · v

v = (4/π²) · (arctan(w_gt/h_gt) - arctan(w/h))²
α = v / (1 - IoU + v)       [detached from graph]
c = diagonal of smallest enclosing box
```

CIoU improves on GIoU by additionally penalising centre-point distance (`ρ²/c²`) and aspect-ratio mismatch (`αv`), giving stronger gradient signal when boxes are offset or have wrong proportions.

---

### Step 3 — Score / Objectness Loss

Supervises `patch_logits` (shape B×N) so the model learns to assign high scores to high-quality predictions:

```
target_j* = GIoU(b_j*, b_gt).clamp(min=0)   [detached]
target_j  = 0  for all j ≠ j*

weight_j* = 2.0
weight_j  = λ_bg = 0.5  for j ≠ j*

L_score = mean_j( weight_j · BCE(s_j, target_j) )
```

Using the matched-box GIoU as the target (rather than hard 1) means the score head learns a continuous confidence calibrated to actual box quality.

---

### Step 4 — Patch Classification Loss (Balanced BCE)

Binary supervision: patches whose centre falls inside the GT box are positive, all others negative.

```
patch_target_j = 1  if centre(patch_j) ∈ GT box
               = 0  otherwise

L_pos = mean BCE(s_j, 1)  over positive patches
L_neg = mean BCE(s_j, 0)  over negative patches

L_cls = L_pos + L_neg
```

Balanced separately (not weighted by count) so the ~5–10% positive patches receive equal gradient weight to the ~90–95% negative patches. This is the term focal loss replaced in arch_44 — arch_43 keeps balanced BCE, which proved more stable at this class imbalance ratio.

---

### Step 5 — Deep Supervision (Intermediate Decoder Boxes)

Each of the 6 CrossAttentionDecoder layers produces an intermediate box prediction. For every intermediate layer `l`:

```
inter_box_l = intermediate_bbox_heads[l](query_l)[j*]   (matched patch only)

L_inter_l = L1(inter_box_l, b_gt) + (1 - CIoU(inter_box_l, b_gt))

L_inter = mean over l=0..5
```

Supervising intermediate layers forces the decoder to produce progressively better boxes at every layer rather than relying solely on the final layer. The λ_inter=0.25 weight keeps this from overwhelming the main box losses.

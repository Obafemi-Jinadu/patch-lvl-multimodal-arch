import math
from dataclasses import dataclass
from typing import Dict, Tuple, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from peft import get_peft_model, LoraConfig
import sys
sys.path.insert(0, "/media/obafemi/My Passport/underwater/UOT100_footage/UVOT400")

from refcocog_full import refer, build_samples, RefCOCOgDataset, refcoco_collate_fn

import os
from torch.utils.data import Dataset, DataLoader

# =========================================================
# Box utilities
# =========================================================
def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    return torch.stack([cx, cy, w, h], dim=-1)

def xywh_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x + 0.5 * w, y + 0.5 * h, w, h], dim=-1)

def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x, y, x + w, y + h], dim=-1)

def cxcywh_norm_to_xyxy_abs(boxes_norm: torch.Tensor, image_h: int, image_w: int) -> torch.Tensor:
    scale = torch.tensor([image_w, image_h, image_w, image_h], dtype=boxes_norm.dtype, device=boxes_norm.device)
    return cxcywh_to_xyxy(boxes_norm * scale)

def make_patch_targets_from_centers(
    patch_centers_norm: torch.Tensor,  # (B, N, 2)
    gt_cxcywh_norm: torch.Tensor,      # (B, 4)
) -> torch.Tensor:
    cx, cy, w, h = gt_cxcywh_norm.unbind(-1)
    x1 = (cx - w / 2).unsqueeze(1)
    y1 = (cy - h / 2).unsqueeze(1)
    x2 = (cx + w / 2).unsqueeze(1)
    y2 = (cy + h / 2).unsqueeze(1)
    px = patch_centers_norm[..., 0]
    py = patch_centers_norm[..., 1]
    return ((px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)).float()

def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """GIoU for (B, 4) xyxy boxes. Returns (B,)."""
    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])
    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    a1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(0)
    a2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(0)
    union = a1 + a2 - inter + 1e-7
    iou = inter / union
    xc1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    yc1 = torch.min(boxes1[:, 1], boxes2[:, 1])
    xc2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    yc2 = torch.max(boxes1[:, 3], boxes2[:, 3])
    area_c = (xc2 - xc1).clamp(0) * (yc2 - yc1).clamp(0) + 1e-7
    return iou - (area_c - union) / area_c

def complete_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """CIoU for (B, 4) xyxy boxes. Returns (B,)."""
    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])
    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    a1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(0)
    a2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(0)
    union = a1 + a2 - inter + 1e-7
    iou = inter / union
    cx1 = (boxes1[:, 0] + boxes1[:, 2]) / 2
    cy1 = (boxes1[:, 1] + boxes1[:, 3]) / 2
    cx2 = (boxes2[:, 0] + boxes2[:, 2]) / 2
    cy2 = (boxes2[:, 1] + boxes2[:, 3]) / 2
    rho2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    xc1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    yc1 = torch.min(boxes1[:, 1], boxes2[:, 1])
    xc2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    yc2 = torch.max(boxes1[:, 3], boxes2[:, 3])
    c2 = (xc2 - xc1) ** 2 + (yc2 - yc1) ** 2 + 1e-7
    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=1e-7)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp(min=1e-7)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=1e-7)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp(min=1e-7)
    v = (4 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
    return iou - rho2 / c2 - alpha * v


# =========================================================
# Patch coordinate helpers
# =========================================================
@dataclass
class PatchGridConfig:
    image_h: int
    image_w: int
    patch_size: int

    @property
    def grid_h(self) -> int:
        return self.image_h // self.patch_size

    @property
    def grid_w(self) -> int:
        return self.image_w // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w


def make_patch_coords(config: PatchGridConfig, device: torch.device) -> torch.Tensor:
    rows = torch.arange(config.grid_h, device=device, dtype=torch.float32)
    cols = torch.arange(config.grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    cx = (xx + 0.5) * config.patch_size / config.image_w
    cy = (yy + 0.5) * config.patch_size / config.image_h
    w = torch.full_like(cx, config.patch_size / config.image_w)
    h = torch.full_like(cy, config.patch_size / config.image_h)
    return torch.stack([cx, cy, w, h], dim=-1).view(-1, 4)


# =========================================================
# BidirectionalFusion — all gates init to 0, pure identity at init
# =========================================================
class BidirectionalFusion(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.img_self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.txt_self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.img_self_norm = nn.LayerNorm(dim)
        self.txt_self_norm = nn.LayerNorm(dim)
        self.i2t_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.i2t_norm = nn.LayerNorm(dim)
        self.t2i_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.t2i_norm = nn.LayerNorm(dim)
        self.img_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.txt_ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.img_ffn_norm = nn.LayerNorm(dim)
        self.txt_ffn_norm = nn.LayerNorm(dim)
        self.img_sa_gate   = nn.Parameter(torch.tensor(0.0))
        self.txt_sa_gate   = nn.Parameter(torch.tensor(0.0))
        self.img_gate      = nn.Parameter(torch.tensor(0.0))
        self.txt_gate      = nn.Parameter(torch.tensor(0.0))
        self.img_ffn_scale = nn.Parameter(torch.tensor(0.0))
        self.txt_ffn_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        img_feats: torch.Tensor,
        txt_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_sa, _ = self.img_self_attn(img_feats, img_feats, img_feats, need_weights=False)
        img_feats = self.img_self_norm(img_feats + torch.tanh(self.img_sa_gate) * img_sa)
        txt_sa, _ = self.txt_self_attn(txt_feats, txt_feats, txt_feats, need_weights=False)
        txt_feats = self.txt_self_norm(txt_feats + torch.tanh(self.txt_sa_gate) * txt_sa)
        i2t_out, _ = self.i2t_attn(img_feats, txt_feats, txt_feats, need_weights=False)
        img_feats = self.i2t_norm(img_feats + torch.tanh(self.img_gate) * i2t_out)
        img_feats = self.img_ffn_norm(img_feats + self.img_ffn_scale * self.img_ffn(img_feats))
        t2i_out, _ = self.t2i_attn(txt_feats, img_feats, img_feats, need_weights=False)
        txt_feats = self.t2i_norm(txt_feats + torch.tanh(self.txt_gate) * t2i_out)
        txt_feats = self.txt_ffn_norm(txt_feats + self.txt_ffn_scale * self.txt_ffn(txt_feats))
        return img_feats, txt_feats


# =========================================================
# CrossAttentionDecoderBlock — text_mem_scale init to 0
# =========================================================
class CrossAttentionDecoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm0 = nn.LayerNorm(dim)
        self.visual_cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.text_cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.text_mem_scale = nn.Parameter(torch.tensor(0.0))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        visual_memory: torch.Tensor,
        text_memory: torch.Tensor,
        need_weights: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sa_out, _ = self.self_attn(query, query, query, need_weights=False)
        query = self.norm0(query + sa_out)
        vis_out, attn_weights = self.visual_cross_attn(
            query, visual_memory, visual_memory,
            need_weights=need_weights, average_attn_weights=True,
        )
        query = self.norm1(query + vis_out)
        txt_out, _ = self.text_cross_attn(query, text_memory, text_memory, need_weights=False)
        query = self.norm2(query + self.text_mem_scale * txt_out)
        query = self.norm3(query + self.ffn(query))
        return query, attn_weights


# =========================================================
# Text2BBox
# =========================================================
class Text2BBox(nn.Module):
    def __init__(
        self,
        img_w: int,
        img_h: int,
        decoder_dim: int = 768,
        num_heads: int = 8,
        num_decoder_layers: int = 6,
        num_fusion_layers: int = 4,
        dropout: float = 0.1,
        freeze_text_encoder: bool = True,
        freeze_vision_encoder: bool = True,
        vision_model_name: str = "dinov2_vitb14",
        text_model_name: str = "ViT-B-16",
        return_intermediate_boxes: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
    ):
        super().__init__()
        self.img_w = img_w
        self.img_h = img_h
        self.decoder_dim = decoder_dim
        self.num_decoder_layers = num_decoder_layers
        self.return_intermediate_boxes = return_intermediate_boxes

        # Text encoder
        self.text_encoder, self.preprocess_train, self.preprocess_val = (
            open_clip.create_model_and_transforms(text_model_name, pretrained="openai")
        )
        self.tokenizer = open_clip.get_tokenizer(text_model_name)
        self.text_dim = self.text_encoder.text_projection.shape[1]

        if freeze_text_encoder:
            self.text_encoder.eval()
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        # Vision encoder
        self.vision_encoder = torch.hub.load("facebookresearch/dinov2", vision_model_name)

        if freeze_vision_encoder:
            self.vision_encoder.eval()
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        # LoRA — configurable r/alpha
        vision_lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
        )
        text_lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["attn.in_proj", "attn.out_proj", "mlp.c_fc", "mlp.c_proj"],
        )
        self.text_encoder.transformer = get_peft_model(self.text_encoder.transformer, text_lora_config)
        self.vision_encoder = get_peft_model(self.vision_encoder, vision_lora_config)

        self.oringal_pos_emb = self.vision_encoder.base_model.model.pos_embed
        self.patch_size = self.vision_encoder.base_model.model.patch_size
        self.vision_dim = self.vision_encoder.base_model.model.embed_dim

        # Projections
        self.text_proj = nn.Linear(self.text_dim, decoder_dim)
        nn.init.xavier_uniform_(self.text_proj.weight)  # non-square 512→768, eye_ would silently break
        nn.init.zeros_(self.text_proj.bias)

        self.vision_proj = nn.Linear(self.vision_dim, decoder_dim)
        if self.vision_dim == decoder_dim:
            nn.init.eye_(self.vision_proj.weight)   # square 768→768: start as identity
        else:
            nn.init.xavier_uniform_(self.vision_proj.weight)
        nn.init.zeros_(self.vision_proj.bias)

        self.gate_proj = nn.Sequential(nn.Linear(decoder_dim * 2, decoder_dim), nn.Sigmoid())
        nn.init.zeros_(self.gate_proj[0].weight)
        nn.init.zeros_(self.gate_proj[0].bias)

        self.coord_proj = nn.Sequential(nn.Linear(4, decoder_dim), nn.GELU())

        # Bidirectional fusion
        self.feature_enhancer = nn.ModuleList([
            BidirectionalFusion(dim=decoder_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_fusion_layers)
        ])

        # Learnable scales
        self.pos_scale = nn.Parameter(torch.tensor(0.0))
        self.coord_scale = nn.Parameter(torch.tensor(1.0))
        self.query_residual_scale = nn.Parameter(torch.ones(num_decoder_layers))

        # Decoder
        self.decoder_blocks = nn.ModuleList([
            CrossAttentionDecoderBlock(dim=decoder_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])

        # Heads
        self.score_head = nn.Linear(decoder_dim, 1)
        self.bbox_head = nn.Sequential(
            nn.Linear(decoder_dim, decoder_dim),
            nn.GELU(),
            nn.Linear(decoder_dim, 4),
        )

        if self.return_intermediate_boxes:
            self.intermediate_bbox_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(decoder_dim, decoder_dim),
                    nn.GELU(),
                    nn.Linear(decoder_dim, 4),
                )
                for _ in range(num_decoder_layers)
            ])
        else:
            self.intermediate_bbox_heads = None

    @staticmethod
    def _ensure_text_list(x_text):
        if isinstance(x_text, str):
            return [x_text]
        if isinstance(x_text, (list, tuple)):
            if not all(isinstance(t, str) for t in x_text):
                raise TypeError("All text prompts must be strings.")
            return list(x_text)
        raise TypeError("x_text must be a string or list/tuple of strings.")

    def get_text_features(self, x_text, device):
        prompts = self._ensure_text_list(x_text)
        tokens = self.tokenizer(prompts).to(device)
        lora_active = any(p.requires_grad for p in self.text_encoder.parameters())
        with torch.set_grad_enabled(lora_active):
            return self.text_encoder.encode_text(tokens)

    def get_text_features_word_level(self, x_text, device):
        prompts = self._ensure_text_list(x_text)
        tokens = self.tokenizer(prompts).to(device)
        lora_active = any(p.requires_grad for p in self.text_encoder.transformer.parameters())
        with torch.set_grad_enabled(lora_active):
            x = self.text_encoder.token_embedding(tokens)
            x = x + self.text_encoder.positional_embedding
            x = self.text_encoder.transformer(x)
            x = self.text_encoder.ln_final(x)
        return x, tokens

    def _make_coords(self, image_h: int, image_w: int, device: torch.device) -> torch.Tensor:
        config = PatchGridConfig(image_h=image_h, image_w=image_w, patch_size=self.patch_size)
        return make_patch_coords(config, device=device)

    def _get_interpolated_pos_embed(self, image_w: int, image_h: int):
        # Use actual input W, H from tensor — not stored self.img_w/h — so grid matches patch layout
        pos_embed = self.vision_encoder.base_model.model.interpolate_pos_encoding(
            self.oringal_pos_emb, image_w, image_h
        )
        return pos_embed[:, 0:1, :], pos_embed[:, 1:, :]

    def forward(
        self,
        x_img: torch.Tensor,
        x_text: Union[str, List[str], Tuple[str, ...]],
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = x_img.shape
        device = x_img.device
        prompts = self._ensure_text_list(x_text)

        # Vision features
        vision_out = self.vision_encoder.base_model.model.forward_features(x_img)
        patch_feats = self.vision_proj(vision_out["x_norm_patchtokens"])           # (B, N, D)
        cls_feats   = self.vision_proj(vision_out["x_norm_clstoken"].unsqueeze(1)) # (B, 1, D)

        # Text features
        text_feats   = self.get_text_features(prompts, device=device)             # (B, Dt)
        text_tokens, _ = self.get_text_features_word_level(prompts, device)       # (B, 77, Dt)

        # Positional embeddings — always read W, H from the actual tensor
        cls_pos, patch_pos = self._get_interpolated_pos_embed(image_w=W, image_h=H)
        cls_pos   = self.vision_proj(cls_pos)    # (1, 1, D)
        patch_pos = self.vision_proj(patch_pos)  # (1, N, D)

        # Project text
        text_query_matching = self.text_proj(text_feats)      # (B, D)
        word_text_proj      = self.text_proj(text_tokens)     # (B, 77, D)

        # Bidirectional fusion
        text_seq  = torch.cat([text_query_matching.unsqueeze(1), word_text_proj], dim=1)  # (B, 78, D)
        img_seq   = torch.cat([cls_feats, patch_feats], dim=1)                            # (B, N+1, D)

        for enhancer in self.feature_enhancer:
            img_seq, text_seq = enhancer(img_seq, text_seq)

        cls_feats_enhanced   = img_seq[:, 0:1, :]   # (B, 1, D)
        patch_feats_enhanced = img_seq[:, 1:, :]    # (B, N, D)
        cls_text_enhanced    = text_seq[:, 0:1, :]  # (B, 1, D)
        text_memory          = text_seq[:, 1:, :]   # (B, 77, D)

        # Coordinate features
        coord = self._make_coords(H, W, device=device).unsqueeze(0).expand(B, -1, -1)  # (B, N, 4)
        coord_feat = self.coord_proj(coord)                                              # (B, N, D)

        # Gated query init: interpolate between patch features and text
        cls_text_expanded = cls_text_enhanced.expand(-1, patch_feats_enhanced.shape[1], -1)
        gate   = self.gate_proj(torch.cat([patch_feats_enhanced, cls_text_expanded], dim=-1))
        query0 = gate * patch_feats_enhanced + (1 - gate) * cls_text_expanded
        query  = query0

        # Memory
        patch_memory = patch_feats_enhanced + self.pos_scale * patch_pos + self.coord_scale * coord_feat
        cls_memory   = cls_feats_enhanced   + self.pos_scale * cls_pos
        memory = torch.cat([cls_memory, patch_memory], dim=1)  # (B, N+1, D)

        # Stacked decoder — gentle query residual keeps decoder from drifting off text
        intermediate_boxes = []
        for layer_idx, block in enumerate(self.decoder_blocks):
            query, _ = block(query, memory, text_memory, need_weights=False)
            query = query + 0.1 * self.query_residual_scale[layer_idx] * query0

            if self.return_intermediate_boxes and self.intermediate_bbox_heads is not None:
                box_i = self.intermediate_bbox_heads[layer_idx](query).sigmoid()  # (B, N, 4)
                intermediate_boxes.append(box_i)

        # Final predictions — clean v17 score head: element-wise product then sum
        patch_logits     = self.score_head(query * cls_text_expanded).sum(dim=-1)  # (B, N)
        patch_boxes_norm = self.bbox_head(query).sigmoid()                          # (B, N, 4)

        topk = 5
        topk_vals, topk_idx = torch.topk(patch_logits, k=topk, dim=1)
        topk_boxes = patch_boxes_norm.gather(1, topk_idx.unsqueeze(-1).expand(-1, -1, 4))
        weights = torch.softmax(topk_vals, dim=1)
        final_box_norm = (weights.unsqueeze(-1) * topk_boxes).sum(dim=1)
        final_box_top1 = topk_boxes[:, 0, :]

        return {
            "patch_logits":       patch_logits,
            "patch_boxes_norm":   patch_boxes_norm,
            "final_box_norm":     final_box_norm,
            "final_box_top1":     final_box_top1,
            "topk_idx":           topk_idx,
            "topk_vals":          topk_vals,
            "text_feats_proj":    text_query_matching,
            "query_feats":        query,
            "intermediate_boxes": intermediate_boxes,
        }


# =========================================================
# Loss helpers
# =========================================================
def balanced_patch_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask
    pos_loss = bce[pos_mask].mean() if pos_mask.any() else logits.new_tensor(0.0)
    neg_loss = bce[neg_mask].mean() if neg_mask.any() else logits.new_tensor(0.0)
    return pos_loss + neg_loss


# =========================================================
# Main loss — cost-matrix matching + CIoU + deep supervision
# Hyperparams vs arch_38:
#   cost_score:      0.1 → 0.5   (score now a real matching factor)
#   lambda_giou:     2.0 → 1.0   (matched/intermediate box)
#   lambda_final_giou: 2.0 → 3.0 (final box gets heavier supervision)
#   lambda_l1 split: was 5.0 for both → 5.0 final / 2.0 matched
#   lambda_bg:       0.25 → 0.5  (stronger negative suppression)
#   lambda_align:    removed      (noisy contrastive was hurting)
#   GIoU → CIoU for all supervised box losses
# =========================================================
def dense_single_box_loss(
    outputs: Dict[str, torch.Tensor],
    gt_boxes_cxcywh_norm: torch.Tensor,  # (B, 4)
    patch_coords_norm: torch.Tensor,     # (B, N, 4)
    image_h: int,
    image_w: int,
    lambda_l1: float = 5.0,          # final box L1
    lambda_matched_l1: float = 2.0,  # matched box L1
    lambda_giou: float = 1.0,        # matched box CIoU loss
    lambda_final_giou: float = 3.0,  # final box CIoU loss — heavier, this is what we eval
    lambda_score: float = 1.0,
    lambda_bg: float = 0.5,
    lambda_cls: float = 1.0,
    lambda_inter: float = 0.5,       # deep supervision over intermediate decoder boxes
    cost_l1: float = 1.0,
    cost_giou: float = 1.0,
    cost_score: float = 0.5,         # score is now a real matching signal
) -> Tuple[torch.Tensor, Dict[str, float]]:

    patch_logits       = outputs["patch_logits"]         # (B, N)
    patch_boxes_norm   = outputs["patch_boxes_norm"]     # (B, N, 4)
    intermediate_boxes = outputs.get("intermediate_boxes", [])

    B, N = patch_logits.shape
    device = patch_logits.device

    scale = torch.tensor(
        [image_w, image_h, image_w, image_h],
        device=device, dtype=gt_boxes_cxcywh_norm.dtype,
    )

    # Patch targets for cls loss
    patch_centers_norm = patch_coords_norm[..., :2]
    patch_targets = make_patch_targets_from_centers(patch_centers_norm, gt_boxes_cxcywh_norm)  # (B, N)

    # ---- Cost-matrix matching (uses GIoU — cheap, good enough for matching) ----
    gt_expand     = gt_boxes_cxcywh_norm.unsqueeze(1).expand(-1, N, -1)
    l1_cost       = torch.abs(patch_boxes_norm - gt_expand).sum(dim=-1)
    pred_xyxy_all = cxcywh_to_xyxy(patch_boxes_norm * scale.view(1, 1, 4))
    gt_xyxy_all   = cxcywh_to_xyxy(gt_expand        * scale.view(1, 1, 4))
    giou_flat     = generalized_box_iou(pred_xyxy_all.reshape(-1, 4), gt_xyxy_all.reshape(-1, 4))
    if giou_flat.ndim == 2:
        giou_flat = giou_flat.diag()
    giou_cost  = (1.0 - giou_flat).reshape(B, N)
    score_cost = -torch.sigmoid(patch_logits)
    total_cost = cost_l1 * l1_cost + cost_giou * giou_cost + cost_score * score_cost

    matched_idx = total_cost.argmin(dim=1)   # (B,)
    batch_idx   = torch.arange(B, device=device)

    matched_boxes  = patch_boxes_norm[batch_idx, matched_idx]   # (B, 4)
    matched_logits = patch_logits[batch_idx, matched_idx]       # (B,)

    # ---- Single shared GT xyxy for all subsequent losses ----
    gt_xyxy_single = cxcywh_to_xyxy(gt_boxes_cxcywh_norm * scale)  # (B, 4)

    # ---- Final box losses (CIoU) ----
    pred_final_norm = outputs["final_box_norm"]
    pred_final_xyxy = cxcywh_to_xyxy(pred_final_norm * scale)
    loss_final_l1   = F.l1_loss(pred_final_norm, gt_boxes_cxcywh_norm, reduction="mean")
    final_ciou = complete_iou(pred_final_xyxy, gt_xyxy_single)
    if final_ciou.ndim == 2:
        final_ciou = final_ciou.diag()
    loss_final_ciou = (1.0 - final_ciou).mean()

    # ---- Matched box losses (CIoU) ----
    matched_xyxy    = cxcywh_to_xyxy(matched_boxes * scale)
    loss_matched_l1 = F.l1_loss(matched_boxes, gt_boxes_cxcywh_norm, reduction="mean")
    matched_ciou    = complete_iou(matched_xyxy, gt_xyxy_single)
    if matched_ciou.ndim == 2:
        matched_ciou = matched_ciou.diag()
    loss_matched_ciou = (1.0 - matched_ciou).mean()

    # ---- Top-1 GIoU for logging ----
    top1_idx   = patch_logits.argmax(dim=1)
    top1_boxes = patch_boxes_norm[batch_idx, top1_idx]
    top1_xyxy  = cxcywh_to_xyxy(top1_boxes * scale)
    top1_giou  = generalized_box_iou(top1_xyxy, gt_xyxy_single)
    if top1_giou.ndim == 2:
        top1_giou = top1_giou.diag()
    mean_top1_giou = top1_giou.mean()

    # ---- Score / objectness loss ----
    # Target = GIoU of matched box (stays in [0,1] after clamp — natural confidence target)
    matched_giou_for_target = generalized_box_iou(matched_xyxy.detach(), gt_xyxy_single)
    if matched_giou_for_target.ndim == 2:
        matched_giou_for_target = matched_giou_for_target.diag()
    target_logits = torch.zeros_like(patch_logits)
    target_logits[batch_idx, matched_idx] = matched_giou_for_target.clamp(min=0)

    weights = torch.full_like(patch_logits, fill_value=lambda_bg)
    weights[batch_idx, matched_idx] = 2.0
    loss_score = (
        F.binary_cross_entropy_with_logits(patch_logits, target_logits, reduction="none") * weights
    ).mean()

    # ---- Patch classification loss ----
    loss_cls = balanced_patch_bce_loss(patch_logits, patch_targets)

    # ---- Deep supervision on intermediate decoder boxes ----
    loss_inter = torch.tensor(0.0, device=device)
    if len(intermediate_boxes) > 0:
        layer_losses = []
        for boxes_i in intermediate_boxes:
            inter_box      = boxes_i[batch_idx, matched_idx]                         # (B, 4)
            inter_l1       = F.l1_loss(inter_box, gt_boxes_cxcywh_norm, reduction="mean")
            inter_xyxy     = cxcywh_to_xyxy(inter_box * scale)
            inter_ciou_val = complete_iou(inter_xyxy, gt_xyxy_single)
            if inter_ciou_val.ndim == 2:
                inter_ciou_val = inter_ciou_val.diag()
            layer_losses.append(inter_l1 + (1.0 - inter_ciou_val).mean())
        loss_inter = torch.stack(layer_losses).mean()

    # ---- Total ----
    total = (
        lambda_l1          * loss_final_l1
        + lambda_matched_l1 * loss_matched_l1
        + lambda_final_giou * loss_final_ciou
        + lambda_giou       * loss_matched_ciou
        + lambda_score      * loss_score
        + lambda_cls        * loss_cls
        + lambda_inter      * loss_inter
    )

    stats = {
        "loss_total":         float(total.detach()),
        "loss_l1":            float(loss_matched_l1.detach()),
        "loss_final_l1":      float(loss_final_l1.detach()),
        "loss_giou":          float(loss_matched_ciou.detach()),
        "loss_final_giou":    float(loss_final_ciou.detach()),
        "loss_score":         float(loss_score.detach()),
        "loss_cls":           float(loss_cls.detach()),
        "loss_inter":         float(loss_inter.detach()),
        "mean_ciou":          float(matched_ciou.detach().mean()),
        "mean_giou_top1":     float(mean_top1_giou.detach()),
        "matched_idx_mean":   float(matched_idx.float().mean()),
        "matched_logit_mean": float(matched_logits.detach().mean()),
    }

    return total, stats

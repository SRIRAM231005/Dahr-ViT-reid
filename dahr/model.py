"""DAHR-ViT: a Vision Transformer for person re-identification with a head-routing module."""

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def interpolate_pos_embed(pos_embed, target_h=16, target_w=8):
    """Resize a square ViT positional embedding to a (target_h x target_w) patch grid."""
    cls_token, patch_pos = pos_embed[:, :1], pos_embed[:, 1:]
    _, n, d = patch_pos.shape
    side = int(math.isqrt(n))
    patch_pos = patch_pos.reshape(1, side, side, d).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(target_h, target_w), mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, target_h * target_w, d)
    return torch.cat([cls_token, patch_pos], dim=1)


class AdaptiveHeadRouter(nn.Module):
    """Small MLP that predicts a per-sample anti-occlusion weight alpha_ao in (0, 1)
    for each of `num_heads` head-aligned channel groups of the CLS feature.

    The last layer is zero-initialised with bias log(3), so every sample starts at
    alpha_ao = 0.75 (the static 9:3 anti-occlusion : general split of HEFormer) and
    training learns deviations from it.
    """

    def __init__(self, dim, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.router = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, num_heads),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.router[-2].weight)
        nn.init.constant_(self.router[-2].bias, math.log(3.0))

    def forward(self, cls_feat):
        alpha_ao = self.router(cls_feat)   # [B, H]
        alpha_gr = 1.0 - alpha_ao          # [B, H]
        return alpha_ao, alpha_gr


class DAHR_ViT(nn.Module):
    """ViT backbone + head router + BNNeck classifier.

    The CLS feature f (dim D) is split into H groups of D/H channels. The router predicts
    alpha_ao per group; the retrieval embedding is concat(f_gr, f_ao) with
    f_ao = alpha_ao * f and f_gr = (1 - alpha_ao) * f, so the routing weights affect the
    ID loss, the triplet loss and the test-time embedding.
    """

    def __init__(self, num_classes, backbone_name="vit_base_patch16_224", pretrained=True, num_heads=12,
                 img_size=(256, 128)):
        super().__init__()
        self.num_heads = num_heads

        vit = timm.create_model(backbone_name, pretrained=pretrained, img_size=224)
        self.dim = vit.embed_dim
        assert self.dim % num_heads == 0, "embedding dim must be divisible by num_heads"
        self.head_dim = self.dim // num_heads
        self.emb_dim = 2 * self.dim  # [f_gr | f_ao]

        self.patch_embed = vit.patch_embed
        self.patch_embed.strict_img_size = False
        self.patch_embed.img_size = tuple(img_size)
        self.cls_token = vit.cls_token
        self.blocks = vit.blocks
        self.norm = vit.norm

        patch = self.patch_embed.patch_size
        patch = patch[0] if isinstance(patch, (tuple, list)) else patch
        grid_h, grid_w = img_size[0] // patch, img_size[1] // patch
        self.pos_embed = nn.Parameter(interpolate_pos_embed(vit.pos_embed.data, grid_h, grid_w))

        self.head_router = AdaptiveHeadRouter(dim=self.dim, num_heads=num_heads)

        self.bnneck = nn.BatchNorm1d(self.emb_dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.emb_dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def extract_tokens(self, x):
        b = x.shape[0]
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x_tokens = torch.cat((cls_tokens, tokens), dim=1) + self.pos_embed
        for blk in self.blocks:
            x_tokens = blk(x_tokens)
        return self.norm(x_tokens)

    def route_heads(self, feat, alpha):
        """feat: [B, D], alpha: [B, H] -> [B, D] with each channel group scaled by its weight."""
        b, d = feat.shape
        feat_heads = feat.view(b, self.num_heads, self.head_dim)
        return (feat_heads * alpha.unsqueeze(-1)).view(b, d)

    def embed(self, feat):
        alpha_ao, alpha_gr = self.head_router(feat)
        f_ao = self.route_heads(feat, alpha_ao)
        f_gr = self.route_heads(feat, alpha_gr)
        emb = torch.cat([f_gr, f_ao], dim=1)   # [B, 2D]
        return emb, f_ao, alpha_ao

    def forward(self, x_ori, x_occ=None):
        feat_ori = self.extract_tokens(x_ori)[:, 0]
        emb_ori, f_ori_ao, alpha_ao_ori = self.embed(feat_ori)
        logits = self.classifier(self.bnneck(emb_ori))

        out = {
            "emb_ori": emb_ori,
            "logits_ori": logits,
            "f_ori_ao": f_ori_ao,
            "alpha_ao_ori": alpha_ao_ori,
        }
        if x_occ is not None:
            feat_occ = self.extract_tokens(x_occ)[:, 0]
            _, f_occ_ao, alpha_ao_occ = self.embed(feat_occ)
            out.update({"f_occ_ao": f_occ_ao, "alpha_ao_occ": alpha_ao_occ})
        return out

    @torch.no_grad()
    def extract_features(self, x):
        """Test-time embedding: returns (BNNeck feature, alpha_ao)."""
        feat = self.extract_tokens(x)[:, 0]
        emb, _, alpha_ao = self.embed(feat)
        return self.bnneck(emb), alpha_ao

# ---------------------------
# Loss helpers (L1 + Perceptual + KL with safe fallback)
# ---------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def make_edge_mask(H, W, r_y=0.25, r_x=0.18, power=2.0):
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H),
        torch.linspace(-1, 1, W),
        indexing="ij"
    )
    d = (yy / r_y) ** 2 + (xx / r_x) ** 2
    mask = torch.clamp(d, 0.0, 1.0)
    mask = mask ** power
    return mask


class PerceptualLoss(nn.Module):
    """
    VGG16-based perceptual loss. If VGG weights cannot be loaded (no internet),
    set `enabled=False` and it will contribute 0.
    """
    def __init__(self, enabled: bool = True, device: Optional[torch.device] = None):
        super().__init__()
        self.enabled = enabled
        self.device = device
        if not enabled:
            self.blocks = None
            return

        try:
            from torchvision import models
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features.eval()
            for p in vgg.parameters():
                p.requires_grad = False
            # take three early blocks (good for texture)
            self.b1 = nn.Sequential(*[vgg[i] for i in range(4)])   # relu1_2
            self.b2 = nn.Sequential(*[vgg[i] for i in range(4,9)]) # relu2_2
            self.b3 = nn.Sequential(*[vgg[i] for i in range(9,16)])# relu3_3
            self.to(device)
        except Exception as e:
            print(f"[PerceptualLoss] Falling back to disabled mode due to: {e}")
            self.enabled = False

    def _prep(self, t):
        # input in [-1,1] -> [0,1] -> Imagenet norm
        t = (t + 1) / 2
        mean = t.new_tensor([0.485,0.456,0.406])[None,:,None,None]
        std  = t.new_tensor([0.229,0.224,0.225])[None,:,None,None]
        return (t - mean)/std

    def forward(self, x, y):
        # inputs are in [-1,1]; convert to Imagenet-normalized
        x = self._prep(x)
        y = self._prep(y)

        # Chain features through the blocks
        x1 = self.b1(x);  y1 = self.b1(y)   # relu1_2 outputs (C=64, H=64, W=64)
        x2 = self.b2(x1); y2 = self.b2(y1)  # relu2_2 outputs (C=128, H=32, W=32)
        x3 = self.b3(x2); y3 = self.b3(y2)  # relu3_3 outputs (C=256, H=16, W=16)

        # L1 distance at multiple feature levels
        loss = (F.l1_loss(x1, y1, reduction='sum') / x1.numel() +
        F.l1_loss(x2, y2, reduction='sum') / x2.numel() +
        F.l1_loss(x3, y3, reduction='sum') / x3.numel())
        return loss

import torch
import torch.nn.functional as F

def vae_loss(
    recon, x, mu, logvar,
    perc_fn=None,
    clip_model=None, 
    text_features=None, 
    pca_matrix=None,
    w_l1=1.0, 
    w_perc=0.15, 
    w_clip=1.0, 
    beta=1.0
):
    """
    recon         - reconstructed image tensor [B, 3, 224, 224], range [-1, 1]
    x             - input image tensor [B, 3, 256, 256], range [-1, 1]
    mu, logvar    - VAE latent mean and logvar
    perc_fn       - perceptual loss function
    clip_model    - CLIP model
    text_features - text embedding [B, D]
    """
    total_loss = 0.0
    losses = {}

    # 1. Center-crop input to match recon size
    x_crop=x[:, :, 16:240, 16:240]
    recon=recon[:, :, 16:240, 16:240]
    # L1 reconstruction loss (with optional edge mask weighting)
    if x is not None:
        mask = make_edge_mask(x_crop.shape[-2], x_crop.shape[-1],0.7, 0.45, 1.5).to(x.device)  # [H,W]
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        weight = 1.0 + 2.0 * mask  # edges weighted
        l1_loss = (F.l1_loss(recon, x_crop, reduction="none") * weight).mean()
        losses['l1'] = l1_loss.item()
        total_loss += w_l1 * l1_loss

    # 2. Perceptual Loss
    if perc_fn is not None and x is not None:
        perc_loss = perc_fn(recon, x_crop)
        losses['perceptual'] = perc_loss.item()
        total_loss += w_perc * perc_loss

    # 3. KL Divergence Loss
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_per_dim = kl_per_dim.mean(dim=0)
    free_bits = 0.05
    kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    kl_loss = kl_per_dim.sum()
    losses['kl'] = kl_loss.item()
    total_loss += beta * kl_loss

    # 4. CLIP similarity loss
    if clip_model is not None and text_features is not None:
        img_clip = (recon + 1) / 2
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_clip.device).view(1,3,1,1)
        std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_clip.device).view(1,3,1,1)
        img_clip = (img_clip - mean) / std

        img_features = clip_model.encode_image(img_clip)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = text_features.to(dtype=img_features.dtype)

        logits_per_image = img_features @ text_features.t() * 14.3
        logits_per_text = logits_per_image.t()
        batch_size = img_features.shape[0]
        labels = torch.arange(batch_size, device=img_features.device)

        loss_img = F.cross_entropy(logits_per_image, labels)
        loss_text = F.cross_entropy(logits_per_text, labels)
        clip_loss = (loss_img + loss_text) / 2

        losses['clip'] = clip_loss.item()
        total_loss += w_clip * clip_loss

    return total_loss, losses

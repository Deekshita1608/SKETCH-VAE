from loss import PerceptualLoss, vae_loss
import torch
from torch import optim, nn
from torchvision.utils import save_image
import os
from joblib import load
import matplotlib.pyplot as plt
from vae_class import VAE224
from preprocessing import (
    init_text_models,
    load_image_text_pairs,
    compute_clip_embeddings,
    build_tensors_from_pairs,
    save_tensors,
    make_edge_mask,
)
import torch.nn as nn
import clip
from torch.utils.data import DataLoader, TensorDataset

class PatchDiscriminator(nn.Module):
    def __init__(self, img_channels=3, base_ch=64, n_layers=3):
        super().__init__()
        layers = []
        layers += [
            nn.Conv2d(img_channels, base_ch, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.Conv2d(base_ch * nf_mult_prev, base_ch * nf_mult, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base_ch * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(base_ch * nf_mult_prev, base_ch * nf_mult, 4, 1, 1, bias=False),
            nn.BatchNorm2d(base_ch * nf_mult),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        layers += [
            nn.Conv2d(base_ch * nf_mult, 1, 4, 1, 1)  # Patch predictions
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # (B,1,H',W')
    
def get_loss_weights(epoch, total_epochs):
    progress = epoch / total_epochs

    # Default
    w_l1, w_perc, w_clip, beta = 1.0, 0.30, 0.0, 0.0

    warmup_end = 0.2       # First 20%: recon only
    kl_start   = 0.25      # Start KL later to avoid early collapse
    clip_start = 0.7       # Start CLIP a bit later
    ramp_end   = 0.9       # By 70% training, full weights

    if progress <= warmup_end:  
        # Stage 1: Recon only
        w_l1, w_perc, w_clip, beta = 1.0, 0.30, 0.0, 0.0

    elif progress <= ramp_end:  
        # Stage 2: Gradual KL + CLIP ramp-up
        frac = (progress - warmup_end) / (ramp_end - warmup_end)

        # Pixel loss decays but not too aggressively
        w_l1   = 1.0 - 0.15 * frac        # 1.0 → 0.4
        w_perc = 0.30                     # keep perceptual strong

        # CLIP ramps later and slower
        if progress >= clip_start:
            clip_frac = (progress - clip_start) / (ramp_end - clip_start)
            w_clip = 0.035*clip_frac   # 0.05 → 0.3
        else:
            w_clip = 0.0

        # KL ramps in later than CLIP
        if progress >= kl_start:
            kl_frac = (progress - kl_start) / (ramp_end - kl_start)
            beta = 0.5*kl_frac    # 0 → 0.5
        else:
            beta = 0.0

    else:  
        # Stage 3: Final balance
        w_l1, w_perc, w_clip, beta = 1.0, 0.30, 0.035, 0.5

    return dict(w_l1=w_l1, w_perc=w_perc, w_clip=w_clip, beta=beta)


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# -------------------------
# Models & Config
# -------------------------
latent_dim = 768
cond_dim = 512           # size of text embedding from CLIP
num_epochs = 20
log_interval = 100
warmup_epochs = 50       # KL warm-up
sample_every = 1
os.makedirs("samples", exist_ok=True)

# Prepare data: load pairs, compute embeddings, build tensors and dataloader
init_text_models(device_override=device)
pairs, captions = load_image_text_pairs(limit=4000, verbose=True)
all_caption_embeddings = compute_clip_embeddings(captions)

# Build tensors (images_tensor, embeddings_tensor)
images_tensor, embeddings_tensor = build_tensors_from_pairs(pairs, all_caption_embeddings, batch_size=32)
# Optionally save preprocessed tensors
save_tensors("dataset_224_4k.pt", images_tensor, embeddings_tensor)

# Create DataLoader used by the training loop
batch_size = 32
dataset = TensorDataset(images_tensor, embeddings_tensor)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# --- VAE ---
model = VAE224(latent_dim, cond_dim).to(device)
optimizer = optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.02)

# ------------------------------
# PatchGAN Discriminator
# ------------------------------
D = PatchDiscriminator().to(device)
optim_D = optim.Adam(D.parameters(), lr=5e-5, betas=(0.5, 0.999))

# ------------------------------
# Loss Functions
# ------------------------------
perc_fn = PerceptualLoss(enabled=True, device=device)
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()
for p in clip_model.parameters():
    p.requires_grad = False

bce_loss = nn.BCEWithLogitsLoss()


# ------------------------------
# Edge Mask (focus GAN on hair)
# ------------------------------
H, W = 256, 256
edge_mask = make_edge_mask(H, W, r_y=0.7, r_x=0.45, power=1.5).to(device)
edge_mask = edge_mask.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

# -------------------------
# Training Loop
# -------------------------
for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    weights = get_loss_weights(epoch, num_epochs)

    for batch_idx, batch in enumerate(dataloader):
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            images, text_or_cond = batch
        else:
            raise ValueError("Dataloader must return (images, text_descriptions)")

        images = images.to(device)

        # --- Conditioning with CLIP ---
        with torch.no_grad():
            if isinstance(text_or_cond, torch.Tensor) and cond_dim > 0:
                cond = text_or_cond.to(device)
                text_features = cond / cond.norm(dim=-1, keepdim=True)
            else:
                text_tokens = clip.tokenize(text_or_cond, truncate=True).to(device)
                text_features = clip_model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                cond = text_features if cond_dim > 0 else None

        # ---------------------------
        # Train VAE (Generator)
        # ---------------------------
        optimizer.zero_grad(set_to_none=True)
        recon, mu, logvar, _ = model(images, cond=cond)

        # VAE loss
        loss, all_losses = vae_loss(
            recon, images, mu, logvar,
            perc_fn=perc_fn,
            clip_model=clip_model,
            text_features=text_features,
            w_l1=weights['w_l1'],
            w_perc=weights['w_perc'],
            w_clip=weights['w_clip'],
            beta=weights['beta']
        )

        # --- GAN Loss (Generator) ---
        pred_fake = D(recon)
        mask_resized = nn.functional.interpolate(edge_mask, size=pred_fake.shape[-2:], mode="bilinear")
        g_loss = bce_loss(pred_fake * mask_resized, torch.ones_like(pred_fake) * mask_resized)
        loss = loss + 0.01 * g_loss   # weighted GAN loss

        loss.backward()
        optimizer.step()

        # ---------------------------
        # Train Discriminator
        # ---------------------------
        optim_D.zero_grad(set_to_none=True)

        pred_real = D(images.detach())
        pred_fake = D(recon.detach())

        mask_resized = nn.functional.interpolate(edge_mask, size=pred_real.shape[-2:], mode="bilinear")

        loss_real = bce_loss(pred_real * mask_resized, torch.ones_like(pred_real) * mask_resized)
        loss_fake = bce_loss(pred_fake * mask_resized, torch.zeros_like(pred_fake) * mask_resized)

        d_loss = 0.5 * (loss_real + loss_fake)
        d_loss.backward()
        optim_D.step()

        total_loss += loss.item()
        if batch_idx % log_interval == 0:
            print(f"Epoch {epoch:02d} | Batch {batch_idx:04d} | "
                  f"Loss: {loss.item():.4f} | G Loss: {g_loss.item():.4f} | D Loss: {d_loss.item():.4f}")
            print(all_losses)

    avg = total_loss / max(1, len(dataloader))
    print(f">>> Epoch {epoch:02d} complete. Avg Loss: {avg:.4f}")

    # --- Sample and save ---
    if (epoch + 1) % sample_every == 0:
        model.eval()
        with torch.no_grad():
            model.eval()
            z = torch.randn(16, latent_dim, device=device) * 0.7
            cond_sample = None
            if cond_dim > 0:
                cond_sample = text_features[:16]
                if cond_sample.size(0) < 16:
                    cond_sample = cond_sample.repeat((16 // cond_sample.size(0) + 1), 1)[:16]
            samples = model.sample(z=z, cond=cond_sample)
            path = f"samples/epoch_{epoch+1:03d}.png"
            save_image((samples + 1) / 2.0, path, nrow=4)
            print(f"Saved {path}")
torch.save(model, "vae_model_retrained.pt")
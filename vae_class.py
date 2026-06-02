import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

# ---------------------------
# Multi-Head Self-Attention for feature maps
# ---------------------------
class MHSelfAttention(nn.Module):
    """Multi-head self-attention for CNN feature maps.
    Input: x [B, C, H, W]
    Output: same shape, with residual connection.
    """
    def __init__(self, in_ch: int, num_heads: int = 4):
        super().__init__()
        assert in_ch % num_heads == 0, "in_ch must be divisible by num_heads"
        self.in_ch = in_ch
        self.num_heads = num_heads
        self.d_head = in_ch // num_heads
        # project to QKV and out with 1x1 convs
        self.qkv = nn.Conv2d(in_ch, in_ch * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1)
        self.scale = self.d_head ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv(x)  # [B, 3*C, H, W]
        qkv = qkv.view(B, 3, self.num_heads, self.d_head, H * W)
        q, k, v = qkv[:,0], qkv[:,1], qkv[:,2]  # each: [B, heads, d_head, HW]

        # transpose to [B, heads, HW, d_head] for matmul
        q = q.permute(0,1,3,2)  # [B, heads, HW, d_head]
        k = k.permute(0,1,3,2)
        v = v.permute(0,1,3,2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, heads, HW, HW]
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)  # [B, heads, HW, d_head]
        out = out.permute(0,1,3,2).contiguous()  # [B, heads, d_head, HW]
        out = out.view(B, C, H, W)

        out = self.proj(out)
        return out + x


# ---------------------------
# Simple ResUp block
# ---------------------------
class ResUp(nn.Module):
    """A light residual upsampling block to add a bit more decoder capacity."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 4, 2, 1)
        self.body = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        s = self.up(x)
        return self.body(s) + s


# ---------------------------
# Encoder (no skips exposed)
# ---------------------------
class ConvEncoder(nn.Module):
    """Simple encoder that produces a bottleneck and applies MHSA at bottleneck."""
    def __init__(self, latent_dim: int, cond_dim: int = 0, base_ch: int = 64, attn_heads: int = 4):
        super().__init__()
        C = base_ch
        # Downsample 256->128->64->32->16->8
        self.backbone = nn.Sequential(
            nn.Conv2d(3, C, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),       # 256 -> 128
            nn.Conv2d(C, C*2, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),    # 128 -> 64
            nn.Conv2d(C*2, C*4, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),  # 64 -> 32
            nn.Conv2d(C*4, C*8, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),  # 32 -> 16
            nn.Conv2d(C*8, C*8, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),  # 16 -> 8
        )
        self.attn = MHSelfAttention(C*8, num_heads=attn_heads)
        self.flat_dim = C*8*8*8  # 8x8 spatial size
        self.fc_mu     = nn.Linear(self.flat_dim + cond_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim + cond_dim, latent_dim)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
        h = self.backbone(x)
        h = self.attn(h)
        h = h.view(h.size(0), -1)
        if cond is not None:
            h = torch.cat([h, cond], dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

# ---------------------------
# Decoder WITHOUT skips (keeps MHSA)
# ---------------------------
class ConvDecoder(nn.Module):
    """Decoder for VAE224; expects latent from 8x8 bottleneck, outputs 224x224"""
    def __init__(self, latent_dim: int, cond_dim: int = 0, base_ch: int = 64, use_resup: bool = True, attn_heads: int = 4):
        super().__init__()
        C = base_ch
        in_dim = latent_dim + cond_dim
        self.use_resup = use_resup

        # FC layer to map latent → 8x8 feature map
        self.fc = nn.Linear(in_dim, C*8*8*8)

        # Upsampling stages
        self.up1 = ResUp(C*8, C*8) if use_resup else nn.Sequential(
            nn.ConvTranspose2d(C*8, C*8, 4,2,1), nn.ReLU(inplace=True)
        )  # 8 -> 16
        self.attn16 = MHSelfAttention(C*8, num_heads=attn_heads)

        self.up2 = ResUp(C*8, C*4) if use_resup else nn.Sequential(
            nn.ConvTranspose2d(C*8, C*4, 4,2,1), nn.ReLU(inplace=True)
        )  # 16 -> 32
        self.attn32 = MHSelfAttention(C*4, num_heads=attn_heads)

        self.up3 = ResUp(C*4, C*2) if use_resup else nn.Sequential(
            nn.ConvTranspose2d(C*4, C*2, 4,2,1), nn.ReLU(inplace=True)
        )  # 32 -> 64

        self.up4 = ResUp(C*2, C) if use_resup else nn.Sequential(
            nn.ConvTranspose2d(C*2, C, 4,2,1), nn.ReLU(inplace=True)
        )  # 64 -> 112

        # final layer: 112 -> 224
        self.out_conv = nn.Sequential(
            nn.ConvTranspose2d(C, 3, 4,2,1),
            nn.Tanh()
        )

    def forward(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None):
        # concatenate conditional vector if provided
        if cond is not None:
            z = torch.cat([z, cond], dim=1)

        h = self.fc(z).view(z.size(0), -1, 8, 8)  # latent → 8x8 feature map

        h = self.up1(h)  # 8 -> 16
        h = self.attn16(h)

        h = self.up2(h)  # 16 -> 32
        h = self.attn32(h)

        h = self.up3(h)  # 32 -> 64
        h = self.up4(h)  # 64 -> 112

        out = self.out_conv(h)  # 112 -> 224
        return out
# ---------------------------
# VAE (no skips) with MHSA retained
# ---------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class VAE224(nn.Module):
    def __init__(self, latent_dim: int = 128, cond_dim: int = 0, use_resup: bool = True, base_ch: int = 64, attn_heads: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim

        # Encoder: 256x256 -> 8x8 bottleneck
        self.encoder = ConvEncoder(latent_dim, cond_dim, base_ch=base_ch, attn_heads=attn_heads)

        # Decoder: latent 8x8 -> 224x224
        self.decoder = ConvDecoder(latent_dim, cond_dim, base_ch=base_ch, use_resup=use_resup, attn_heads=attn_heads)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, cond)

    def decode(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.decoder(z, cond)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None, use_custom_z: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [B,3,256,256]
        Returns:
            recon: [B,3,224,224]
            mu, logvar, z
        """
        if use_custom_z is not None:
            z = use_custom_z
            mu = torch.zeros(z.size(0), self.latent_dim, device=z.device)
            logvar = torch.zeros_like(mu)
            recon = self.decode(z, cond)
            return recon, mu, logvar, z

        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond)

        return recon, mu, logvar, z

    @torch.no_grad()
    def sample(self, n: int = 16, cond: Optional[torch.Tensor] = None, z: Optional[torch.Tensor] = None, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        if z is None:
            z = torch.randn(n, self.latent_dim, device=device)
        if cond is not None and cond.size(0) != z.size(0):
            raise ValueError("cond batch size must match z batch size")
        return self.decode(z, cond)
# ---------------------------
# quick shape sanity check
# ---------------------------
if __name__ == '__main__':
    m = VAE224(latent_dim=128, cond_dim=0)
    x = torch.randn(2,3,256,256)
    recon, mu, logvar, z = m(x)
    print('recon', recon.shape, 'mu', mu.shape, 'z', z.shape)

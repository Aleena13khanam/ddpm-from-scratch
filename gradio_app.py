#!/usr/bin/env python3
"""
gradio_app.py  ─  DDPM Interactive Demo
AI4009 Generative AI | Assignment 4 | Roll: 21F9269

Usage (on Kaggle):
    !cp /kaggle/input/your-upload/gradio_app.py /kaggle/working/
    !python /kaggle/working/gradio_app.py
"""

import os, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid
from PIL import Image
import gradio as gr

# ─────────────────────────────────────────────────────────────
# Model definitions  (mirrors the training notebook exactly)
# ─────────────────────────────────────────────────────────────
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half  = self.dim // 2
        freqs = math.log(10_000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=t.device) * -freqs)
        emb   = t.float()[:, None] * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, groups=8):
        super().__init__()
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.block1 = nn.Sequential(
            nn.GroupNorm(groups, in_ch), nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.block2 = nn.Sequential(
            nn.GroupNorm(groups, out_ch), nn.SiLU(), nn.Dropout(0.1),
            nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip   = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, t_emb):
        h = self.block1(x)
        h = h + self.t_proj(t_emb)[:, :, None, None]
        return self.block2(h) + self.skip(x)

class AttnBlock(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm  = nn.GroupNorm(8, ch)
        self.qkv   = nn.Conv2d(ch, ch * 3, 1)
        self.proj  = nn.Conv2d(ch, ch, 1)
        self.heads = heads
        self.scale = (ch // heads) ** -0.5
    def forward(self, x):
        B, C, H, W = x.shape
        h   = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv.unbind(1)
        attn = torch.einsum("bhcn,bhcm->bhnm", q, k) * self.scale
        out  = torch.einsum("bhnm,bhcm->bhcn", attn.softmax(-1), v)
        return x + self.proj(out.reshape(B, C, H, W))

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, use_attn=False):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, t_dim)
        self.res2 = ResBlock(out_ch, out_ch, t_dim)
        self.attn = AttnBlock(out_ch) if use_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
    def forward(self, x, t):
        x = self.res1(x, t); x = self.res2(x, t); x = self.attn(x)
        return self.down(x), x

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, t_dim, use_attn=False):
        super().__init__()
        self.up   = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                   nn.Conv2d(in_ch, in_ch, 3, padding=1))
        self.res1 = ResBlock(in_ch + skip_ch, out_ch, t_dim)
        self.res2 = ResBlock(out_ch, out_ch, t_dim)
        self.attn = AttnBlock(out_ch) if use_attn else nn.Identity()
    def forward(self, x, skip, t):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.attn(self.res2(self.res1(x, t), t))

class UNet(nn.Module):
    def __init__(self, img_ch=3, base=64, t_dim=256):
        super().__init__()
        ch = base
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(ch), nn.Linear(ch, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.init_conv = nn.Conv2d(img_ch, ch, 3, padding=1)
        self.down1 = DownBlock(ch,   ch,   t_dim)
        self.down2 = DownBlock(ch,   ch*2, t_dim)
        self.down3 = DownBlock(ch*2, ch*4, t_dim, use_attn=True)
        self.mid1  = ResBlock(ch*4, ch*4, t_dim)
        self.mid_a = AttnBlock(ch*4)
        self.mid2  = ResBlock(ch*4, ch*4, t_dim)
        self.up3   = UpBlock(ch*4, ch*4, ch*2, t_dim, use_attn=True)
        self.up2   = UpBlock(ch*2, ch*2, ch,   t_dim)
        self.up1   = UpBlock(ch,   ch,   ch,   t_dim)
        self.out   = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, img_ch, 1))
    def forward(self, x, t):
        te = self.time_mlp(t)
        x  = self.init_conv(x)
        x, s1 = self.down1(x, te)
        x, s2 = self.down2(x, te)
        x, s3 = self.down3(x, te)
        x = self.mid2(self.mid_a(self.mid1(x, te)), te)
        x = self.up3(x, s3, te)
        x = self.up2(x, s2, te)
        x = self.up1(x, s1, te)
        return self.out(x)

# ─────────────────────────────────────────────────────────────
# Scheduler
# ─────────────────────────────────────────────────────────────
class DDPMScheduler:
    def __init__(self, T=500, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T; self.device = device
        b  = torch.linspace(beta_start, beta_end, T, device=device)
        a  = 1.0 - b
        ab = torch.cumprod(a, dim=0)
        ap = F.pad(ab[:-1], (1, 0), value=1.0)
        self.betas = b; self.alphas = a
        self.alphas_cumprod = ab
        self.sqrt_ab        = ab.sqrt()
        self.sqrt_one_m_ab  = (1.0 - ab).sqrt()
        self.sqrt_recip_a   = (1.0 / a).sqrt()
        self.post_var       = b * (1.0 - ap) / (1.0 - ab)
    def add_noise(self, x0, t, noise=None):
        if noise is None: noise = torch.randn_like(x0)
        s  = self.sqrt_ab[t].view(-1,1,1,1)
        sm = self.sqrt_one_m_ab[t].view(-1,1,1,1)
        return s*x0 + sm*noise, noise
    @torch.no_grad()
    def step(self, xt, np_, t):
        b  = self.betas[t].view(-1,1,1,1)
        sm = self.sqrt_one_m_ab[t].view(-1,1,1,1)
        ra = self.sqrt_recip_a[t].view(-1,1,1,1)
        mu = ra * (xt - b/sm * np_)
        if t[0].item() == 0: return mu
        return mu + self.post_var[t].view(-1,1,1,1).sqrt() * torch.randn_like(xt)

# ─────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────
CKPT_PATH = "/kaggle/working/checkpoints/ddpm_best.pth"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

model     = None
scheduler = None

def load_model():
    global model, scheduler
    if not os.path.exists(CKPT_PATH):
        return f"Checkpoint not found at {CKPT_PATH}. Run training first."
    ckpt      = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg_saved = ckpt.get("config", {})
    T         = cfg_saved.get("T", 500)
    base      = cfg_saved.get("BASE_CHANNELS", 64)
    t_dim     = cfg_saved.get("TIME_EMB_DIM", 256)
    ch        = cfg_saved.get("CHANNELS", 3)
    model     = UNet(img_ch=ch, base=base, t_dim=t_dim)
    model.load_state_dict(ckpt["model_state"])
    model     = model.to(DEVICE).eval()
    scheduler = DDPMScheduler(T=T, device=DEVICE)
    return (f"Model loaded from epoch {ckpt['epoch']+1}  |  "
            f"loss={ckpt['loss']:.5f}  |  device={DEVICE}")

# ─────────────────────────────────────────────────────────────
# Generation function
# ─────────────────────────────────────────────────────────────
def denorm_np(t):
    return ((t.clamp(-1,1)+1)/2).permute(1,2,0).clamp(0,1).cpu().numpy()

@torch.no_grad()
def generate(n_images, seed, show_steps):
    if model is None:
        return None, None, "⚠️ Model not loaded. Click 'Load Model' first."

    torch.manual_seed(int(seed))
    n      = int(n_images)
    img_sz = 128
    ch     = 3

    x          = torch.randn(n, ch, img_sz, img_sz, device=DEVICE)
    step_imgs  = []
    T          = scheduler.T
    collect_at = set(np.linspace(T-1, 0, min(int(show_steps), T), dtype=int).tolist())

    for t_val in reversed(range(T)):
        t_b        = torch.full((n,), t_val, device=DEVICE, dtype=torch.long)
        pred_noise = model(x, t_b)
        x          = scheduler.step(x, pred_noise, t_b)
        if t_val in collect_at:
            step_imgs.append(x[0].cpu().clone())

    # ── final grid ──────────────────────────────────────────────────────────
    grid = make_grid(
        torch.stack([((i.clamp(-1,1)+1)/2) for i in x.cpu()]),
        nrow=min(n, 4), padding=2
    )
    final_pil = Image.fromarray(
        (grid.permute(1,2,0).numpy()*255).astype(np.uint8))

    # ── steps strip ─────────────────────────────────────────────────────────
    if step_imgs:
        strip = make_grid(
            torch.stack([((i.clamp(-1,1)+1)/2) for i in step_imgs]),
            nrow=len(step_imgs), padding=2
        )
        strip_pil = Image.fromarray(
            (strip.permute(1,2,0).numpy()*255).astype(np.uint8))
    else:
        strip_pil = None

    return final_pil, strip_pil, f"Generated {n} image(s) from pure noise."


# ─────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(title="DDPM Image Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎨 DDPM Image Generator
        ### AI4009 Generative AI — Assignment 4 | Roll: 21F9269
        Generate high-resolution images from **pure Gaussian noise**
        using a trained Denoising Diffusion Probabilistic Model.
        """)

        with gr.Row():
            load_btn    = gr.Button("🔄 Load Model", variant="primary")
            status_box  = gr.Textbox(label="Status", interactive=False,
                                     value="Click 'Load Model' to begin.")

        load_btn.click(fn=load_model, outputs=status_box)

        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1):
                n_slider   = gr.Slider(1, 8,  value=4,  step=1,
                                       label="Number of images to generate")
                seed_num   = gr.Number(value=42, label="Random seed",
                                       precision=0)
                steps_sl   = gr.Slider(5, 20, value=10, step=1,
                                       label="Intermediate denoising steps to display")
                gen_btn    = gr.Button("✨ Generate!", variant="primary",
                                       size="lg")

            with gr.Column(scale=2):
                out_final  = gr.Image(label="Generated Images", type="pil")
                out_steps  = gr.Image(label="Denoising Process (Noise → Image)",
                                      type="pil")
                out_status = gr.Textbox(label="Info", interactive=False)

        gen_btn.click(
            fn=generate,
            inputs=[n_slider, seed_num, steps_sl],
            outputs=[out_final, out_steps, out_status],
        )

        gr.Markdown("""
        ---
        **How it works:**
        1. Start from pure Gaussian noise  
        2. The U-Net predicts the noise at each timestep  
        3. Noise is iteratively removed over T reverse steps  
        4. A coherent image emerges at t = 0  
        """)

    return demo


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CKPT_PATH}")
    auto_status = load_model()
    print(auto_status)
    demo = build_ui()
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)

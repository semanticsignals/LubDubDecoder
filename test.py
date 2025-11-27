import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 1D UNet backbone for diffusion ---
class UNet1D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=64, depth=4):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.bottleneck = nn.Sequential(
            nn.Conv1d(base_channels * 2 ** (depth - 1), base_channels * 2 ** depth, 3, padding=1),
            nn.BatchNorm1d(base_channels * 2 ** depth),
            nn.ReLU()
        )
        ch = in_channels
        # Encoder
        for i in range(depth):
            self.encoders.append(
                nn.Sequential(
                    nn.Conv1d(ch, base_channels * 2 ** i, 4, 2, 1),
                    nn.BatchNorm1d(base_channels * 2 ** i),
                    nn.ReLU()
                )
            )
            ch = base_channels * 2 ** i
        # Decoder
        for i in reversed(range(depth)):
            self.decoders.append(
                nn.Sequential(
                    nn.ConvTranspose1d(ch, base_channels * 2 ** i, 4, 2, 1),
                    nn.BatchNorm1d(base_channels * 2 ** i),
                    nn.ReLU()
                )
            )
            ch = base_channels * 2 ** i
        self.final = nn.Conv1d(ch, out_channels, 1)

    def forward(self, x, t_emb):
        skips = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
        h = self.bottleneck(h)
        for dec, skip in zip(self.decoders, reversed(skips)):
            h = dec(h)
            h = h + skip
        h = self.final(h)
        return h

# --- Sinusoidal timestep embedding ---
def get_timestep_embedding(timesteps, embedding_dim):
    # [N] -> [N, embedding_dim]
    half_dim = embedding_dim // 2
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -(np.log(10000) / half_dim))
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb

# --- DDIM 1D Diffusion Model ---
class DDIM1D(nn.Module):
    def __init__(self, signal_length, in_channels=1, out_channels=1, base_channels=64, depth=4, timesteps=1000):
        super().__init__()
        self.signal_length = signal_length
        self.timesteps = timesteps
        self.unet = UNet1D(in_channels, out_channels, base_channels, depth)
        self.embedding_dim = base_channels
        self.time_embed = nn.Linear(self.embedding_dim, self.embedding_dim)
        # Beta schedule
        betas = torch.linspace(1e-4, 0.02, timesteps)
        self.register_buffer('betas', betas)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)

    def forward(self, x, t):
        # x: [B, C, L], t: [B]
        t_emb = get_timestep_embedding(t, self.embedding_dim)
        t_emb = self.time_embed(t_emb)
        t_emb = t_emb.unsqueeze(-1).expand(-1, -1, x.size(-1))
        x_in = x + t_emb
        return self.unet(x_in, t_emb)

    def q_sample(self, x_start, t, noise=None):
        # Add noise to x_start at timestep t
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self.alphas_cumprod[t].sqrt().view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = (1 - self.alphas_cumprod[t]).sqrt().view(-1, 1, 1)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_sample(self, x, t, eta=0.0):
        # DDIM sampling step
        # x: [B, C, L], t: [B]
        eps_pred = self.forward(x, t)
        alpha = self.alphas_cumprod[t].view(-1, 1, 1)
        alpha_prev = self.alphas_cumprod[(t-1).clamp(min=0)].view(-1, 1, 1)
        sigma = eta * ((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)).sqrt()
        x_pred = (x - (1 - alpha).sqrt() * eps_pred) / alpha.sqrt()
        noise = torch.randn_like(x) if eta > 0 else 0
        x_prev = alpha_prev.sqrt() * x_pred + (1 - alpha_prev).sqrt() * eps_pred + sigma * noise
        return x_prev

    def sample(self, batch_size, device, eta=0.0):
        # Generate samples from pure noise
        x = torch.randn(batch_size, 1, self.signal_length, device=device)
        for t in reversed(range(self.timesteps)):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_tensor, eta)
        return x

# Example usage:
# model = DDIM1D(signal_length=400)
# x = torch.randn(8, 1, 400)
# t = torch.randint(0, 1000, (8,))
# out = model(x, t)
# sample = model.sample(batch_size=8, device='cuda')

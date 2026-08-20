from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def default_region_assignment(num_channels: int, num_regions: int = 5) -> torch.Tensor:
    """Contiguous fallback assignment. Replace with dataset-specific 10–20 mapping."""
    R = torch.zeros(num_channels, num_regions)
    chunks = torch.tensor_split(torch.arange(num_channels), num_regions)
    for g, idx in enumerate(chunks):
        R[idx, g] = 1.0
    return R


def fft_bandpass(x: torch.Tensor, fs: int, low: float, high: float) -> torch.Tensor:
    """
    Differentiable FFT-domain ideal band-pass.
    x: [B, C, T]
    """
    n = x.size(-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs).to(x.device)
    Xf = torch.fft.rfft(x, dim=-1)
    mask = ((freqs >= low) & (freqs < high)).to(Xf.dtype)
    return torch.fft.irfft(Xf * mask, n=n, dim=-1)


class NeuralEvidenceTokenizer(nn.Module):
    """
    Paper-inspired region × band × time tokenizer:
      z_{g,b,tau} = phi_theta(R_g^T X_{b,tau})
    """
    def __init__(
        self,
        num_channels: int,
        sampling_rate: int,
        bands,
        num_regions: int = 5,
        token_dim: int = 128,
        transformer_hidden: int = 256,
        transformer_layers: int = 4,
        transformer_heads: int = 8,
        transformer_ff: int = 512,
        dropout: float = 0.2,
        window_samples: int | None = None,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.sampling_rate = sampling_rate
        self.bands = [tuple(map(float, b)) for b in bands]
        self.num_bands = len(self.bands)
        self.num_regions = num_regions
        self.token_dim = token_dim
        self.hidden = transformer_hidden
        self.window_samples = window_samples or max(16, sampling_rate // 2)

        R = default_region_assignment(num_channels, num_regions)
        self.register_buffer("R", R, persistent=False)

        self.local_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.to_token = nn.Linear(32, token_dim)
        self.to_hidden = nn.Linear(token_dim, transformer_hidden)

        self.region_emb = nn.Embedding(num_regions, transformer_hidden)
        self.band_emb = nn.Embedding(self.num_bands, transformer_hidden)
        self.time_emb = nn.Embedding(256, transformer_hidden)

        layer = nn.TransformerEncoderLayer(
            d_model=transformer_hidden,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.norm = nn.LayerNorm(transformer_hidden)

    def forward(self, x: torch.Tensor):
        # x: [B,C,T]
        B, C, T = x.shape
        assert C == self.num_channels

        band_signals = [fft_bandpass(x, self.sampling_rate, lo, hi) for lo, hi in self.bands]
        band_signals = torch.stack(band_signals, dim=1)  # [B, bands, C, T]

        # Region mean: [B,bands,regions,T]
        denom = self.R.sum(0).clamp_min(1.0)
        regional = torch.einsum("bkct,cg->bkgt", band_signals, self.R) / denom[None, None, :, None]

        W = self.window_samples
        n_win = max(1, T // W)
        usable = n_win * W
        regional = regional[..., :usable]
        regional = regional.view(B, self.num_bands, self.num_regions, n_win, W)

        flat = regional.reshape(-1, 1, W)
        local = self.local_encoder(flat).squeeze(-1)
        tokens = self.to_token(local)
        tokens = tokens.view(B, self.num_bands, self.num_regions, n_win, self.token_dim)

        h = self.to_hidden(tokens)

        band_ids = torch.arange(self.num_bands, device=x.device).view(1, self.num_bands, 1, 1)
        region_ids = torch.arange(self.num_regions, device=x.device).view(1, 1, self.num_regions, 1)
        time_ids = torch.arange(n_win, device=x.device).view(1, 1, 1, n_win)

        h = h + self.band_emb(band_ids) + self.region_emb(region_ids) + self.time_emb(time_ids)
        h = h.view(B, self.num_bands * self.num_regions * n_win, self.hidden)
        h = self.norm(self.transformer(h))

        meta = {
            "num_bands": self.num_bands,
            "num_regions": self.num_regions,
            "num_windows": n_win,
        }
        return h, meta

    def region_summaries(self, h: torch.Tensor, meta: dict) -> torch.Tensor:
        """
        Returns [B, regions, hidden], averaged over bands and time windows.
        """
        B = h.size(0)
        nb = meta["num_bands"]
        nr = meta["num_regions"]
        nw = meta["num_windows"]
        z = h.view(B, nb, nr, nw, self.hidden)
        return z.mean(dim=(1, 3))

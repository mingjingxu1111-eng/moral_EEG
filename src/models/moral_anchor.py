from __future__ import annotations
import torch
import torch.nn as nn


class MoralAnchorGate(nn.Module):
    """
    EEG-conditioned moral semantic gate:
       m_tilde = sigmoid(W_m [h_cls ; m]) * m
    """
    def __init__(self, neural_dim: int, moral_dim: int = 6, dropout: float = 0.15):
        super().__init__()
        self.moral_dim = moral_dim
        self.anchor_dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(neural_dim + moral_dim, moral_dim)

    def forward(self, neural_summary: torch.Tensor, moral_anchor: torch.Tensor):
        m = self.anchor_dropout(moral_anchor)
        gate = torch.sigmoid(self.gate(torch.cat([neural_summary, m], dim=-1)))
        return gate * m, gate


class OfflineAnchorSchema:
    keys = ["harm", "intent", "agency", "norm", "target", "conflict"]

    @classmethod
    def vectorize(cls, record: dict) -> torch.Tensor:
        vals = [float(record[k]) for k in cls.keys]
        return torch.tensor(vals, dtype=torch.float32).clamp(0.0, 1.0)

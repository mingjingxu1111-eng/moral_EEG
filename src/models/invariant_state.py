from __future__ import annotations
import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


def grad_reverse(x, alpha=1.0):
    return GradientReversalFn.apply(x, alpha)


class SubjectInvariantState(nn.Module):
    def __init__(
        self,
        neural_dim: int,
        moral_dim: int,
        causal_dim: int,
        nuisance_dim: int,
        num_subjects: int,
    ):
        super().__init__()
        self.causal_encoder = nn.Sequential(
            nn.Linear(neural_dim + moral_dim, causal_dim),
            nn.GELU(),
            nn.LayerNorm(causal_dim),
            nn.Linear(causal_dim, causal_dim),
        )
        self.nuisance_encoder = nn.Sequential(
            nn.Linear(neural_dim, nuisance_dim),
            nn.GELU(),
            nn.Linear(nuisance_dim, nuisance_dim),
        )
        self.subject_head = nn.Sequential(
            nn.Linear(causal_dim, causal_dim // 2),
            nn.GELU(),
            nn.Linear(causal_dim // 2, num_subjects),
        )

        # Small residual adapter for few-shot target-subject calibration.
        self.fewshot_adapter = nn.Sequential(
            nn.Linear(causal_dim, max(16, causal_dim // 4)),
            nn.GELU(),
            nn.Linear(max(16, causal_dim // 4), causal_dim),
        )
        self.adapter_scale = nn.Parameter(torch.tensor(0.05))

    def forward(self, neural_summary, gated_moral, grl_alpha=1.0):
        c = self.causal_encoder(torch.cat([neural_summary, gated_moral], dim=-1))
        c = c + self.adapter_scale * self.fewshot_adapter(c)
        u = self.nuisance_encoder(neural_summary)
        subject_logits = self.subject_head(grad_reverse(c, grl_alpha))
        return c, u, subject_logits

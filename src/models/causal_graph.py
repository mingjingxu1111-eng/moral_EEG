from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CounterfactualMoralGraph(nn.Module):
    """
    12-node paper-inspired graph:
      0 harm
      1 intent
      2 agency
      3 norm
      4 target
      5 conflict
      6 frontal evidence
      7 temporal evidence
      8 parietal evidence
      9 emotion
      10 empathy
      11 uncertainty
    """
    def __init__(self, causal_dim: int, neural_dim: int, hidden: int = 128, layers: int = 3):
        super().__init__()
        self.num_nodes = 12
        self.hidden = hidden
        self.layers = layers

        self.moral_scalar = nn.Linear(1, hidden)
        self.evidence_proj = nn.Linear(neural_dim, hidden)
        self.causal_proj = nn.Linear(causal_dim, hidden)

        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.self_layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.msg_layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

        self.register_buffer("mask", self._build_mask(), persistent=False)

    def _build_mask(self):
        M = torch.zeros(self.num_nodes, self.num_nodes)

        moral = list(range(6))
        evidence = [6, 7, 8]
        outputs = [9, 10, 11]

        # Moral -> evidence / moral -> output
        for i in moral:
            for j in evidence + outputs:
                M[i, j] = 1

        # Evidence -> outputs
        for i in evidence:
            for j in outputs:
                M[i, j] = 1

        # Selected theory-inspired relations among moral variables.
        relations = [
            (0, 4),  # harm -> empathy target relevance
            (1, 5),  # intent -> conflict
            (2, 5),  # agency -> conflict
            (3, 5),  # norm -> conflict
            (4, 10), # target -> empathy
            (5, 9),  # conflict -> emotion
        ]
        for a, b in relations:
            M[a, b] = 1

        # Self edges.
        M.fill_diagonal_(1)
        return M

    def _init_nodes(self, moral, region_summary, causal):
        B = moral.size(0)
        nodes = torch.zeros(B, self.num_nodes, self.hidden, device=moral.device)

        nodes[:, :6] = self.moral_scalar(moral.unsqueeze(-1))

        # region order from tokenizer: frontal, temporal, central, parietal, occipital
        nodes[:, 6] = self.evidence_proj(region_summary[:, 0])
        nodes[:, 7] = self.evidence_proj(region_summary[:, 1])
        nodes[:, 8] = self.evidence_proj(region_summary[:, 3])

        c = self.causal_proj(causal)
        nodes[:, 9] = c
        nodes[:, 10] = c
        nodes[:, 11] = c
        return nodes

    def forward(self, moral, region_summary, causal):
        v = self._init_nodes(moral, region_summary, causal)
        last_attn = None

        for l in range(self.layers):
            q = self.q(v)
            k = self.k(v)
            logits = torch.matmul(q, k.transpose(1, 2)) / (self.hidden ** 0.5)

            # mask[a,b] = edge a -> b. For receiver b, aggregate from sender a.
            allowed = self.mask.T.unsqueeze(0)  # receiver x sender
            logits = logits.masked_fill(allowed == 0, -1e4)
            attn = torch.softmax(logits, dim=-1)

            msg = torch.matmul(attn, self.msg_layers[l](v))
            v = self.norms[l](F.gelu(self.self_layers[l](v) + msg))
            last_attn = attn

        return v, last_attn

    @torch.no_grad()
    def intervene(self, moral, region_summary, causal, variable_index: int, alpha: float):
        factual_nodes, factual_attn = self.forward(moral, region_summary, causal)
        moral_cf = moral.clone()
        moral_cf[:, variable_index] = alpha
        cf_nodes, cf_attn = self.forward(moral_cf, region_summary, causal)
        return factual_nodes, cf_nodes, factual_attn, cf_attn

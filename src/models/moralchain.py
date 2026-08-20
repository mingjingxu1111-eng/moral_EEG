from __future__ import annotations
import torch
import torch.nn as nn
from .tokenizer import NeuralEvidenceTokenizer
from .moral_anchor import MoralAnchorGate
from .invariant_state import SubjectInvariantState
from .causal_graph import CounterfactualMoralGraph


class MoralChainEEG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dcfg = cfg["data"]
        mcfg = cfg["model"]

        self.tokenizer = NeuralEvidenceTokenizer(
            num_channels=dcfg["num_channels"],
            sampling_rate=dcfg["sampling_rate"],
            bands=mcfg["bands"],
            num_regions=mcfg["num_regions"],
            token_dim=mcfg["token_dim"],
            transformer_hidden=mcfg["transformer_hidden"],
            transformer_layers=mcfg["transformer_layers"],
            transformer_heads=mcfg["transformer_heads"],
            transformer_ff=mcfg["transformer_ff"],
            dropout=mcfg["transformer_dropout"],
        )

        hdim = mcfg["transformer_hidden"]
        moral_dim = mcfg["moral_dim"]

        self.anchor_gate = MoralAnchorGate(
            neural_dim=hdim,
            moral_dim=moral_dim,
            dropout=mcfg["anchor_dropout"],
        )

        self.invariant = SubjectInvariantState(
            neural_dim=hdim,
            moral_dim=moral_dim,
            causal_dim=mcfg["causal_dim"],
            nuisance_dim=mcfg["nuisance_dim"],
            num_subjects=mcfg["num_subjects"],
        )

        self.graph = CounterfactualMoralGraph(
            causal_dim=mcfg["causal_dim"],
            neural_dim=hdim,
            hidden=mcfg["graph_hidden"],
            layers=mcfg["graph_layers"],
        )

        fused_dim = mcfg["causal_dim"] + 2 * mcfg["graph_hidden"]
        self.emotion_head = nn.Linear(fused_dim, mcfg["num_classes"])
        self.empathy_head = nn.Linear(mcfg["causal_dim"] + mcfg["graph_hidden"], 1)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(mcfg["graph_hidden"], 1),
            nn.Softplus()
        )

    def forward(self, eeg, moral_anchor, grl_alpha=1.0):
        H, meta = self.tokenizer(eeg)
        neural_summary = H.mean(dim=1)
        region_summary = self.tokenizer.region_summaries(H, meta)

        gated_moral, anchor_gate = self.anchor_gate(neural_summary, moral_anchor)
        causal, nuisance, subject_logits = self.invariant(
            neural_summary, gated_moral, grl_alpha=grl_alpha
        )

        graph_nodes, graph_attn = self.graph(gated_moral, region_summary, causal)
        emo_node = graph_nodes[:, 9]
        emp_node = graph_nodes[:, 10]
        unc_node = graph_nodes[:, 11]

        emotion_logits = self.emotion_head(torch.cat([causal, emo_node, emp_node], dim=-1))
        empathy = self.empathy_head(torch.cat([causal, emp_node], dim=-1)).squeeze(-1)
        uncertainty = self.uncertainty_head(unc_node).squeeze(-1)

        return {
            "emotion_logits": emotion_logits,
            "empathy": empathy,
            "uncertainty": uncertainty,
            "subject_logits": subject_logits,
            "causal": causal,
            "nuisance": nuisance,
            "gated_moral": gated_moral,
            "anchor_gate": anchor_gate,
            "region_summary": region_summary,
            "graph_nodes": graph_nodes,
            "graph_attn": graph_attn,
            "token_meta": meta,
            "tokens": H,
        }

    def counterfactual(self, eeg, moral_anchor, variable_index: int, alpha: float):
        out = self.forward(eeg, moral_anchor)
        moral_cf = moral_anchor.clone()
        moral_cf[:, variable_index] = alpha
        out_cf = self.forward(eeg, moral_cf)
        return out, out_cf

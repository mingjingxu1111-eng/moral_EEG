from __future__ import annotations
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_loaders
from src.models import MoralChainEEG
from src.metrics import classification_metrics
from src.utils import load_config, resolve_device


def move_batch(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/moralchain.yaml")
    ap.add_argument("--checkpoint", default="outputs/best_model.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    _, _, test_loader = build_loaders(cfg)

    model = MoralChainEEG(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_logits, all_labels = [], []
    empathy_abs = []
    cf_effects = []

    for batch in test_loader:
        batch = move_batch(batch, device)
        out = model(batch["eeg"], batch["moral_anchor"], grl_alpha=0.0)
        all_logits.append(out["emotion_logits"])
        all_labels.append(batch["emotion"])
        empathy_abs.append(torch.abs(out["empathy"] - batch["empathy"]))

        # Example do(intent=0) effect on highest-conflict class.
        moral_cf = batch["moral_anchor"].clone()
        moral_cf[:, 1] = 0.0
        out_cf = model(batch["eeg"], moral_cf, grl_alpha=0.0)
        p = torch.softmax(out["emotion_logits"], -1)[:, -1]
        p_cf = torch.softmax(out_cf["emotion_logits"], -1)[:, -1]
        cf_effects.append(p_cf - p)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    metrics = classification_metrics(logits, labels)
    metrics["empathy_mae"] = torch.cat(empathy_abs).mean().item()
    metrics["mean_do_intent0_delta_high_conflict"] = torch.cat(cf_effects).mean().item()

    print({k: round(v, 5) for k, v in metrics.items()})


if __name__ == "__main__":
    main()

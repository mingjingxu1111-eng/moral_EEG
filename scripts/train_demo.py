from __future__ import annotations
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_loaders
from src.models import MoralChainEEG
from src.losses import compute_total_loss
from src.metrics import classification_metrics
from src.utils import load_config, resolve_device, set_seed, ensure_dir


def move_batch(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    mae_sum, n = 0.0, 0
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["eeg"], batch["moral_anchor"], grl_alpha=0.0)
        logits.append(out["emotion_logits"])
        labels.append(batch["emotion"])
        mae_sum += torch.abs(out["empathy"] - batch["empathy"]).sum().item()
        n += batch["emotion"].numel()
    logits = torch.cat(logits, 0)
    labels = torch.cat(labels, 0)
    metrics = classification_metrics(logits, labels)
    metrics["empathy_mae"] = mae_sum / max(n, 1)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/moralchain.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    train_loader, val_loader, test_loader = build_loaders(cfg)

    model = MoralChainEEG(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg["training"]["max_epochs"])
    )

    out_dir = ensure_dir(ROOT / cfg["training"]["output_dir"])
    best_path = out_dir / "best_model.pt"
    best_f1 = -1.0
    stale = 0

    for epoch in range(1, cfg["training"]["max_epochs"] + 1):
        model.train()
        running = 0.0

        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model(batch["eeg"], batch["moral_anchor"], grl_alpha=1.0)
            losses = compute_total_loss(model, batch, out, cfg)

            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            opt.step()
            running += losses["total"].item()

        sched.step()
        val = evaluate(model, val_loader, device)
        print(
            f"epoch={epoch:03d} "
            f"loss={running/max(len(train_loader),1):.4f} "
            f"val_f1={val['macro_f1']:.4f} "
            f"val_acc={val['accuracy']:.4f} "
            f"val_ece={val['ece']:.4f}"
        )

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            stale = 0
            torch.save(
                {"model": model.state_dict(), "config": cfg, "val": val},
                best_path,
            )
        else:
            stale += 1
            if stale >= cfg["training"]["patience"]:
                print("early stopping")
                break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, device)
    print("test:", {k: round(v, 4) for k, v in test.items()})
    print(f"checkpoint: {best_path}")


if __name__ == "__main__":
    main()

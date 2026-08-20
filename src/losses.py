from __future__ import annotations
import torch
import torch.nn.functional as F


def prototype_contrastive_loss(causal, labels, eps=1e-8):
    """
    Class prototypes computed within the current batch.
    Pulls examples toward same-label prototype and separates prototypes.
    """
    classes = torch.unique(labels)
    if len(classes) < 2:
        return causal.new_tensor(0.0)

    protos = []
    pull = causal.new_tensor(0.0)
    count = 0
    for k in classes:
        mask = labels == k
        p = causal[mask].mean(0)
        protos.append(p)
        pull = pull + ((causal[mask] - p) ** 2).mean()
        count += 1
    pull = pull / max(count, 1)

    protos = F.normalize(torch.stack(protos), dim=-1)
    sim = protos @ protos.T
    eye = torch.eye(len(classes), device=causal.device, dtype=torch.bool)
    push = torch.relu(sim[~eye] - 0.2).mean()
    return pull + push


def environment_consistency_loss(causal, labels, env_ids, num_classes):
    """
    Practical surrogate for the manuscript's environment-gradient consistency term.
    It aligns class-conditional latent means across environments.
    """
    global_means = {}
    for cls in range(num_classes):
        m = labels == cls
        if m.any():
            global_means[cls] = causal[m].mean(0)

    loss = causal.new_tensor(0.0)
    terms = 0
    for env in torch.unique(env_ids):
        for cls, gmean in global_means.items():
            m = (env_ids == env) & (labels == cls)
            if m.any():
                loss = loss + ((causal[m].mean(0) - gmean.detach()) ** 2).mean()
                terms += 1
    return loss / max(terms, 1)


def counterfactual_consistency_loss(model, batch, factual_out, margin=0.05):
    """
    Theory-inspired margin constraints:
    - reducing intent should not increase high-conflict/high-negative probability,
    - removing target should reduce empathy when harm is present.

    This is a reproducible surrogate because the paper does not publish the exact
    intervention set/margins used in its experiments.
    """
    eeg = batch["eeg"]
    moral = batch["moral_anchor"]

    # Intent -> 0.
    m_int = moral.clone()
    m_int[:, 1] = 0.0
    out_int = model(eeg, m_int, grl_alpha=0.0)

    p_fact = torch.softmax(factual_out["emotion_logits"], dim=-1)
    p_int = torch.softmax(out_int["emotion_logits"], dim=-1)
    # Treat final class as strongest negative/conflict class in demo.
    intent_loss = torch.relu(p_int[:, -1] - p_fact[:, -1] + margin).mean()

    # Target -> 0, should not increase empathy.
    m_tar = moral.clone()
    m_tar[:, 4] = 0.0
    out_tar = model(eeg, m_tar, grl_alpha=0.0)
    target_loss = torch.relu(out_tar["empathy"] - factual_out["empathy"] + margin).mean()

    return 0.5 * (intent_loss + target_loss)


def explanation_regularization(out):
    """
    Sparse graph-attention surrogate:
    low entropy = fewer dominant causal paths.
    """
    A = out["graph_attn"].clamp_min(1e-8)
    entropy = -(A * A.log()).sum(-1).mean()
    return entropy


def compute_total_loss(model, batch, out, cfg):
    tcfg = cfg["training"]
    n_classes = cfg["model"]["num_classes"]

    ce = F.cross_entropy(out["emotion_logits"], batch["emotion"])
    reg = F.mse_loss(out["empathy"], batch["empathy"])
    subj = F.cross_entropy(out["subject_logits"], batch["subject_id"])
    proto = prototype_contrastive_loss(out["causal"], batch["emotion"])
    env = environment_consistency_loss(
        out["causal"], batch["emotion"], batch["environment_id"], n_classes
    )
    cf = counterfactual_consistency_loss(
        model, batch, out, margin=tcfg["cf_margin"]
    )
    exp = explanation_regularization(out)

    # Subject adversary CE is trained normally through a gradient-reversal layer:
    # the classifier minimizes CE, while the causal encoder receives the reversed gradient.
    inv = subj + tcfg["lambda_proto"] * proto

    total = (
        ce
        + tcfg["lambda_r"] * reg
        + tcfg["lambda_i"] * inv
        + tcfg["lambda_e"] * env
        + tcfg["lambda_c"] * cf
        + tcfg["lambda_x"] * exp
    )

    return {
        "total": total,
        "ce": ce,
        "reg": reg,
        "inv": inv,
        "subject_ce": subj,
        "proto": proto,
        "env": env,
        "cf": cf,
        "exp": exp,
    }

# MoralChain EEG — Multi-file PyTorch Reproduction

This repository is a **method-level reproduction** of the manuscript
**“MoralChain EEG: Few Shot Cross Subject Neural Causal Reasoning for Moral Conflict Emotion and Empathy Explanation.”**

## Important scope note

The manuscript explicitly states that its reported numerical results are draft simulations and that
the “DEAP Moral”, “SEED Moral”, and “SCRUPLES EEG” settings are composed pairing protocols rather
than original EEG recordings collected during moral-dilemma presentation. Therefore, this repository
reproduces the **architecture, objectives, training flow, counterfactual reasoning, and evaluation API**,
but it does **not** claim to reproduce the paper's table values without the exact pairing annotations,
offline LLM anchors, split files, and preprocessing artifacts used by the authors.

A synthetic dataset is included so every module can be executed end-to-end immediately.

## Project structure

```text
MoralChain_EEG_reproduction/
├── configs/
│   └── moralchain.yaml
├── scripts/
│   ├── train_demo.py
│   └── evaluate_demo.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── losses.py
│   ├── metrics.py
│   ├── utils.py
│   └── models/
│       ├── __init__.py
│       ├── tokenizer.py
│       ├── moral_anchor.py
│       ├── invariant_state.py
│       ├── causal_graph.py
│       └── moralchain.py
├── requirements.txt
└── README.md
```

## Implemented paper components

1. **Neural Evidence Tokenization**
   - Five EEG bands: delta, theta, alpha, beta, gamma.
   - Five anatomical regions: frontal, temporal, central, parietal, occipital.
   - Windowed region × frequency neural evidence tokens.
   - Transformer encoder with learned region/band/time embeddings.

2. **Moral Semantic Anchoring**
   - Six variables:
     `harm, intent, agency, norm, target, conflict`.
   - Anchor dropout.
   - EEG-conditioned moral evidence gate.
   - An offline-LLM-compatible interface: precomputed anchors can be loaded instead of generated online.

3. **Subject-Invariant Moral Causal State**
   - Moral causal encoder.
   - Subject nuisance encoder.
   - Gradient-reversal subject adversary.
   - Prototype contrastive loss.
   - Lightweight few-shot subject adapter.

4. **Counterfactual Moral Graph**
   - 12 graph nodes:
     six moral variables + frontal/temporal/parietal evidence + emotion/empathy/uncertainty.
   - Sparse admissibility mask.
   - Multi-layer causal message passing.
   - `do(m_k = alpha)` counterfactual intervention API.

5. **Prediction and Losses**
   - Emotion classification.
   - Empathy regression.
   - Subject invariance.
   - Prototype contrastive regularization.
   - Environment consistency surrogate.
   - Counterfactual consistency.
   - Explanation sparsity/faithfulness surrogate.

6. **Metrics**
   - Accuracy
   - Macro F1
   - Multiclass AUROC
   - Expected Calibration Error (ECE)

## Install

```bash
pip install -r requirements.txt
```

## Quick run

From the project root:

```bash
python scripts/train_demo.py --config configs/moralchain.yaml
python scripts/evaluate_demo.py --config configs/moralchain.yaml \
    --checkpoint outputs/best_model.pt
```

Two configurations are provided:

- `configs/moralchain.yaml`: lightweight CPU smoke-test configuration.
- `configs/moralchain_paper.yaml`: paper-scale architecture/training parameters for GPU experiments.

The manuscript-scale configuration follows:

- `sampling_rate: 128`
- `window_seconds: 4`
- `token_dim: 128`
- `transformer_hidden: 256`
- `transformer_layers: 4`
- `transformer_heads: 8`
- `graph_hidden: 128`
- `graph_layers: 3`
- `batch_size: 64`
- `learning_rate: 3e-4`
- `weight_decay: 1e-4`
- `max_epochs: 120`
- `patience: 20`

## Using real EEG

The model expects:

```python
{
    "eeg": FloatTensor[C, T],
    "moral_anchor": FloatTensor[6],
    "emotion": LongTensor[],
    "empathy": FloatTensor[],
    "subject_id": LongTensor[],
    "environment_id": LongTensor[]
}
```

For DEAP/SEED, implement a loader that:
1. resamples EEG to 128 Hz,
2. band-limits signals to 1–45 Hz,
3. cuts four-second windows,
4. performs training-only subject normalization,
5. maps electrodes to the five anatomical regions,
6. joins each EEG trial to the **precomputed moral scenario pairing and six-dimensional anchor**.

Do not infer those pairings from this repository: they are study-specific annotations.

## Offline LLM anchor format

For reproducible experiments, run the LLM once and save results as JSON/JSONL:

```json
{
  "scenario_id": "example_001",
  "harm": 0.85,
  "intent": 0.70,
  "agency": 0.90,
  "norm": 0.80,
  "target": 1.00,
  "conflict": 0.65
}
```

Then load the six normalized values through the dataset. This matches the manuscript's design in which
the LLM acts as a constrained semantic prior rather than the final classifier.

## Reproducibility checklist

To make a publication-grade reproduction, the following study artifacts are still required from the authors:

- exact DEAP Moral / SEED Moral pairing tables;
- exact SCRUPLES EEG transfer construction;
- annotator ratings and adjudication;
- train/validation/test subject split IDs;
- exact prompt/schema used for the LLM anchor generator;
- exact counterfactual variants and margin directions;
- exact channel-to-region mapping for each dataset;
- random seeds used for the five reported runs.

Without these, architecture-level reproduction is possible, but exact table-level replication is not.

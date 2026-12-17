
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

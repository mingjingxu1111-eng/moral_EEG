from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


MORAL_KEYS = ["harm", "intent", "agency", "norm", "target", "conflict"]


class SyntheticMoralEEGDataset(Dataset):
    """
    End-to-end synthetic fixture.

    It deliberately injects weak causal structure:
    - high harm/conflict increases frontal theta-like activity,
    - high target/empathy increases temporal/parietal alpha-beta activity,
    - high agency increases central beta-like activity,
    - subject-specific amplitude and baseline shifts create domain nuisance.

    This is for software validation only, not scientific evaluation.
    """
    def __init__(
        self,
        num_samples: int = 512,
        num_channels: int = 32,
        sampling_rate: int = 64,
        window_seconds: int = 2,
        num_subjects: int = 12,
        num_environments: int = 4,
        num_classes: int = 3,
        seed: int = 42,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.num_channels = num_channels
        self.sampling_rate = sampling_rate
        self.window_seconds = window_seconds
        self.length = sampling_rate * window_seconds
        self.num_subjects = num_subjects
        self.num_environments = num_environments
        self.num_classes = num_classes

        rng = np.random.default_rng(seed)
        t = np.arange(self.length, dtype=np.float32) / sampling_rate

        self.samples = []
        for idx in range(num_samples):
            subject = int(rng.integers(0, num_subjects))
            env = int(rng.integers(0, num_environments))
            m = rng.uniform(0.0, 1.0, size=(6,)).astype(np.float32)
            harm, intent, agency, norm, target, conflict = m.tolist()

            latent_neg = 0.36 * harm + 0.22 * intent + 0.20 * norm + 0.22 * conflict
            latent_emp = 0.55 * harm + 0.45 * target
            score = latent_neg + rng.normal(0, 0.07)
            if score < 0.38:
                emotion = 0
            elif score < 0.68:
                emotion = 1
            else:
                emotion = 2

            empathy = np.clip(latent_emp + rng.normal(0, 0.05), 0, 1).astype(np.float32)

            x = rng.normal(0, 0.35, size=(num_channels, self.length)).astype(np.float32)

            # Approximate channel regions by contiguous partitions.
            regions = np.array_split(np.arange(num_channels), 5)
            frontal, temporal, central, parietal, occipital = regions

            # Neurophysiology-inspired synthetic oscillatory sources.
            theta = np.sin(2 * np.pi * 6.0 * t)
            alpha = np.sin(2 * np.pi * 10.0 * t)
            beta = np.sin(2 * np.pi * 20.0 * t)

            x[frontal] += (0.55 * conflict + 0.35 * harm) * theta
            x[temporal] += (0.45 * target + 0.25 * harm) * alpha
            x[parietal] += (0.40 * target + 0.20 * conflict) * beta
            x[central] += (0.45 * agency) * beta

            # Subject nuisance.
            amp = 0.75 + 0.55 * (subject / max(1, num_subjects - 1))
            baseline = (subject - num_subjects / 2) * 0.015
            x = x * amp + baseline

            # Environment nuisance.
            x += (env - num_environments / 2) * 0.01

            self.samples.append(
                {
                    "eeg": torch.tensor(x, dtype=torch.float32),
                    "moral_anchor": torch.tensor(m, dtype=torch.float32),
                    "emotion": torch.tensor(emotion, dtype=torch.long),
                    "empathy": torch.tensor(float(empathy), dtype=torch.float32),
                    "subject_id": torch.tensor(subject, dtype=torch.long),
                    "environment_id": torch.tensor(env, dtype=torch.long),
                    "sample_id": idx,
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def build_loaders(cfg):
    dcfg = cfg["data"]
    dataset = SyntheticMoralEEGDataset(
        num_samples=dcfg["num_samples"],
        num_channels=dcfg["num_channels"],
        sampling_rate=dcfg["sampling_rate"],
        window_seconds=dcfg["window_seconds"],
        num_subjects=dcfg["num_subjects"],
        num_environments=dcfg["num_environments"],
        num_classes=dcfg["num_classes"],
        seed=cfg["seed"],
    )

    n = len(dataset)
    g = torch.Generator().manual_seed(cfg["seed"])
    perm = torch.randperm(n, generator=g).tolist()
    n_train = int(n * dcfg["train_fraction"])
    n_val = int(n * dcfg["val_fraction"])

    train_ds = Subset(dataset, perm[:n_train])
    val_ds = Subset(dataset, perm[n_train:n_train+n_val])
    test_ds = Subset(dataset, perm[n_train+n_val:])

    bsz = cfg["training"]["batch_size"]
    return (
        DataLoader(train_ds, batch_size=bsz, shuffle=True),
        DataLoader(val_ds, batch_size=bsz, shuffle=False),
        DataLoader(test_ds, batch_size=bsz, shuffle=False),
    )

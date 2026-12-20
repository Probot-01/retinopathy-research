"""Assign train / cal / test splits per dataset, grouped by patient.

Rules (from the implementation plan, Phase 1, Day 3):
- Split each dataset separately, so every dataset has its own train/cal/test.
- Keep all images of one patient in the same split. Images without a patient
  ID form their own group.
- Stratify by grade: groups are bucketed by their worst grade and each bucket
  is divided in the target proportions.
- Where the dataset has an official test split, it becomes our test split and
  the rest is divided into train and cal with the configured train:cal ratio.
  Official "val" splits (DDR) are pooled with train before dividing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _group_ids(df: pd.DataFrame) -> pd.Series:
    pid = df["patient_id"].fillna("").astype(str)
    return np.where(pid != "", df["domain"] + ":" + pid, "img:" + df["image_id"])


def _assign(groups: pd.DataFrame, fractions: dict[str, float], rng: np.random.Generator) -> dict:
    """groups has columns group, worst_grade, n. Returns group -> split."""
    names = list(fractions)
    fr = np.array([fractions[k] for k in names], dtype=float)
    fr = fr / fr.sum()
    out = {}
    for _, bucket in groups.groupby("worst_grade"):
        order = bucket.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        cum = order["n"].cumsum().to_numpy()
        total = cum[-1]
        edges = np.cumsum(fr) * total
        # A group goes to the first split whose cumulative edge its midpoint falls under.
        mids = cum - order["n"].to_numpy() / 2.0
        idx = np.searchsorted(edges, mids, side="right")
        idx = np.minimum(idx, len(names) - 1)
        for g, i in zip(order["group"], idx):
            out[g] = names[i]
    return out


def make_splits(df: pd.DataFrame, train: float, cal: float, test: float,
                use_official_test: bool, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["group"] = _group_ids(df)
    df["split"] = ""
    rng = np.random.default_rng(seed)
    for domain in sorted(df["domain"].unique()):
        d = df[df["domain"] == domain]
        has_official_test = use_official_test and (d["official_split"] == "test").any()
        if has_official_test:
            df.loc[d.index[d["official_split"] == "test"], "split"] = "test"
            rest = d[d["official_split"] != "test"]
            fractions = {"train": train, "cal": cal}
        else:
            rest = d
            fractions = {"train": train, "cal": cal, "test": test}
        groups = rest.groupby("group").agg(worst_grade=("grade", "max"), n=("grade", "size")).reset_index()
        mapping = _assign(groups, fractions, rng)
        df.loc[rest.index, "split"] = rest["group"].map(mapping)
    leak = df.groupby("group")["split"].nunique()
    if (leak > 1).any():
        raise AssertionError(f"patient groups split across sets: {leak[leak > 1].index.tolist()[:5]}")
    return df

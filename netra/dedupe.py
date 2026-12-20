"""Find near-duplicate images by perceptual hash and decide which to keep.

Two images are near-duplicates when their 64-bit pHashes differ in at most
`hamming_max` bits. Candidate pairs come from the pigeonhole trick: with
max distance d, splitting the hash into d+1 chunks guarantees that duplicates
share at least one chunk exactly, so we only compare images inside a bucket.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _chunks(bits: str, n_chunks: int) -> list[str]:
    size = int(np.ceil(len(bits) / n_chunks))
    return [bits[i:i + size] for i in range(0, len(bits), size)]


def cluster_duplicates(hashes: list[str], hamming_max: int) -> np.ndarray:
    """Return a cluster id per image; images with no duplicate get their own id."""
    n = len(hashes)
    ints = [int(h, 16) for h in hashes]
    bits = [format(v, "064b") for v in ints]
    uf = _UnionFind(n)
    for c in range(hamming_max + 1):
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, b in enumerate(bits):
            buckets[_chunks(b, hamming_max + 1)[c]].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for a_idx in range(len(members)):
                a = members[a_idx]
                for b in members[a_idx + 1:]:
                    if bin(ints[a] ^ ints[b]).count("1") <= hamming_max:
                        uf.union(a, b)
    return np.array([uf.find(i) for i in range(n)])


def resolve_duplicates(df: pd.DataFrame, hamming_max: int, drop_label_conflicts: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark which images to keep.

    Keep one image per duplicate cluster. If the cluster's grades disagree and
    drop_label_conflicts is set, drop every member: the label itself is unreliable.
    Inside a cluster we keep the image from an official test split first (so the
    official test set stays intact), then the larger original image.

    Returns (df with dup_cluster, keep, drop_reason columns; cluster report).
    """
    df = df.copy()
    ok = df["phash"].fillna("").str.len() == 16
    df["dup_cluster"] = -1
    df.loc[ok, "dup_cluster"] = cluster_duplicates(df.loc[ok, "phash"].tolist(), hamming_max)
    df["keep"] = ok
    df["drop_reason"] = np.where(ok, "", "unreadable image")

    sizes = df[ok].groupby("dup_cluster")["image_id"].transform("size")
    multi = df[ok & (sizes.reindex(df.index).fillna(1) > 1)]
    report_rows = []
    for cid, grp in multi.groupby("dup_cluster"):
        grades = sorted(grp["grade"].unique().tolist())
        conflict = len(grades) > 1
        report_rows.append(dict(dup_cluster=cid, n=len(grp), domains=",".join(sorted(grp["domain"].unique())),
                                grades=",".join(map(str, grades)), label_conflict=conflict,
                                image_ids=";".join(grp["image_id"])))
        if conflict and drop_label_conflicts:
            df.loc[grp.index, "keep"] = False
            df.loc[grp.index, "drop_reason"] = "duplicate with conflicting labels"
            continue
        order = grp.assign(_test=(grp["official_split"] == "test").astype(int),
                           _px=grp["orig_w"] * grp["orig_h"]).sort_values(["_test", "_px", "image_id"],
                                                                         ascending=[False, False, True])
        losers = order.index[1:]
        df.loc[losers, "keep"] = False
        df.loc[losers, "drop_reason"] = "near-duplicate of " + order.iloc[0]["image_id"]
    report = pd.DataFrame(report_rows, columns=["dup_cluster", "n", "domains", "grades", "label_conflict", "image_ids"])
    return df, report

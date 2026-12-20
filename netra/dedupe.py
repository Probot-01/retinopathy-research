"""Find near-duplicate images by perceptual hash and decide which to keep.

Two images are near-duplicates when their 64-bit pHashes differ in at most
`hamming_max` bits. Candidate pairs come from the pigeonhole trick: with
max distance d, splitting the hash into d+1 chunks guarantees that duplicates
share at least one chunk exactly, so we only compare images inside a bucket.

A 64-bit pHash alone is too coarse for fundus photos: the dark border and the
round disc dominate the low frequencies, so unrelated photos often fall within
4 bits and union-find chains them into giant mixed clusters (seen on real data:
one cluster of 661 images spanning 3 datasets and all grades). So every candidate
pair must also pass a pixel check (correlation of high-passed thumbnails, see
thumbnail_confirm) before it is linked.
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


def cluster_duplicates(hashes: list[str], hamming_max: int, confirm=None) -> np.ndarray:
    """Return a cluster id per image; images with no duplicate get their own id.
    `confirm(a, b) -> bool`, if given, must accept a candidate pair before it is linked."""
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
                    if uf.find(a) == uf.find(b):
                        continue
                    if bin(ints[a] ^ ints[b]).count("1") <= hamming_max and (confirm is None or confirm(a, b)):
                        uf.union(a, b)
    return np.array([uf.find(i) for i in range(n)])


def thumbnail_confirm(paths: list[str], min_corr: float, size: int = 128):
    """Build a confirm(a, b) on vessel-level detail, not the disc outline.

    Each image becomes a size x size grayscale thumbnail, high-pass filtered
    (minus a Gaussian blur, which removes the disc and illumination that every
    fundus photo shares), restricted to the central disc, and standardised.
    The same eye photographed twice keeps its vessel pattern (correlation near 1);
    two different eyes correlate near 0.
    """
    import cv2
    yy, xx = np.mgrid[:size, :size]
    mask = ((yy - size / 2 + 0.5) ** 2 + (xx - size / 2 + 0.5) ** 2) <= (0.42 * size) ** 2
    feats = np.zeros((len(paths), int(mask.sum())), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)[:, :, 1]  # green channel
        v = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        v = (v - cv2.GaussianBlur(v, (0, 0), size / 30))[mask]
        feats[i] = (v - v.mean()) / (v.std() + 1e-6)

    def confirm(a: int, b: int) -> bool:
        return float(feats[a] @ feats[b]) / feats.shape[1] >= min_corr
    return confirm


def resolve_duplicates(df: pd.DataFrame, hamming_max: int, drop_label_conflicts: bool,
                       confirm_paths: list[str] | None = None, min_corr: float = 0.8
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    confirm = None
    if confirm_paths is not None:
        confirm = thumbnail_confirm([p for p, k in zip(confirm_paths, ok) if k], min_corr)
    df.loc[ok, "dup_cluster"] = cluster_duplicates(df.loc[ok, "phash"].tolist(), hamming_max, confirm)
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

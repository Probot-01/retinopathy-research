"""Step 3: drop near-duplicates (pHash candidates, confirmed by thumbnail correlation).

Writes work/index_dedup.csv (all rows, with keep/drop_reason) and
work/dup_clusters.csv (one row per duplicate cluster, for the paper).

    python scripts/03_dedupe.py [--config path]
"""
from __future__ import annotations

import argparse
import logging

import _common  # noqa: F401
import pandas as pd

from netra.config import load_config, work_path
from netra.dedupe import resolve_duplicates

log = logging.getLogger("dedupe")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dd = cfg["dedupe"]

    df = pd.read_csv(work_path(cfg, "index_processed.csv"), dtype={"patient_id": str, "phash": str},
                     keep_default_na=False)
    df["ok"] = df["ok"].astype(str).str.lower() == "true"
    df.loc[~df["ok"], "phash"] = ""
    from pathlib import Path
    size = min(int(x) for x in cfg["preprocess"]["sizes"])
    paths = [str(Path(cfg["work_dir"]) / r) if r else "" for r in df[f"path_{size}"]]
    out, report = resolve_duplicates(df, int(dd["hamming_max"]), bool(dd["drop_label_conflicts"]),
                                     confirm_paths=paths, min_corr=float(dd.get("min_corr", 0.95)))
    out.to_csv(work_path(cfg, "index_dedup.csv"), index=False)
    report.to_csv(work_path(cfg, "dup_clusters.csv"), index=False)

    summary = out.groupby("domain").agg(images=("image_id", "size"), kept=("keep", "sum"))
    summary["dropped"] = summary["images"] - summary["kept"]
    log.info("duplicate clusters: %d (%d with conflicting labels)", len(report),
             int(report["label_conflict"].sum()) if len(report) else 0)
    log.info("per dataset:\n%s", summary.to_string())
    reasons = out.loc[~out["keep"], "drop_reason"].str.replace(r"near-duplicate of .*", "near-duplicate", regex=True)
    log.info("drop reasons:\n%s", reasons.value_counts().to_string())


if __name__ == "__main__":
    main()

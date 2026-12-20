"""Step 4: assign patient-level, grade-stratified splits and freeze the manifest.

Writes data/manifest.csv and data/manifest.sha256. Both are meant to be
committed. Refuses to overwrite an existing frozen manifest unless --force,
because changing splits after experiments start invalidates every result.

    python scripts/04_make_splits.py [--config path] [--force]
"""
from __future__ import annotations

import argparse
import logging

import _common  # noqa: F401
import pandas as pd

from netra.config import load_config, work_path
from pathlib import Path

from netra.guard import sha256_file
from netra.splits import make_splits

log = logging.getLogger("splits")

MANIFEST_COLUMNS = ["image_id", "domain", "patient_id", "grade", "referable", "split", "official_split",
                    "camera", "quality", "orig_w", "orig_h", "format", "crop_w", "crop_h", "phash",
                    "src_path", "sha256_src"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sp = cfg["split"]

    MANIFEST = Path(cfg["manifest_dir"]) / "manifest.csv"
    MANIFEST_HASH = Path(cfg["manifest_dir"]) / "manifest.sha256"
    if MANIFEST.exists() and not args.force:
        raise SystemExit(f"{MANIFEST} already exists and is frozen. Use --force only if no experiment "
                         "has been run on it yet.")

    df = pd.read_csv(work_path(cfg, "index_dedup.csv"), dtype={"patient_id": str}, keep_default_na=False)
    df = df[df["keep"].astype(str).str.lower() == "true"].reset_index(drop=True)
    out = make_splits(df, sp["train"], sp["cal"], sp["test"], bool(sp["use_official_test"]), int(cfg["seed"]))
    out["referable"] = (out["grade"] >= 2).astype(int)
    out["sha256_src"] = [sha256_file(Path(p)) for p in out["src_path"]]
    size_cols = sorted(c for c in out.columns if c.startswith("path_"))
    out = out[MANIFEST_COLUMNS + size_cols].sort_values(["domain", "image_id"]).reset_index(drop=True)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(MANIFEST, index=False, lineterminator="\n")
    digest = sha256_file(MANIFEST)
    MANIFEST_HASH.write_text(f"{digest}  manifest.csv\n")
    table = pd.crosstab([out["domain"], out["split"]], out["grade"], margins=True)
    log.info("splits by grade:\n%s", table.to_string())
    log.info("wrote %s (sha256 %s). Commit both files now.", MANIFEST, digest)


if __name__ == "__main__":
    main()

"""Step 1: read every raw dataset into work/index_raw.csv.

    python scripts/01_build_index.py [--config path]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _common  # noqa: F401  (sets sys.path and logging)
import pandas as pd

from netra.config import load_config, work_path
from netra.sources import READERS, DatasetLayoutError, sample_eyepacs

log = logging.getLogger("build_index")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    frames, report = [], {}
    for domain, reader in READERS.items():
        root = (cfg["raw_roots"] or {}).get(domain) or ""
        if not root:
            log.warning("%s: no raw root in config, skipping", domain)
            report[domain] = {"status": "skipped (no path)"}
            continue
        root = Path(root)
        if not root.exists():
            log.warning("%s: %s does not exist, skipping", domain, root)
            report[domain] = {"status": f"skipped (missing {root})"}
            continue
        try:
            res = reader(root, **((cfg.get("reader_options") or {}).get(domain) or {}))
        except DatasetLayoutError as exc:
            log.error("%s: %s", domain, exc)
            report[domain] = {"status": "layout error", "error": str(exc)}
            continue
        df = res.df
        if domain == "eyepacs":
            before = len(df)
            df = sample_eyepacs(df, cfg.get("eyepacs_max_images"), cfg["seed"])
            log.info("eyepacs: sampled %d of %d images (whole patients, stratified)", len(df), before)
        frames.append(df)
        report[domain] = {"status": "ok", "n_images": len(df), "dropped": res.dropped,
                          "missing_files": res.missing_files,
                          "grades": df["grade"].value_counts().sort_index().to_dict()}
        log.info("%s: %d images, grades %s", domain, len(df), report[domain]["grades"])

    if not frames:
        raise SystemExit("No dataset could be read. Set raw_roots in config.local.yaml.")
    idx = pd.concat(frames, ignore_index=True)
    stem = idx["src_path"].map(lambda p: Path(p).stem)
    split_tag = idx["official_split"].replace("", "all")
    idx.insert(0, "image_id", idx["domain"] + "__" + split_tag + "__" + stem)
    dupe_ids = idx["image_id"].duplicated(keep=False)
    if dupe_ids.any():
        raise SystemExit(f"image_id collision: {idx.loc[dupe_ids, 'image_id'].head().tolist()}")

    out = work_path(cfg, "index_raw.csv")
    idx.to_csv(out, index=False)
    work_path(cfg, "index_raw_report.json").write_text(json.dumps(report, indent=2, default=str))
    log.info("wrote %s (%d images)", out, len(idx))


if __name__ == "__main__":
    main()

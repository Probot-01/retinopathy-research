"""Step 2: crop, pad, resize and hash every image in work/index_raw.csv.

Writes work/images/<size>/<domain>/<image_id>.jpg for each configured size and
work/index_processed.csv. Re-running skips images already written, so it is
safe to stop and resume.

    python scripts/02_preprocess.py [--config path] [--workers N] [--overwrite]
"""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _common  # noqa: F401
import pandas as pd
from tqdm import tqdm

from netra.config import load_config, work_path
from netra.preprocess import process_one

log = logging.getLogger("preprocess")


def _job(args):
    return process_one(*args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pp = cfg["preprocess"]
    sizes = [int(s) for s in pp["sizes"]]

    idx = pd.read_csv(work_path(cfg, "index_raw.csv"), dtype={"patient_id": str}, keep_default_na=False)
    img_root = Path(cfg["work_dir"]) / "images"
    out_paths = []
    for _, r in idx.iterrows():
        out_paths.append({s: str(img_root / str(s) / r["domain"] / f"{r['image_id']}.jpg") for s in sizes})
    jobs = [(src, op, int(pp["jpeg_quality"]), args.overwrite) for src, op in zip(idx["src_path"], out_paths)]

    workers = args.workers or int(pp.get("workers", 4))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        metas = list(tqdm(ex.map(_job, jobs, chunksize=16), total=len(jobs), desc="preprocess"))

    meta = pd.DataFrame(metas)
    out = pd.concat([idx.reset_index(drop=True), meta], axis=1)
    for s in sizes:
        out[f"path_{s}"] = [Path(op[s]).relative_to(Path(cfg["work_dir"])).as_posix() for op in out_paths]
    n_bad = int((~out["ok"]).sum())
    if n_bad:
        log.warning("%d images failed to process; see the error column", n_bad)
    dst = work_path(cfg, "index_processed.csv")
    out.to_csv(dst, index=False)
    log.info("wrote %s (%d ok, %d failed)", dst, len(out) - n_bad, n_bad)


if __name__ == "__main__":
    main()

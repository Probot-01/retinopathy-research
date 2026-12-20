"""Train one leave-one-domain-out fold (or all) for Gate 1, then cache source-`cal` logits.

Reads train and cal splits only. Test splits and the target domain are never touched here.
    python scripts/05_train_lodo.py --target aptos
    python scripts/05_train_lodo.py --all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from netra.config import load_config
from netra.guard import load_split, man_paths
from netra.train import predict_logits, train_fold


def run(target: str, cfg: dict, device: str) -> None:
    tc = cfg["train"]
    out = Path(cfg["gate1"]["runs_dir"]) / target
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "model.pt"
    df = load_split("train", "cal", **man_paths(cfg))
    df = df[(df["domain"] != target) & ~df["domain"].isin(cfg["gate1"].get("exclude_domains") or [])]
    assert target not in set(df["domain"]), "target leaked into source data"
    image_root = Path(cfg["work_dir"])
    log_f = open(out / "train_log.txt", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(f"[{target}] {msg}", flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    train_df, cal_df = df[df["split"] == "train"], df[df["split"] == "cal"]
    log(f"sources {sorted(df['domain'].unique())}: train {len(train_df)}, cal {len(cal_df)}")
    if ckpt.exists():
        from netra.train import build_model
        model = build_model(tc["model"], float(tc["drop_rate"]), pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        log("checkpoint exists, skipping training")
    else:
        model = train_fold(train_df, image_root, ckpt, tc, int(cfg["seed"]), device, log)
    if not (out / "cal_logits.npz").exists():
        z = predict_logits(model, cal_df, image_root, int(tc["img_size"]), 64, int(tc["workers"]), device)
        np.savez(out / "cal_logits.npz", logits=z, grade=cal_df["grade"].to_numpy(),
                 image_id=cal_df["image_id"].to_numpy())
    (out / "fold.json").write_text(json.dumps({"target": target, "sources": sorted(df["domain"].unique()),
                                               "train_cfg": tc}, indent=2))
    log("done")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--target")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    domains = sorted(load_split("train", "cal", **man_paths(cfg))["domain"].unique())
    excluded = set(cfg["gate1"].get("exclude_domains") or [])
    targets = [d for d in domains if d not in excluded] if args.all else [args.target]
    for t in targets:
        if t not in domains:
            raise SystemExit(f"unknown domain {t}; manifest has {domains}")
        run(t, cfg, device)


if __name__ == "__main__":
    main()

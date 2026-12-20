"""Zip the preprocessed images that the frozen manifest uses, for upload to Google Drive.

    python scripts/06_pack_for_colab.py            # -> work/gate1_images_384.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

from netra.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--size", type=int, default=None, help="image size (default: train.img_size)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    size = args.size or int(cfg["train"]["img_size"])
    work = Path(cfg["work_dir"])
    df = pd.read_csv(Path(cfg["manifest_dir"]) / "manifest.csv")
    df = df[~df["domain"].isin(cfg["gate1"].get("exclude_domains") or [])]
    dst = work / f"gate1_images_{size}.zip"
    missing = 0
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        for rel in df[f"path_{size}"]:
            src = work / rel
            if src.exists():
                z.write(src, rel)
            else:
                missing += 1
    if missing:
        raise SystemExit(f"{missing} images listed in the manifest are missing under {work}")
    print(f"wrote {dst} ({dst.stat().st_size / 1e9:.2f} GB, {len(df)} images). Upload it to Google Drive "
          "at MyDrive/netrasetu/.")


if __name__ == "__main__":
    main()

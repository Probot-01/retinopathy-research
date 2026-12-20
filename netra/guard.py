"""The only way experiment code should read the manifest.

Test-split rows are refused unless the caller is eval/final_eval.py, which
sets NETRASETU_FINAL_EVAL=1 and logs every call. This keeps the test sets
untouched by training, calibration, early stopping or threshold choice.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

from .config import REPO_ROOT

MANIFEST = REPO_ROOT / "data" / "manifest.csv"
MANIFEST_HASH = REPO_ROOT / "data" / "manifest.sha256"


class TestSetAccessError(PermissionError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(path: Path = MANIFEST, hash_path: Path = MANIFEST_HASH) -> None:
    expected = hash_path.read_text().split()[0]
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"manifest.csv changed after it was frozen (sha256 {actual} != {expected}). "
                           "Splits must not be edited once committed.")


def _final_eval_caller() -> bool:
    main = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    return os.environ.get("NETRASETU_FINAL_EVAL") == "1" and main == "final_eval.py"


def load_split(*splits: str, domains: list[str] | None = None, path: Path = MANIFEST,
               hash_path: Path = MANIFEST_HASH) -> pd.DataFrame:
    """Load manifest rows for the given splits (any of train, cal, test)."""
    bad = set(splits) - {"train", "cal", "test"}
    if bad:
        raise ValueError(f"unknown split(s) {bad}")
    if "test" in splits and not _final_eval_caller():
        raise TestSetAccessError("Test splits can only be read by eval/final_eval.py. "
                                 "Use train/cal for development.")
    verify_manifest(path, hash_path)
    df = pd.read_csv(path, dtype={"patient_id": str})
    df = df[df["split"].isin(splits)]
    if domains is not None:
        df = df[df["domain"].isin(domains)]
    return df.reset_index(drop=True)


def man_paths(cfg: dict) -> dict:
    """Manifest and hash paths from a loaded config, for load_split(**man_paths(cfg))."""
    d = Path(cfg["manifest_dir"])
    return {"path": d / "manifest.csv", "hash_path": d / "manifest.sha256"}

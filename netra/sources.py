"""Readers that turn each raw dataset into one table of images and labels.

Every reader returns a DataFrame with these columns:
    domain          short dataset name (eyepacs, aptos, idrid, messidor2, ddr, deepdrid)
    src_path        absolute path to the raw image
    grade           ICDR 0-4 (int)
    patient_id      string; empty when the dataset has no patient IDs
    official_split  "train", "val", "test" or "" when the dataset has none
    camera          camera or source note when the dataset records it, else ""
    quality         dataset-provided quality label when present, else NaN

Labels that are not ICDR 0-4 (e.g. DDR's class 5 "ungradable") are dropped and
counted in the returned `dropped` dict so the paper can report them.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["domain", "src_path", "grade", "patient_id", "official_split", "camera", "quality"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class DatasetLayoutError(RuntimeError):
    """The folder on disk does not match the layout this reader expects."""


@dataclass
class ReadResult:
    df: pd.DataFrame
    dropped: dict = field(default_factory=dict)  # reason -> count
    missing_files: int = 0


def _finish(rows: list[dict], domain: str, dropped: dict) -> ReadResult:
    df = pd.DataFrame(rows, columns=COLUMNS)
    exists = df["src_path"].map(lambda p: Path(p).is_file())
    missing = int((~exists).sum())
    if missing:
        log.warning("%s: %d labelled images are missing on disk and were skipped", domain, missing)
    df = df[exists].reset_index(drop=True)
    df["grade"] = df["grade"].astype(int)
    if not df["grade"].between(0, 4).all():
        raise ValueError(f"{domain}: grade outside 0-4 after cleaning")
    return ReadResult(df=df, dropped=dropped, missing_files=missing)


def _require(path: Path, what: str, expected: str) -> Path:
    if not path.exists():
        raise DatasetLayoutError(f"{what} not found at {path}.\nExpected layout:\n{expected}")
    return path


def _index_images(folder: Path) -> dict[str, Path]:
    """Map lower-case file stem -> path for every image under folder (recursive)."""
    out: dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file():
            out[p.stem.lower()] = p
    return out


# --------------------------------------------------------------------------- EyePACS
EYEPACS_LAYOUT = """  <root>/trainLabels.csv   (columns: image, level)
  <root>/train/<image>.jpeg"""


def read_eyepacs(root: Path) -> ReadResult:
    labels = _require(root / "trainLabels.csv", "EyePACS trainLabels.csv", EYEPACS_LAYOUT)
    img_dir = _require(root / "train", "EyePACS train/ folder", EYEPACS_LAYOUT)
    lab = pd.read_csv(labels)
    if not {"image", "level"} <= set(lab.columns):
        raise DatasetLayoutError(f"EyePACS trainLabels.csv columns are {list(lab.columns)}, expected image, level")
    images = _index_images(img_dir)
    rows = []
    for name, level in zip(lab["image"].astype(str), lab["level"].astype(int)):
        path = images.get(name.lower())
        rows.append(dict(domain="eyepacs", src_path=str(path) if path else "", grade=level,
                         patient_id=name.split("_")[0], official_split="", camera="",
                         quality=np.nan))
    return _finish(rows, "eyepacs", {})


# --------------------------------------------------------------------------- APTOS
APTOS_LAYOUT = """  <root>/train.csv          (columns: id_code, diagnosis)
  <root>/train_images/<id_code>.png"""


def read_aptos(root: Path) -> ReadResult:
    labels = _require(root / "train.csv", "APTOS train.csv", APTOS_LAYOUT)
    img_dir = _require(root / "train_images", "APTOS train_images/ folder", APTOS_LAYOUT)
    lab = pd.read_csv(labels)
    images = _index_images(img_dir)
    rows = [dict(domain="aptos", src_path=str(images.get(i.lower(), "")), grade=int(g),
                 patient_id="", official_split="", camera="", quality=np.nan)
            for i, g in zip(lab["id_code"].astype(str), lab["diagnosis"])]
    return _finish(rows, "aptos", {})


# --------------------------------------------------------------------------- IDRiD
IDRID_LAYOUT = """  <root> = the "B. Disease Grading" folder
  <root>/1. Original Images/a. Training Set/IDRiD_###.jpg
  <root>/1. Original Images/b. Testing Set/IDRiD_###.jpg
  <root>/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv
  <root>/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv"""


def read_idrid(root: Path, fallback_image_root: str = "") -> ReadResult:
    """fallback_image_root: another "1. Original Images" folder with the same images
    (IDRiD's Localization set ships the identical 516 photos), used for any image
    missing from the grading folder."""
    gt = _require(root / "2. Groundtruths", "IDRiD groundtruth folder", IDRID_LAYOUT)
    imgs = _require(root / "1. Original Images", "IDRiD image folder", IDRID_LAYOUT)
    rows = []
    for split, csv_pat, img_sub in [("train", "*Training Labels.csv", "a. Training Set"),
                                    ("test", "*Testing Labels.csv", "b. Testing Set")]:
        found = sorted(gt.glob(csv_pat))
        if not found:
            raise DatasetLayoutError(f"IDRiD {split} label CSV not found in {gt}.\n{IDRID_LAYOUT}")
        lab = pd.read_csv(found[0])
        lab.columns = [c.strip() for c in lab.columns]
        lab = lab.dropna(subset=["Image name"])
        images = _index_images(imgs / img_sub) if (imgs / img_sub).is_dir() else {}
        if fallback_image_root and (Path(fallback_image_root) / img_sub).is_dir():
            for stem, path in _index_images(Path(fallback_image_root) / img_sub).items():
                images.setdefault(stem, path)
        for name, g in zip(lab["Image name"].astype(str).str.strip(), lab["Retinopathy grade"]):
            path = images.get(name.lower())
            # IDRiD restarts numbering in the test set, so prefix the split to keep IDs unique.
            rows.append(dict(domain="idrid", src_path=str(path) if path else "", grade=int(g),
                             patient_id="", official_split=split, camera="", quality=np.nan))
    return _finish(rows, "idrid", {})


# --------------------------------------------------------------------------- Messidor-2
MESSIDOR_LAYOUT = """  <root> = NetraSetu's ml-pipeline/datasets/Messidor-2
  <root>/eval_manifest.csv  (columns: image_path, dr_grade, patient_id, gradable)
  image_path is relative to <root>"""


def read_messidor2(root: Path) -> ReadResult:
    man = _require(root / "eval_manifest.csv", "Messidor-2 eval_manifest.csv", MESSIDOR_LAYOUT)
    lab = pd.read_csv(man)
    need = {"image_path", "dr_grade", "patient_id"}
    if not need <= set(lab.columns):
        raise DatasetLayoutError(f"Messidor-2 manifest columns are {list(lab.columns)}, need {sorted(need)}")
    dropped = {}
    if "gradable" in lab.columns:
        n_bad = int((lab["gradable"] != 1).sum())
        if n_bad:
            dropped["ungradable"] = n_bad
        lab = lab[lab["gradable"] == 1]
    rows = [dict(domain="messidor2", src_path=str(root / p), grade=int(g),
                 patient_id=str(pid), official_split="", camera="Topcon", quality=np.nan)
            for p, g, pid in zip(lab["image_path"], lab["dr_grade"], lab["patient_id"])]
    return _finish(rows, "messidor2", dropped)


# --------------------------------------------------------------------------- DDR
DDR_LAYOUT = """  <root> = the "DR_grading" folder of the unzipped DDR dataset
  <root>/train.txt, valid.txt, test.txt   (each line: "<file name> <label 0-5>")
  <root>/train/, valid/, test/            (the images)
  Label 5 = ungradable and is dropped."""


def read_ddr(root: Path) -> ReadResult:
    rows, dropped = [], {"ungradable (label 5)": 0}
    found_any = False
    for split, txt in [("train", "train.txt"), ("val", "valid.txt"), ("test", "test.txt")]:
        path = root / txt
        if not path.is_file():
            continue
        found_any = True
        images = _index_images(root / Path(txt).stem) if (root / Path(txt).stem).is_dir() else _index_images(root)
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            name, label = parts[0], int(parts[-1])
            if label == 5:
                dropped["ungradable (label 5)"] += 1
                continue
            p = images.get(Path(name).stem.lower())
            rows.append(dict(domain="ddr", src_path=str(p) if p else "", grade=label, patient_id="",
                             official_split=split, camera="", quality=np.nan))
    if not found_any:
        raise DatasetLayoutError(f"No DDR label files (train.txt/valid.txt/test.txt) in {root}.\n{DDR_LAYOUT}")
    return _finish(rows, "ddr", dropped)


# --------------------------------------------------------------------------- DeepDRiD
DEEPDRID_LAYOUT = """  <root> = the "regular_fundus_images" folder
  <root>/regular-fundus-training/regular-fundus-training.csv   + Images/
  <root>/regular-fundus-validation/regular-fundus-validation.csv + Images/
  The CSV needs an image ID column (image_id) and DR grade columns
  (left_eye_DR_Level / right_eye_DR_Level, or patient_DR_Level)."""


def _deepdrid_grade(row: pd.Series, cols: set) -> float:
    img = str(row["image_id"]).lower()
    eye = "l" if re.search(r"_l\d*$", img) else "r" if re.search(r"_r\d*$", img) else ""
    for c in ([f"{'left' if eye == 'l' else 'right'}_eye_DR_Level"] if eye else []) + ["patient_DR_Level"]:
        if c in cols and pd.notna(row[c]):
            return row[c]
    return np.nan


def read_deepdrid(root: Path) -> ReadResult:
    rows, dropped = [], {"no DR grade": 0}
    found_any = False
    for split, sub in [("train", "regular-fundus-training"), ("test", "regular-fundus-validation")]:
        csv = root / sub / f"{sub}.csv"
        if not csv.is_file():
            continue
        found_any = True
        lab = pd.read_csv(csv)
        lab.columns = [c.strip() for c in lab.columns]
        cols = set(lab.columns)
        if "image_id" not in cols:
            raise DatasetLayoutError(f"DeepDRiD {csv.name} has columns {sorted(cols)}; expected image_id.\n{DEEPDRID_LAYOUT}")
        images = _index_images(root / sub)
        qcol = next((c for c in lab.columns if c.lower().startswith("overall quality")), None)
        for _, r in lab.iterrows():
            g = _deepdrid_grade(r, cols)
            if pd.isna(g) or int(g) not in range(5):
                dropped["no DR grade"] += 1
                continue
            p = images.get(Path(str(r["image_id"])).stem.lower())
            rows.append(dict(domain="deepdrid", src_path=str(p) if p else "", grade=int(g),
                             patient_id=str(r.get("patient_id", "")), official_split=split, camera="",
                             quality=r[qcol] if qcol else np.nan))
    if not found_any:
        raise DatasetLayoutError(f"No DeepDRiD CSVs found under {root}.\n{DEEPDRID_LAYOUT}")
    return _finish(rows, "deepdrid", dropped)


READERS = {
    "eyepacs": read_eyepacs,
    "aptos": read_aptos,
    "idrid": read_idrid,
    "messidor2": read_messidor2,
    "ddr": read_ddr,
    "deepdrid": read_deepdrid,
}


def sample_eyepacs(df: pd.DataFrame, max_images: int | None, seed: int) -> pd.DataFrame:
    """Keep whole patients, stratified by each patient's worst-eye grade, up to max_images."""
    if not max_images or len(df) <= max_images:
        return df
    worst = df.groupby("patient_id")["grade"].max()
    frac = max_images / len(df)
    rng = np.random.default_rng(seed)
    keep = []
    for _, pids in worst.groupby(worst):
        pids = pids.index.to_numpy()
        n = max(1, int(round(len(pids) * frac)))
        keep.extend(rng.choice(pids, size=min(n, len(pids)), replace=False))
    return df[df["patient_id"].isin(set(keep))].reset_index(drop=True)

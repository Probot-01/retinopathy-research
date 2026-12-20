"""End-to-end test of the Day 1-3 pipeline on synthetic data."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synthetic  # noqa: E402
from netra import guard  # noqa: E402


def run(script: str, cfg: Path, *extra: str) -> subprocess.CompletedProcess:
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    return res


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    roots = synthetic.build(tmp / "raw")
    base = yaml.safe_load((ROOT / "config.yaml").read_text())
    base["raw_roots"] = {k: str(v) for k, v in roots.items()}
    base["work_dir"] = str(tmp / "work")
    base["manifest_dir"] = str(tmp / "data")
    base["preprocess"]["workers"] = 2
    base["preprocess"]["sizes"] = [128, 64]
    base["eyepacs_max_images"] = 30
    cfg = tmp / "config.yaml"
    cfg.write_text(yaml.safe_dump(base))
    for s in ["01_build_index.py", "02_preprocess.py", "03_dedupe.py", "04_make_splits.py"]:
        run(s, cfg)
    return tmp, cfg


def test_all_domains_read(pipeline):
    tmp, _ = pipeline
    idx = pd.read_csv(tmp / "work" / "index_raw.csv")
    assert set(idx["domain"]) == {"eyepacs", "aptos", "idrid", "messidor2", "ddr", "deepdrid"}
    assert idx["image_id"].is_unique
    assert (idx["domain"] == "eyepacs").sum() <= 30          # EyePACS cap applied
    assert (idx["domain"] == "messidor2").sum() == 20         # ungradable row dropped
    assert (idx["domain"] == "ddr").sum() == 19               # two label-5 rows dropped
    assert idx["grade"].between(0, 4).all()


def test_images_written_square(pipeline):
    tmp, _ = pipeline
    proc = pd.read_csv(tmp / "work" / "index_processed.csv")
    assert proc["ok"].all()
    import cv2
    img = cv2.imread(str(tmp / "work" / proc.loc[0, "path_128"]))
    assert img.shape[:2] == (128, 128)


def test_duplicates_handled(pipeline):
    tmp, _ = pipeline
    dd = pd.read_csv(tmp / "work" / "index_dedup.csv").set_index("image_id")
    # Same image, same label: one survives.
    assert dd.loc[["aptos__all__aptos_0", "aptos__all__aptos_dup"], "keep"].sum() == 1
    # Same image, conflicting labels: both dropped.
    assert not dd.loc["aptos__all__aptos_1", "keep"]
    assert not dd.loc["aptos__all__aptos_conf", "keep"]
    # Cross-dataset duplicate (APTOS_5 == IDRiD test 001, same grade 0): official test copy kept.
    assert dd.loc["idrid__test__IDRiD_001", "keep"]
    assert not dd.loc["aptos__all__aptos_5", "keep"]


def test_splits_patient_level_and_official_test(pipeline):
    tmp, _ = pipeline
    man = pd.read_csv(tmp / "data" / "manifest.csv", dtype={"patient_id": str}, keep_default_na=False)
    assert set(man["split"]) == {"train", "cal", "test"}
    with_pid = man[man["patient_id"] != ""]
    assert (with_pid.groupby(["domain", "patient_id"])["split"].nunique() == 1).all()
    idrid = man[man["domain"] == "idrid"]
    assert (idrid.loc[idrid["official_split"] == "test", "split"] == "test").all()
    assert (idrid.loc[idrid["official_split"] == "train", "split"] != "test").all()
    assert (man["referable"] == (man["grade"] >= 2).astype(int)).all()


def test_manifest_frozen(pipeline):
    tmp, cfg = pipeline
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "04_make_splits.py"), "--config", str(cfg)],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "frozen" in (res.stdout + res.stderr)


def test_guard_blocks_test_split(pipeline):
    tmp, _ = pipeline
    man, h = tmp / "data" / "manifest.csv", tmp / "data" / "manifest.sha256"
    dev = guard.load_split("train", "cal", path=man, hash_path=h)
    assert len(dev) > 0 and "test" not in set(dev["split"])
    with pytest.raises(guard.TestSetAccessError):
        guard.load_split("test", path=man, hash_path=h)


def test_guard_detects_edited_manifest(pipeline, tmp_path):
    tmp, _ = pipeline
    man, h = tmp_path / "manifest.csv", tmp_path / "manifest.sha256"
    man.write_text((tmp / "data" / "manifest.csv").read_text() + "\n")
    h.write_text((tmp / "data" / "manifest.sha256").read_text())
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        guard.load_split("train", path=man, hash_path=h)


def test_different_eyes_not_chained(tmp_path):
    """Same pHash but different vessel detail must not be linked (the chaining bug)."""
    import cv2
    import numpy as np
    from netra import dedupe
    rng = np.random.default_rng(0)
    paths = []
    for i in range(3):
        img = np.zeros((256, 256, 3), np.uint8)
        cv2.circle(img, (128, 128), 110, (40, 120, 200), -1)
        noise = (rng.normal(0, 25, (256, 256)) * (img[:, :, 1] > 0)).astype(np.int16)
        img[:, :, 1] = np.clip(img[:, :, 1].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        p = tmp_path / f"{i}.jpg"; cv2.imwrite(str(p), img); paths.append(str(p))
    shifted = cv2.imread(paths[0]); cv2.imwrite(str(tmp_path / "dup.jpg"), cv2.resize(shifted, (300, 300)))
    paths.append(str(tmp_path / "dup.jpg"))
    conf = dedupe.thumbnail_confirm(paths, 0.8)
    assert conf(0, 3) and not conf(0, 1) and not conf(1, 2)
    ids = dedupe.cluster_duplicates(["0" * 16] * 4, 4, conf)
    assert ids[0] == ids[3] and len(set(ids)) == 3

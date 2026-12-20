"""Build tiny fake copies of all six dataset layouts for end-to-end tests."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def fundus(seed: int, size=(300, 400), border=True) -> np.ndarray:
    """A fundus-like image: a textured disc on black, unique per seed."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    noise = rng.integers(40, 200, (h // 10 + 1, w // 10 + 1, 3)).astype(np.uint8)
    tex = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), min(h, w) // 2 - (8 if border else 0), 255, -1)
    img[mask > 0] = tex[mask > 0]
    return img


def save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    assert ok
    buf.tofile(str(path))


def build(root: Path) -> dict[str, Path]:
    roots = {}
    seed = 0

    # EyePACS: 20 patients x 2 eyes.
    r = root / "eyepacs"
    lines = ["image,level"]
    for pid in range(1, 21):
        for eye in ("left", "right"):
            seed += 1
            save(r / "train" / f"{pid}_{eye}.jpeg", fundus(seed))
            lines.append(f"{pid}_{eye},{(pid + (eye == 'right')) % 5}")
    (r / "trainLabels.csv").write_text("\n".join(lines) + "\n")
    roots["eyepacs"] = r

    # APTOS: 30 images; aptos_dup is a resized copy of aptos_0 (same label),
    # aptos_conf is a copy of aptos_1 with a different label (conflict).
    r = root / "aptos"
    lines = ["id_code,diagnosis"]
    for i in range(30):
        seed += 1
        img = fundus(1000 + i)
        save(r / "train_images" / f"aptos_{i}.png", img)
        lines.append(f"aptos_{i},{i % 5}")
    save(r / "train_images" / "aptos_dup.png", cv2.resize(fundus(1000), (600, 450)))
    lines.append("aptos_dup,0")
    save(r / "train_images" / "aptos_conf.png", fundus(1001))
    lines.append("aptos_conf,4")
    (r / "train.csv").write_text("\n".join(lines) + "\n")
    roots["aptos"] = r

    # IDRiD: 15 train + 6 test; test numbering restarts at 001 like the real set.
    # One test image duplicates an APTOS image (cross-dataset duplicate).
    r = root / "idrid" / "B. Disease Grading"
    gt = r / "2. Groundtruths"
    gt.mkdir(parents=True)
    tr = ["Image name,Retinopathy grade,Risk of macular edema ,,,"]
    for i in range(1, 16):
        save(r / "1. Original Images" / "a. Training Set" / f"IDRiD_{i:03d}.jpg", fundus(2000 + i))
        tr.append(f"IDRiD_{i:03d},{i % 5},0,,,")
    (gt / "a. IDRiD_Disease Grading_Training Labels.csv").write_text("\n".join(tr) + "\n")
    te = ["Image name,Retinopathy grade,Risk of macular edema "]
    for i in range(1, 7):
        img = fundus(1005) if i == 1 else fundus(3000 + i)
        save(r / "1. Original Images" / "b. Testing Set" / f"IDRiD_{i:03d}.jpg", img)
        te.append(f"IDRiD_{i:03d},{0 if i == 1 else i % 5},0")
    (gt / "b. IDRiD_Disease Grading_Testing Labels.csv").write_text("\n".join(te) + "\n")
    roots["idrid"] = r

    # Messidor-2: 10 patients x 2 images; one ungradable row.
    r = root / "Messidor-2"
    lines = ["image_path,dr_grade,patient_id,gradable"]
    for pid in range(1, 11):
        for k in range(2):
            p = f"IMAGES/m{pid}_{k}.png"
            save(r / p, fundus(4000 + pid * 10 + k))
            lines.append(f"{p},{pid % 5},{pid},1")
    save(r / "IMAGES/bad.png", fundus(4999))
    lines.append("IMAGES/bad.png,0,99,0")
    (r / "eval_manifest.csv").write_text("\n".join(lines) + "\n")
    roots["messidor2"] = r

    # DDR: train/valid/test txt files; two label-5 (ungradable) rows.
    r = root / "DR_grading"
    for split, n in [("train", 12), ("valid", 4), ("test", 5)]:
        lines = []
        for i in range(n):
            name = f"{split}_{i}.jpg"
            save(r / split / name, fundus(5000 + hash((split, i)) % 10000))
            lines.append(f"{name} {5 if (split == 'train' and i < 2) else i % 5}")
        (r / f"{split}.txt").write_text("\n".join(lines) + "\n")
    roots["ddr"] = r

    # DeepDRiD: 6 patients x 2 eyes x 2 shots, train + validation.
    r = root / "regular_fundus_images"
    for split, sub, base in [("train", "regular-fundus-training", 6000), ("val", "regular-fundus-validation", 7000)]:
        rows = ["patient_id,image_id,image_path,left_eye_DR_Level,right_eye_DR_Level,patient_DR_Level,Overall quality"]
        for pid in range(1, 7):
            pid_s = f"{base // 1000}{pid:02d}"
            for eye, lvl in (("l", pid % 5), ("r", (pid + 1) % 5)):
                for shot in (1, 2):
                    iid = f"{pid_s}_{eye}{shot}"
                    save(r / sub / "Images" / pid_s / f"{iid}.jpg", fundus(base + pid * 10 + (eye == 'r') * 3 + shot))
                    left = lvl if eye == "l" else ""
                    right = lvl if eye == "r" else ""
                    rows.append(f"{pid_s},{iid},x,{left},{right},{max(pid % 5, (pid + 1) % 5)},1")
        (r / sub / f"{sub}.csv").write_text("\n".join(rows) + "\n")
    roots["deepdrid"] = r
    return roots

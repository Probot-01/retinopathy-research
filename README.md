# netrasetu-research

Research code for two papers built on NetraSetu:

1. **Camera-safe triage:** a guaranteed false-auto-clear rate for DR screening on
   cameras the model never saw.
2. **Quantum re-evaluation:** a controlled re-test of published quantum DR claims.

The plan is in the "NetraSetu research implementation plan" doc. This repo
currently covers **Phase 0-1 (Days 1-3): data download, cleaning and frozen
splits**. Training (Days 4-7) comes next.

## Setup (Windows, from this folder)

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy config.yaml config.local.yaml
```

Edit `config.local.yaml` and fill in `raw_roots` (and the IDRiD fallback).
A dataset left empty is skipped, so you can start with whatever you have.

## Run the data pipeline

```
python scripts/01_build_index.py    # read all datasets -> work/index_raw.csv
python scripts/02_preprocess.py     # crop, pad, resize to 512 and 384, pHash
python scripts/03_dedupe.py         # drop near-duplicates, log label conflicts
python scripts/04_make_splits.py    # patient-level splits -> data/manifest.csv
git add data/manifest.csv data/manifest.sha256 && git commit -m "Freeze splits"
```

`02_preprocess.py` can be stopped and re-run; it skips finished images.
`04_make_splits.py` refuses to overwrite a frozen manifest.

**Before any training run:** commit `PREREG_gate1.md` unchanged. Its commit time is
the pre-registration date.

## Expected raw layouts

| Key | Folder to point at | Must contain |
| --- | --- | --- |
| `eyepacs` | Kaggle diabetic-retinopathy-detection | `trainLabels.csv`, `train/*.jpeg` |
| `aptos` | Kaggle aptos2019-blindness-detection | `train.csv`, `train_images/*.png` |
| `idrid` | `B. Disease Grading` | `1. Original Images/{a. Training Set,b. Testing Set}`, `2. Groundtruths/*Labels.csv` |
| `messidor2` | NetraSetu `ml-pipeline/datasets/Messidor-2` | `eval_manifest.csv` (image_path, dr_grade, patient_id, gradable) + images |
| `ddr` | DDR `DR_grading` | `train.txt`, `valid.txt`, `test.txt` and image folders `train/`, `valid/`, `test/` |
| `deepdrid` | `regular_fundus_images` | `regular-fundus-training/regular-fundus-training.csv` (+ `-validation`) and `Images/` |

DDR and DeepDRiD layouts were written from their documentation, not from files on
disk. If a reader stops with a layout error, it prints what it expected; send that
message back and the reader gets adjusted.

## Rules baked into the code

- **Labels:** everything mapped to ICDR 0-4; referable = grade >= 2. DDR class 5
  and ungradable Messidor-2 rows are dropped and counted.
- **Duplicates:** 64-bit pHash, Hamming <= 4, within and across datasets. One
  image per cluster is kept (official test copy first); clusters with
  conflicting grades are dropped entirely.
- **Splits:** per dataset, grouped by patient (EyePACS `N_left/N_right`, Messidor-2,
  DeepDRiD), stratified by worst grade, 60/20/20. Official test splits (IDRiD, DDR,
  DeepDRiD validation) are kept as test.
- **Test lock:** `netra.guard.load_split("test")` raises unless called from
  `eval/final_eval.py`, which logs every call to `results/final_eval_log.txt`.
  The manifest's SHA-256 is checked on every load.

## Tests

```
python -m pytest -q
```

Builds tiny synthetic copies of all six layouts with planted duplicates, label
conflicts, ungradable rows and two-eye patients, and checks the whole pipeline.

## Gate 1 (Days 4-7)

Protocol and decision rule: `PREREG_gate1.md` (EyePACS and DDR deferred by Amendment 1).

1. Laptop: run scripts 01-04, then commit `data/manifest.csv` and `data/manifest.sha256`.
2. Laptop: `python scripts/06_pack_for_colab.py`, then upload `work/gate1_images_384.zip` to `MyDrive/netrasetu/`.
3. Colab (T4): open `colab/gate1.ipynb` and run it. `scripts/05_train_lodo.py --all` trains one model per
   held-out dataset and resumes after a disconnect.
4. `eval/final_eval.py --gate1` checks the sanity condition on source test splits first, then reads the
   targets once and writes `GATE1_result.md`.

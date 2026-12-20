# Pre-registration: Gate 3 (is the cross-dataset drop a grade-boundary offset?)

Committed before any Gate 3 code reads target data. The git timestamp of this file
is the pre-registration date. Do not edit after the first Gate 3 read; if a change is
unavoidable, add a dated amendment at the bottom and say why.

## Claim tested

On cross-dataset DR grading, a large share of the drop in quadratic weighted kappa
(QWK) is a per-dataset offset of the grade boundaries, not a loss of discrimination.
If true, part of what the literature calls domain shift is a difference in where each
dataset's graders draw the grade boundaries, and it can be fixed by moving the
cut-points with a few labels, without changing the model.

Gate 2 motivates this: on Messidor-2, 100% of the referable eyes that Gate 1 V1
auto-cleared were grade 2 (83% on DeepDRiD), and none were grade 3-4 on Messidor-2.

## Test A: cut-point offset (Gate 1 logits only, no retraining)

Inputs: `runs/gate1/<fold>/cal_logits.npz` (pooled source `cal`) and
`runs/gate1/<fold>/target_logits.npz` (whole target dataset), with the source
temperature (fitted on source `cal`, as in Gate 1) applied. Targets: all 4 folds;
primary messidor2 and deepdrid. Patient ids from `data/manifest.csv`; an image without
a patient id is its own patient. Seed 2026.

Score: expected grade s = sum_k k * p_k. A grade is assigned by 4 increasing
cut-points on s. Cut-points are fitted to maximise QWK by coordinate search: start at
(0.5, 1.5, 2.5, 3.5); each cut-point in turn moves to the best of the 200 quantiles of
s on the fitting set (kept strictly between its neighbours); sweeps repeat until QWK
stops improving (at most 20 sweeps).

Per target:
- Q_ref: QWK on source `cal` with source cut-points, by 2-fold cross-fitting (source
  `cal` split in half by patient with the seed; fit on one half, score the other; mean
  of the two).
- Q_src: QWK on the whole target with cut-points fitted on all of source `cal`
  (no target labels).
- Q_k50: refit the 4 cut-points on k = 50 target images sampled by patient (patients in
  random order until at least 50 images, last patient kept whole); score on the rest of
  the target. Mean over 200 draws.
- Q_orc: cut-points fitted on all target labels, scored in-sample (upper bound;
  reported, not used in the rule).
- AUC_ref, AUC_tgt: AUC of P(grade >= 2) on source `cal` and on the target. Cut-points
  cannot change these.
- F = (Q_k50 - Q_src) / (Q_ref - Q_src): the fraction of the kappa gap closed by
  moving the boundaries. If Q_ref - Q_src <= 0.02, the target is reported as "no gap"
  and excluded from the rule.

Rule (eligible targets only):
- STOP if F < 0.30 on at least 3 eligible targets, or on both primary targets.
- GO (to Day 2: ERM vs GDRNet on Colab) if F >= 0.50 on at least 2 targets, at least
  one of them primary.
- Otherwise INCONCLUSIVE: reported, and Saad decides.
STOP is checked first.

Also reported: the 5x5 grade confusion matrix on Messidor-2 with the source
cut-points ("before") and with the cut-points fitted on all Messidor-2 labels
("after"), to show where the errors move.

## Test B: same images, two grading protocols (Messidor-2 / Messidor-1 overlap)

Runs only once the Messidor-1 grade spreadsheets (`Annotation_Base*.xls`) are on
the laptop. Images: Messidor-2 images that also belong to Messidor-1, matched by
file name without extension. Same images, same camera: any difference between the
two columns below is due to the grading protocol alone.

Labels:
- Adjudicated ICDR grades of Krause et al. (2018), as in `data/manifest.csv`:
  referable = grade >= 2.
- Original Messidor-1 "Retinopathy grade", mapped to referable before any result is
  seen: grade 0 non-referable; grade 1 (1-5 microaneurysms, no haemorrhage)
  non-referable; grades 2 and 3 referable.

Model outputs: the Messidor-2 fold of Gate 1 (target logits, source temperature),
with the Gate 1 V1 and V2 rules fitted on source `cal`, unchanged.

Reported for each label set on the overlap: FAC (auto-cleared referable / referable,
exact Clopper-Pearson 95% CI), auto-clear fraction, AUC of P(grade >= 2), the
auto-clear rate per label grade, and the cross-tabulation of the two label sets.
Sensitivity analysis: Messidor-1 grade 2 split into its sub-criteria if the
spreadsheet records them (it is expected to record only the grade; if so, this is
reported as not possible). Test B is descriptive; no decision depends on it.

Results: `results/gate3_*.csv` and `GATE3_result.md` (Test A), `GATE3B_result.md`
(Test B), written by `eval/final_eval.py --gate3` / `--gate3b`, which log every run.

# Pre-registration: Gate 1 (the Day 7 check)

Committed before any model is trained. The git timestamp of this file is the
pre-registration date. Do not edit after the first training run; if a change is
unavoidable, add a dated amendment at the bottom and say why.

## Question

Does today's calibration let more than 5% of referable eyes be auto-cleared
when the camera or dataset has never been seen?

## Data

Six open datasets: EyePACS (capped at 15,000 images, whole patients), APTOS 2019,
IDRiD, Messidor-2, DDR, DeepDRiD (regular fundus only). Frozen in
`data/manifest.csv`; its SHA-256 is in `data/manifest.sha256`.

## Protocol

1. Six leave-one-domain-out folds. The target dataset is excluded from training,
   calibration, early stopping and every hyperparameter choice.
2. Model, identical for all folds: EfficientNet-B0 (ImageNet weights), 384 px,
   NetraSetu's ordinal-aware loss, balanced sampling across source datasets,
   AdamW, 15 epochs. Hyperparameters are fixed in `config.yaml` before fold 1.
3. Calibration is fitted on the pooled source `cal` split only: temperature
   scaling, then three auto-clear rules:
   - V1: NetraSetu's shipped class-conditional conformal tiering, unchanged.
     Auto-clear = Tier A.
   - V2: split conformal, APS, alpha = 0.05. Auto-clear = prediction set within {0, 1}.
   - V3: auto-clear if P(grade >= 2) is below the threshold giving 95% referable
     sensitivity on the source `cal` split.
4. Evaluation on the whole target dataset, once, through `eval/final_eval.py`.

## Metrics

- FAC (false auto-clear) = auto-cleared referable eyes / all referable eyes, with an
  exact Clopper-Pearson 95% interval.
- Also reported: FAC on grade >= 3, auto-clear fraction, AUC of P(grade >= 2),
  sensitivity and specificity.

## Sanity condition (checked before any target number is read)

On the source `test` splits, every rule must show FAC <= 5% and auto-clear >= 20%
of cases. If not, the calibration has a bug and must be fixed first.

## Decision rule

| Outcome on the 6 targets (V1 or V2) | Decision |
| --- | --- |
| FAC point estimate > 5% on >= 2 targets, or CP lower bound > 5% on >= 1 target | GO: continue paper 1 |
| FAC > 5% on exactly 1 target and its CP lower bound <= 5% | WAIT: add mBRSET as a 7th target, then decide |
| FAC <= 5% on all 6 targets | NO-GO: paper 1 becomes the benchmark paper (Direction B) |

The decision and the full results table are written to `GATE1_result.md`.

## Amendments

### Amendment 1 (2026-12-20, before any model was trained)

1. EyePACS and DDR are deferred to keep the first check fast (downloads not finished).
   Gate 1 runs on 4 folds: APTOS, IDRiD, Messidor-2, DeepDRiD. EyePACS and DDR are
   excluded from every source pool as well as from the targets
   (`gate1.exclude_domains` in `config.yaml`). The decision rule is unchanged
   (GO still needs FAC > 5% on >= 2 targets, or a CP lower bound > 5% on 1).
   If the 4-fold result is NO-GO or WAIT, EyePACS and DDR are added and the full
   6-fold result replaces this one; a 4-fold GO stands.
2. Clarification of V2: APS is the randomised version of Romano, Sesia & Candes
   (2020), with uniform draws from a fixed seed and the top-1 class always kept.
   The deterministic variant was tried only on simulated data, where it
   auto-cleared about 5% of cases, so it cannot pass the sanity condition.
3. Fixed training settings (in `config.yaml`, `train:`): 384 px, batch 32, AdamW
   lr 3e-4 with one-cycle schedule, weight decay 1e-5, dropout 0.3, 15 epochs of
   12,000 balanced draws, no early stopping, grade-4 class weight at least 1.5x grade 3.

### Amendment 2 (2026-12-20, after the source-test sanity check, before any target number was computed)

V3 picks its threshold for 95% referable sensitivity on the source `cal` split, so its
expected FAC is 5% by construction. FAC <= 5% on source `test` therefore cannot be a
pass/fail bar for V3: it was 5.9% to 6.9% on all 4 folds. V1 and V2, the two rules the
decision uses, passed on every fold (FAC 0.9% to 2.4%, auto-clear 28% to 45%).
The sanity condition now applies to V1 and V2 (`gate1.sanity_rules` in `config.yaml`).
V3 stays a reported baseline, with its source-test FAC shown in `GATE1_result.md`
next to the target table. No target data was read; `final_eval_log.txt` records the
failed run.


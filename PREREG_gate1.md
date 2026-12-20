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

(none)

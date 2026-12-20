# Pre-registration: Gate 2 (recalibrating auto-clear at a new site)

Committed before any Gate 2 code reads target data. The git timestamp of this file
is the pre-registration date. Do not edit after the first Gate 2 read; if a change is
unavoidable, add a dated amendment at the bottom and say why.

## Background

Gate 1 (`GATE1_result.md`, 4 folds) was GO. With the rules calibrated on the source
datasets only, V1 and V2 auto-cleared more than 5% of referable eyes on Messidor-2
(V1 10.6%, V2 7.3%) and DeepDRiD (V1 6.0%, V2 5.5%).

## Question

With k labelled images from a new site, can auto-clear be recalibrated so that false
auto-clear (FAC) is at most 5% while at least 20% of cases are still auto-cleared?
And can a smarter labelling scheme get there with fewer labels?

## Inputs

The Gate 1 fold models' cached logits only: `runs/gate1/<fold>/cal_logits.npz`
(pooled source `cal`) and `runs/gate1/<fold>/target_logits.npz` (the whole target
dataset). No retraining. Patient ids come from `data/manifest.csv`; an image without
a patient id is its own patient.

## Targets

- Primary: messidor2, deepdrid (failed Gate 1).
- Secondary: aptos, idrid (reported; they must not get worse, but no rule applies).

## Protocol

k in {50, 100, 200, 300}; 200 random draws per (target, k, method); seed 2026.
Each draw selects patients from the target dataset as site-cal (all of a patient's
images go together). Every other image of that site is site-eval. All metrics are
computed on site-eval. For M1, patients are taken in random order until site-cal
holds at least k images (the last patient is kept whole).

All methods start from the fold model's softmax at the temperature fitted on source
`cal`. P = P(grade >= 2). alpha = 0.05.

- **M0**: Gate 1 V1, source-only, no site labels. Reference.
- **M1** (site class-conditional conformal): among referable site-cal images, n_r =
  their count and thr = the floor(alpha * (n_r + 1))-th smallest P; thr = 0 (nothing
  auto-cleared) if that rank is < 1. Auto-clear if P < thr.
- **M2** (weighted conformal, Tibshirani et al. 2019): a logistic-regression domain
  classifier on log-softmax features, source `cal` vs all site images (unlabelled),
  gives likelihood ratios w(x). Weighted class-conditional threshold on the source
  referable `cal` scores. Uses no site labels.
- **M3** (ours: propensity-enriched labelling + weighted class-conditional conformal):
  each patient is labelled with Poisson sampling, inclusion probability
  q = min(1, c * pi), pi = 0.2 + 0.8 * P_max(patient), with c chosen so that the
  expected number of labelled images is k. Referable site-cal images get weight 1/q.

Weighted class-conditional threshold (M2, M3): sort the referable calibration scores
s_1 <= ... <= s_n with weights w_i; the test point's weight w_t is the mean weight
(of site images for M2, of the labelled referable images for M3). With
p_i = w_i / (sum w + w_t), thr = s_r for the largest r with p_1 + ... + p_r <= alpha;
thr = 0 if no such r. With equal weights this is exactly M1's threshold.

## Metrics per (target, k, method)

Mean FAC over draws with a Monte-Carlo 95% CI (mean +/- 1.96 sd / sqrt(draws));
fraction of draws with FAC > 5%; median auto-clear fraction; mean number of
referable images labelled. M0 and M2 use no labels, so they are computed once per
draw on the same site-eval as M1.

## Decision rule (primary targets; both must agree)

- VALID(method, k): mean FAC <= 5% and upper MC CI bound <= 5.5%.
- USEFUL(method, k): median auto-clear >= 20%.
- k1 = smallest k where M1 is VALID and USEFUL; k3 likewise for M3 (if none, infinity).

| Outcome | Decision |
| --- | --- |
| PASS-METHOD: on both primary targets, k3 <= k1 / 2 (when k1 is infinity, k3 <= 150) | Paper 1 becomes a method paper |
| PASS-BUDGET: M1 or M3 is VALID and USEFUL at some k <= 300 on both, but PASS-METHOD fails | Paper 1 is a benchmark paper with a label-budget curve |
| FAIL: neither M1 nor M3 is VALID and USEFUL at any k <= 300 on either primary target | Negative result; test k up to 1000 |

Any other pattern (one primary target passes, the other does not) is reported as
MIXED and decided by Saad before any further read.

## Label check (Messidor-2)

FAC of M0 split by true grade (2 vs 3 vs 4), and the share of auto-cleared referable
eyes that are grade 2. If more than 80% are grade 2, the paper must discuss a
grading-protocol shift at the grade 1/2 boundary (Messidor-2 uses the adjudicated
grades of Krause et al. 2018).

Results: `results/gate2_table.csv` and `GATE2_result.md`, written by
`eval/final_eval.py --gate2`, which logs every run.

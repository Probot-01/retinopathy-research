# Gate 1 result

Evaluated 2026-12-20 by eval/final_eval.py.

**Decision (V1 or V2, per PREREG_gate1.md): GO**

Per rule: V1 GO, V2 GO, V3 GO

## False auto-clear on each unseen target (95% Clopper-Pearson)

| target    | V1                           | V2                          | V3                             | auto_clear_V1   | auto_clear_V2   | auto_clear_V3   |   AUC |
|:----------|:-----------------------------|:----------------------------|:-------------------------------|:----------------|:----------------|:----------------|------:|
| aptos     | 0.4% [0.1%, 0.9%] (5/1346)   | 0.4% [0.2%, 1.0%] (6/1346)  | 1.4% [0.9%, 2.2%] (19/1346)    | 23%             | 29%             | 44%             | 0.955 |
| deepdrid  | 6.0% [4.4%, 8.1%] (42/696)   | 5.5% [3.9%, 7.4%] (38/696)  | 15.7% [13.0%, 18.6%] (109/696) | 38%             | 35%             | 53%             | 0.919 |
| idrid     | 1.6% [0.5%, 3.6%] (5/317)    | 1.6% [0.5%, 3.6%] (5/317)   | 7.6% [4.9%, 11.1%] (24/317)    | 15%             | 21%             | 34%             | 0.947 |
| messidor2 | 10.6% [7.9%, 13.8%] (48/453) | 7.3% [5.1%, 10.1%] (33/453) | 28.3% [24.2%, 32.6%] (128/453) | 51%             | 43%             | 73%             | 0.888 |

## Sanity (source test)

The condition (FAC <= 5%, auto-clear >= 20%) gates V1, V2 and passed on every fold. Other rules are shown for reference (Amendment 2 in PREREG_gate1.md). Full table: gate1_sanity.csv in the results folder.

| fold      | FAC V1   | FAC V2   | FAC V3   | auto_clear V1   | auto_clear V2   | auto_clear V3   |
|:----------|:---------|:---------|:---------|:----------------|:----------------|:----------------|
| aptos     | 0.9%     | 2.1%     | 6.9%     | 28%             | 38%             | 51%             |
| deepdrid  | 1.7%     | 2.4%     | 5.9%     | 44%             | 45%             | 56%             |
| idrid     | 1.9%     | 1.1%     | 6.3%     | 44%             | 44%             | 58%             |
| messidor2 | 2.1%     | 1.4%     | 6.8%     | 43%             | 40%             | 54%             |

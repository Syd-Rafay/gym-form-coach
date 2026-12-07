# TASK 16 — Report-Only Comparison: Variant D (`class_weight='balanced'`) vs Variant E (`class_weight=None`)

> **Important:** No final model was selected or fitted from this comparison. Per instructions, this report states the observed numbers without interpreting them as confirming the hypothesis either way.

## 1. Setup

- **Feature set (`15` features, identical to Variant D):** `arm`, `min_elbow_angle`, `max_elbow_angle`, `rom_elbow_angle`, `mean_elbow_angle`, `std_elbow_angle`, `max_upper_arm_dev`, `mean_upper_arm_dev`, `std_upper_arm_dev`, `max_wrist_lateral_dev`, `mean_wrist_lateral_dev`, `min_contra_elbow_angle`, `max_contra_elbow_angle`, `mean_contra_elbow_angle`, `max_contra_upper_arm_dev`.
- **Single change in Variant E:** `class_weight=None` instead of `class_weight='balanced'`. Same `SimpleImputer(strategy='median')`, `StandardScaler()`, `LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)`, and inner-LOSO macro-F1 tuning of `C`.

## 2. Variant E Leave-One-Session-Out Results

Confusion matrix class order: `[good, elbow, hip_swing, spine_shoulder]` (rows = true, cols = predicted). Balanced accuracy = mean of per-class recalls across classes present in that fold.

| Held-out / Pool | `n` (rows / uniq reps per class: `good`, `elbow`, `hip`, `spine`) | Absent classes | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `original` | `367` (`200/100`, `60/30`, `57/29`, `50/30`) | none | `1.0` | 0.545 | 0.586 | 0.318 | `1.000 / 0.150 / 0.000 / 0.120` | `[[200,0,0,0],[43,9,6,2],[56,0,0,1],[42,0,2,6]]` |
| `suffix_1` | `66` (`10/5`, `20/10`, `20/10`, `16/10`) | none | `50.0` | 0.303 | 0.833 | 0.806 | `0.600 / 1.000 / 0.750 / 0.875` | `[[6,0,4,0],[0,20,0,0],[0,0,15,5],[0,0,2,14]]` |
| `IMG_0740` | `39` (`10/5`, `10/5`, `9/5`, `10/5`) | none | `50.0` | 0.256 | 0.513 | 0.514 | `0.500 / 1.000 / 0.556 / 0.000` | `[[5,5,0,0],[0,10,0,0],[1,3,5,0],[0,5,5,0]]` |
| `IMG_0733` | `20` (`0/0`, `0/0`, `10/5`, `10/5`) | `good`, `elbow` | `1.0` | 0.500 | 0.600 | 0.600 | `— / — / 0.600 / 0.600` | `[[0,0,0,0],[0,0,0,0],[3,1,6,0],[0,0,4,6]]` |
| **Pooled 3 phone** | `125` (`20`, `30`, `39`, `36`) | none | — | 0.312 | 0.696 | 0.693 | `0.550 / 1.000 / 0.667 / 0.556` | `[[11,5,4,0],[0,30,0,0],[4,4,26,5],[0,5,11,20]]` |
| **Pooled all 4** | `492` (`220`, `90`, `96`, `86`) | none | — | 0.447 | 0.614 | 0.491 | `0.959 / 0.433 / 0.271 / 0.302` | `[[211,5,4,0],[43,39,6,2],[60,4,26,6],[42,5,13,26]]` |

## 3. Side-by-Side: Variant D (`'balanced'`) vs Variant E (`None`) on Phone Sessions & `"good"` Recall

| Scope | D `C` | E `C` | D `"good"` recall | E `"good"` recall | D Acc | E Acc | D Bal. Acc | E Bal. Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `suffix_1` | `50.0` | `50.0` | `0.500` (`5/10`) | `0.600` (`6/10`) | `0.833` | `0.833` | `0.797` | `0.806` |
| `IMG_0740` | `50.0` | `50.0` | `0.500` (`5/10`) | `0.500` (`5/10`) | `0.513` | `0.513` | `0.514` | `0.514` |
| `IMG_0733` (`good` absent) | `0.5` | `1.0` | `—` (`absent`) | `—` (`absent`) | `0.700` | `0.600` | `0.700` | `0.600` |
| **Pooled 3 phone** | — | — | `0.500` (`10/20`) | `0.550` (`11/20`) | `0.712` | `0.696` | `0.701` | `0.693` |

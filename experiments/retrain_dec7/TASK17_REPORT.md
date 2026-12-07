# TASK 17 — Report-Only Comparison: Variant D (15 features) vs Variant F (18 features: D + `*_torso_dev`)

> **Important:** No final model was selected or fitted from this comparison. Per instructions, this report states the observed numbers without interpreting them as confirming the hypothesis either way.

## 1. Setup

- **Variant F (`18` features):** Variant D's `15` features plus `max_torso_dev`, `mean_torso_dev`, `std_torso_dev` (`22` original features minus `duration_sec`, `rep_frames_count`, `max_shoulder_tilt`, `mean_shoulder_tilt`).
- **Recipe (identical to Variant D):** `SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(solver='lbfgs', C=..., class_weight='balanced', max_iter=1000, random_state=42)`, with `C` tuned inside each training fold via inner `LeaveOneGroupOut` macro-F1.

## 2. Variant F Leave-One-Session-Out Results

Confusion matrix class order: `[good, elbow, hip_swing, spine_shoulder]` (rows = true, cols = predicted). Balanced accuracy = mean of per-class recalls across classes present in that fold.

| Held-out / Pool | `n` (rows / uniq reps: `good`, `elbow`, `hip`, `spine`) | Absent classes | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `original` | `367` (`200/100`, `60/30`, `57/29`, `50/30`) | none | `0.05` | 0.545 | 0.569 | 0.293 | `1.000 / 0.033 / 0.000 / 0.140` | `[[200,0,0,0],[46,2,12,0],[56,0,0,1],[42,0,1,7]]` |
| `suffix_1` | `66` (`10/5`, `20/10`, `20/10`, `16/10`) | none | `50.0` | 0.303 | 0.803 | 0.788 | `0.600 / 1.000 / 0.550 / 1.000` | `[[6,0,4,0],[0,20,0,0],[0,2,11,7],[0,0,0,16]]` |
| `IMG_0740` | `39` (`10/5`, `10/5`, `9/5`, `10/5`) | none | `10.0` | 0.256 | 0.333 | 0.325 | `0.200 / 1.000 / 0.000 / 0.100` | `[[2,8,0,0],[0,10,0,0],[1,8,0,0],[2,5,2,1]]` |
| `IMG_0733` | `20` (`0/0`, `0/0`, `10/5`, `10/5`) | `good`, `elbow` | `2.0` | 0.500 | 0.700 | 0.700 | `— / — / 0.800 / 0.600` | `[[0,0,0,0],[0,0,0,0],[1,1,8,0],[0,0,4,6]]` |
| **Pooled 3 phone** | `125` (`20`, `30`, `39`, `36`) | none | — | 0.312 | 0.640 | 0.632 | `0.400 / 1.000 / 0.487 / 0.639` | `[[8,8,4,0],[0,30,0,0],[2,11,19,7],[2,5,6,23]]` |
| **Pooled all 4** | `492` (`220`, `90`, `96`, `86`) | none | — | 0.447 | 0.587 | 0.462 | `0.945 / 0.356 / 0.198 / 0.349` | `[[208,8,4,0],[46,32,12,0],[58,11,19,8],[44,5,7,30]]` |

## 3. Side-by-Side: Variant D (15 features) vs Variant F (18 features) on Phone Sessions

| Phone Scope | D `C` | F `C` | D `hip_swing` recall | F `hip_swing` recall | D `good` recall | F `good` recall | D `elbow` / `spine` recall | F `elbow` / `spine` recall | D Acc | F Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `suffix_1` | `50.0` | `50.0` | `0.750` (`15/20`) | `0.550` (`11/20`) | `0.500` (`5/10`) | `0.600` (`6/10`) | `1.000` / `0.938` | `1.000` / `1.000` | `0.833` | `0.803` |
| `IMG_0740` | `50.0` | `10.0` | `0.556` (`5/9`) | `0.000` (`0/9`) | `0.500` (`5/10`) | `0.200` (`2/10`) | `1.000` / `0.000` | `1.000` / `0.100` | `0.513` | `0.333` |
| `IMG_0733` (`good`, `elbow` absent) | `0.5` | `2.0` | `0.700` (`7/10`) | `0.800` (`8/10`) | `—` | `—` | `—` / `0.700` | `—` / `0.600` | `0.700` | `0.700` |
| **Pooled 3 phone** | — | — | `0.692` (`27/39`) | `0.487` (`19/39`) | `0.500` (`10/20`) | `0.400` (`8/20`) | `1.000` / `0.611` | `1.000` / `0.639` | `0.712` | `0.640` |

# TASK 13 — Report-Only Feature Ablation Study (CSV-Only LOSO)

> **Important methodological warning:** No final model was picked or fitted from these variants. **Choosing a variant from these 4 folds would be tuning on the evaluation.**

## 1. Declared Variants (Fixed in Advance)

- **A (`22` features):** All 22 original model features (`arm`, 20 kinematic/angle features, `duration_sec`, `rep_frames_count`).
- **B (`19` features):** A without torso-lean features (`max_torso_dev`, `mean_torso_dev`, `std_torso_dev`).
- **C (`17` features):** B without `duration_sec`, `rep_frames_count`.
- **D (`15` features):** C without `max_shoulder_tilt`, `mean_shoulder_tilt`.

Recipe: `SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(solver='lbfgs', class_weight='balanced', max_iter=1000, random_state=42)`, with `C` tuned inside each fold's 3 training sessions via deterministic inner `LeaveOneGroupOut` macro-F1.

## 2. Session Composition & Absent Classes

Confusion matrix class order: `[good, elbow, hip_swing, spine_shoulder]` (rows = true, cols = predicted).

- `original` (`367` rows, `189` unique reps): `good` `200 / 100`, `elbow` `60 / 30`, `hip_swing` `57 / 29`, `spine_shoulder` `50 / 30` (absent: none; majority class: `good`, baseline = `0.545`).
- `suffix_1` (`66` rows, `35` unique reps): `good` `10 / 5`, `elbow` `20 / 10`, `hip_swing` `20 / 10`, `spine_shoulder` `16 / 10` (absent: none; majority class: `elbow` & `hip_swing` tied at `20`, baseline = `0.303`).
- `IMG_0740` (`39` rows, `20` unique reps): `good` `10 / 5`, `elbow` `10 / 5`, `hip_swing` `9 / 5`, `spine_shoulder` `10 / 5` (absent: none; majority class: `good` / `elbow` / `spine_shoulder` tied at `10`, baseline = `0.256`).
- `IMG_0733` (`20` rows, `10` unique reps): `good` `0 / 0`, `elbow` `0 / 0`, `hip_swing` `10 / 5`, `spine_shoulder` `10 / 5` (**absent classes: `good`, `elbow`**; majority class: `hip_swing` & `spine_shoulder` tied at `10`, baseline = `0.500`).
- **Pooled 3 phone sessions (`125` rows):** `good` `20`, `elbow` `30`, `hip_swing` `39`, `spine_shoulder` `36` (majority class: `hip_swing`, baseline = `0.312`).
- **Pooled all 4 folds (`492` rows):** `good` `220`, `elbow` `90`, `hip_swing` `96`, `spine_shoulder` `86` (majority class: `good`, baseline = `0.447`).

## 3. Leave-One-Session-Out Results (Variants A, B, C, D)

*Balanced accuracy = mean of per-class recalls across classes present in that fold.*

### Variant A (`22` features)
| Held-out / Pool | `n` | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `original` | 367 | `0.01` | 0.545 | 0.561 | 0.277 | `1.000 / 0.017 / 0.053 / 0.040` | `[[200,0,0,0],[53,1,6,0],[54,0,3,0],[47,0,1,2]]` |
| `suffix_1` | 66 | `50.0` | 0.303 | 0.545 | 0.466 | `0.100 / 0.750 / 0.950 / 0.062` | `[[1,0,9,0],[0,15,5,0],[0,1,19,0],[0,0,15,1]]` |
| `IMG_0740` | 39 | `0.5` | 0.256 | 0.359 | 0.350 | `0.300 / 1.000 / 0.000 / 0.100` | `[[3,7,0,0],[0,10,0,0],[0,9,0,0],[0,7,2,1]]` |
| `IMG_0733` (`good`, `elbow` absent) | 20 | `0.01` | 0.500 | 0.400 | 0.400 | `— / — / 0.200 / 0.600` | `[[0,0,0,0],[0,0,0,0],[5,3,2,0],[4,0,0,6]]` |
| **Pooled 3 phone** | 125 | — | 0.312 | 0.464 | 0.449 | `0.200 / 0.833 / 0.538 / 0.222` | `[[4,7,9,0],[0,25,5,0],[5,13,21,0],[4,7,17,8]]` |
| **Pooled all 4** | 492 | — | 0.447 | 0.537 | 0.396 | `0.927 / 0.289 / 0.250 / 0.116` | `[[204,7,9,0],[53,26,11,0],[59,13,24,0],[51,7,18,10]]` |

### Variant B (`19` features — no `*_torso_dev`)
| Held-out / Pool | `n` | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `original` | 367 | `2.0` | 0.545 | 0.559 | 0.271 | `1.000 / 0.050 / 0.035 / 0.000` | `[[200,0,0,0],[38,3,19,0],[55,0,2,0],[47,0,3,0]]` |
| `suffix_1` | 66 | `50.0` | 0.303 | 0.621 | 0.519 | `0.000 / 1.000 / 0.950 / 0.125` | `[[0,0,10,0],[0,20,0,0],[0,1,19,0],[0,0,14,2]]` |
| `IMG_0740` | 39 | `0.05` | 0.256 | 0.487 | 0.489 | `0.300 / 1.000 / 0.556 / 0.100` | `[[3,7,0,0],[0,10,0,0],[1,2,5,1],[1,4,4,1]]` |
| `IMG_0733` (`good`, `elbow` absent) | 20 | `0.5` | 0.500 | 0.600 | 0.600 | `— / — / 0.200 / 1.000` | `[[0,0,0,0],[0,0,0,0],[7,1,2,0],[0,0,0,10]]` |
| **Pooled 3 phone** | 125 | — | 0.312 | 0.576 | 0.544 | `0.150 / 1.000 / 0.667 / 0.361` | `[[3,7,10,0],[0,30,0,0],[8,4,26,1],[1,4,18,13]]` |
| **Pooled all 4** | 492 | — | 0.447 | 0.563 | 0.433 | `0.923 / 0.367 / 0.292 / 0.151` | `[[203,7,10,0],[38,33,19,0],[63,4,28,1],[48,4,21,13]]` |

### Variant C (`17` features — B without `duration_sec`, `rep_frames_count`)
| Held-out / Pool | `n` | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `original` | 367 | `0.5` | 0.545 | 0.575 | 0.301 | `1.000 / 0.050 / 0.053 / 0.100` | `[[200,0,0,0],[51,3,3,3],[53,0,3,1],[44,0,1,5]]` |
| `suffix_1` | 66 | `50.0` | 0.303 | 0.667 | 0.591 | `0.300 / 1.000 / 1.000 / 0.062` | `[[3,0,7,0],[0,20,0,0],[0,0,20,0],[0,0,15,1]]` |
| `IMG_0740` | 39 | `50.0` | 0.256 | 0.513 | 0.514 | `0.500 / 1.000 / 0.556 / 0.000` | `[[5,5,0,0],[0,10,0,0],[0,3,5,1],[0,5,5,0]]` |
| `IMG_0733` (`good`, `elbow` absent) | 20 | `50.0` | 0.500 | 0.650 | 0.650 | `— / — / 0.300 / 1.000` | `[[0,0,0,0],[0,0,0,0],[4,2,3,1],[0,0,0,10]]` |
| **Pooled 3 phone** | 125 | — | 0.312 | 0.616 | 0.606 | `0.400 / 1.000 / 0.718 / 0.306` | `[[8,5,7,0],[0,30,0,0],[4,5,28,2],[0,5,20,11]]` |
| **Pooled all 4** | 492 | — | 0.447 | 0.585 | 0.455 | `0.945 / 0.367 / 0.323 / 0.186` | `[[208,5,7,0],[51,33,3,3],[57,5,31,3],[44,5,21,16]]` |

### Variant D (`15` features — C without `max_shoulder_tilt`, `mean_shoulder_tilt`)
| Held-out / Pool | `n` | Tuned `C` | Maj. Base | Acc | Bal. Acc | Per-class Recall (`good / elbow / hip / spine`) | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `original` | 367 | `0.5` | 0.545 | 0.572 | 0.295 | `1.000 / 0.100 / 0.000 / 0.080` | `[[200,0,0,0],[50,6,2,2],[56,0,0,1],[45,0,1,4]]` |
| `suffix_1` | 66 | `50.0` | 0.303 | 0.833 | 0.797 | `0.500 / 1.000 / 0.750 / 0.938` | `[[5,0,5,0],[0,20,0,0],[0,0,15,5],[0,0,1,15]]` |
| `IMG_0740` | 39 | `50.0` | 0.256 | 0.513 | 0.514 | `0.500 / 1.000 / 0.556 / 0.000` | `[[5,5,0,0],[0,10,0,0],[0,3,5,1],[0,5,5,0]]` |
| `IMG_0733` (`good`, `elbow` absent) | 20 | `0.5` | 0.500 | 0.700 | 0.700 | `— / — / 0.700 / 0.700` | `[[0,0,0,0],[0,0,0,0],[2,1,7,0],[0,0,3,7]]` |
| **Pooled 3 phone** | 125 | — | 0.312 | 0.712 | 0.701 | `0.500 / 1.000 / 0.692 / 0.611` | `[[10,5,5,0],[0,30,0,0],[2,4,27,6],[0,5,9,22]]` |
| **Pooled all 4** | 492 | — | 0.447 | 0.608 | 0.485 | `0.955 / 0.400 / 0.281 / 0.302` | `[[210,5,5,0],[50,36,2,2],[58,4,27,7],[45,5,10,26]]` |

## 4. Mean ± SD (and IQR) of Features Removed in C and D (Plus `duration_sec`)

| Session | Class (`rows/reps`) | `duration_sec` (`mean±sd`, IQR) | `rep_frames_count` (`mean±sd`, IQR) | `max_shoulder_tilt` (`mean±sd`, IQR) | `mean_shoulder_tilt` (`mean±sd`, IQR) |
| --- | --- | --- | --- | --- | --- |
| `original` | `good` (`200/100`) | `2.109±0.281` (`0.388`) | `127.3±16.8` (`23.3`) | `1.531±0.345` (`0.460`) | `0.672±0.208` (`0.300`) |
| `original` | `elbow` (`60/30`) | `1.619±0.343` (`0.367`) | `98.0±20.5` (`22.0`) | `1.208±0.263` (`0.290`) | `0.534±0.140` (`0.190`) |
| `original` | `hip_swing` (`57/29`) | `1.384±0.277` (`0.335`) | `83.7±16.6` (`20.0`) | `1.963±0.390` (`0.530`) | `1.025±0.286` (`0.420`) |
| `original` | `spine_shoulder` (`50/30`) | `1.440±0.363` (`0.325`) | `87.2±21.7` (`19.5`) | `1.088±0.562` (`0.722`) | `0.569±0.384` (`0.388`) |
| `suffix_1` | `good` (`10/5`) | `1.680±0.174` (`0.250`) | `101.8±10.4` (`15.0`) | `1.540±0.274` (`0.135`) | `0.737±0.116` (`0.083`) |
| `suffix_1` | `elbow` (`20/10`) | `1.646±0.235` (`0.338`) | `99.8±14.1` (`20.3`) | `3.513±0.466` (`0.459`) | `2.821±0.282` (`0.294`) |
| `suffix_1` | `hip_swing` (`20/10`) | `1.287±0.110` (`0.183`) | `78.2±6.6` (`11.0`) | `3.089±0.578` (`0.784`) | `2.090±0.639` (`1.233`) |
| `suffix_1` | `spine_shoulder` (`16/10`) | `1.481±0.216` (`0.267`) | `89.9±13.0` (`16.0`) | `2.587±0.368` (`0.576`) | `2.082±0.363` (`0.611`) |
| `IMG_0740` | `good` (`10/5`) | `2.194±0.484` (`0.545`) | `132.6±29.1` (`32.8`) | `1.182±0.233` (`0.267`) | `0.499±0.097` (`0.132`) |
| `IMG_0740` | `elbow` (`10/5`) | `2.447±0.645` (`0.513`) | `147.8±38.7` (`30.8`) | `2.201±0.369` (`0.683`) | `1.276±0.377` (`0.614`) |
| `IMG_0740` | `hip_swing` (`9/5`) | `1.858±0.514` (`0.383`) | `112.4±30.9` (`23.0`) | `1.588±0.497` (`0.753`) | `0.712±0.261` (`0.355`) |
| `IMG_0740` | `spine_shoulder` (`10/5`) | `2.550±0.391` (`0.429`) | `154.0±23.4` (`25.8`) | `1.916±0.535` (`0.750`) | `0.894±0.235` (`0.339`) |
| `IMG_0733` | `hip_swing` (`10/5`) | `1.834±0.341` (`0.412`) | `111.0±20.4` (`24.8`) | `1.195±0.200` (`0.282`) | `0.433±0.040` (`0.063`) |
| `IMG_0733` | `spine_shoulder` (`10/5`) | `2.332±0.590` (`0.471`) | `140.9±35.4` (`28.3`) | `0.979±0.382` (`0.300`) | `0.463±0.171` (`0.259`) |

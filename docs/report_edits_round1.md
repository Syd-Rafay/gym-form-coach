# Report Edits Round 1

Sections 1-6 to apply to docs/instructor_report.md.

---

## Section 1: Fix Test 3 DT failure note in Section 5.1 table

**Current text (line ~332):**
```
DT failed: 20 reps flagged as `elbow` (mean torso < 12.66° [not reproduced by script])
```

**Replace with:**
```
DT failed: 20 reps flagged as `elbow` (all 20 rows have mean_torso_dev 3.35°–4.03°, below the tree's 12.66° threshold)
```

---

## Section 2: Fix Test 4 torso claim in Section 6.1

**Current text (line ~349):**
```
Despite clean upright torso kinematics (peak torso sway < 14.6° [not reproduced by script]),
```

**Replace with:**
```
Despite mostly upright torso kinematics (max_torso_dev ranging 14.40°–14.77° across all 20 rows, mean 14.58°),
```

---

## Section 3: Fix Section 6.1 tempo range claim

**Current text (line ~347):**
```
the first 7 reps were performed at a brisk tempo (**1.02s to 1.59s per rep**).
```

**Replace with:**
```
the first 3 reps were the fastest (1.02s–1.59s per arm), and Reps 4–7 ranged from 1.63s to 1.74s.
```

---

## Section 4: Fix Section 6.1 recovery confidence claim

**Current text (line ~352):**
```
When the lifter naturally slowed down to a controlled pacing on Reps 8–10 (1.66s–1.89s), Logistic Regression recovered, predicting `good` with 87%–95% confidence [not reproduced by script].
```

**Replace with:**
```
On Reps 9–10 (1.66s–1.89s), LR predicted `good` with 87%–95% confidence. Rep 8 was borderline: the left arm (1.68s) was still predicted `hip_swing` at 49% confidence; the right arm (1.69s) flipped to `good` at 56%.
```

---

## Section 5: Fix Section 6.2 "7 hip_swing" note

**Current text (line ~385):**
```
falsely hallucinating 7 `hip_swing` flaws [not reproduced by script] on clean repetitions.
```

**Replace with:**
```
falsely predicting 7 `hip_swing` on 20 clean repetitions (reproduced: 20-feat LR on Test 2 → 13 good, 7 hip_swing).
```

---

## Section 6: Fix Section 6.2 coefficient claims (+2.69 and +2.03)

**Current text (line ~386):**
```
Under this hypothesis, the model increased its weights on `mean_shoulder_tilt` (+2.69 [not reproduced by script]) and lower `max_upper_arm_dev` (+2.03 [not reproduced by script]) to separate the training videos.
```

**Replace with:**
```
Running the 20-feature model shows the standardized coefficient on `mean_shoulder_tilt` for `hip_swing` rose from +0.476 (22-feat) to +0.727 (20-feat), and for `max_upper_arm_dev` on `elbow` from +0.762 to +1.023. The earlier figures +2.69 and +2.03 cited in draft notes are not reproduced and are removed.
```

---

## Section 7: Fix Section 7 Limitation 4 (Test 7 DT count)

**Current text (line ~403):**
```
causing the models to classify the reps as `elbow` (13/20 for LR, 18/20 for DT).
```

**Replace with:**
```
causing the models to classify the reps as `elbow` (13/20 for LR, 18/20 for DT with 2/20 as `good`).
```

---

## Section 8: Fix Test 8 table note

**Current text (line ~337):**
```
`hip_swing` (high torso sway ~15° [not reproduced by script])
```

**Replace with:**
```
`hip_swing` (high torso sway; max_torso_dev mean 14.91°, range 14.30°–15.38°)
```

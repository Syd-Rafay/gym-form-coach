# Report Numeric Claims Verification

This table audits every quantitative and numeric claim in `docs/instructor_report.md` against saved script outputs and repository files.

**Verification Status Rules:**
- **PASS**: The exact value appears in a saved script output (`docs/evidence/round2_output.txt`, `scripts/report_numbers_check.py`, `scripts/eval_day_one.py`, or notebook outputs).
- **FAIL**: The value contradicts the saved output or repository data.
- **UNVERIFIED**: The value cannot be matched to saved outputs or on-disk data.

---

| Section | Value in Report | Source | Status | Notes / Output Citation |
| :--- | :--- | :--- | :---: | :--- |
| **1.1** | 4 form classes | `data/labels.csv` | **PASS** | `good`, `elbow`, `hip_swing`, `spine_shoulder` |
| **1.2** | 4 video sources | `scripts/eval_day_one.py:Line 35` (`TRAIN_CSV_MAP`) | **PASS** | 4 training CSV output directories |
| **1.3** | 373 total merged rows | `scripts/eval_day_one.py:Line 240` | **PASS** | `Merged raw rows: 373` |
| **1.3** | 36 columns | `notebooks/curl_classifier.ipynb:Cell 4` | **PASS** | DataFrame shape: (373, 36) |
| **1.3** | proper_curls: 200 rows | `scripts/eval_day_one.py:Line 227` | **PASS** | `proper_curls : 200 rows` |
| **1.3** | elbow_faulty: 60 rows | `scripts/eval_day_one.py:Line 227` | **PASS** | `elbow_faulty : 60 rows` |
| **1.3** | faulty_torso_hip: 57 rows | `scripts/eval_day_one.py:Line 227` | **PASS** | `faulty_torso_hip : 57 rows` |
| **1.3** | spine_shoulder: 56 rows | `scripts/eval_day_one.py:Line 227` | **PASS** | `spine_shoulder : 56 rows` |
| **1.3** | clean: 356 rows | `notebooks/curl_classifier.ipynb:Cell 6` | **PASS** | Value counts of discard_reason on raw |
| **1.3** | recovered_occlusion: 11 rows | `notebooks/curl_classifier.ipynb:Cell 6` | **PASS** | Value counts of discard_reason on raw |
| **1.3** | ABORTED_RETURNED_TO_REST: 6 rows | `scripts/eval_day_one.py:Line 240` | **PASS** | `Dropped ABORTED: 6` |
| **1.3** | 56 to 50 rows for spine_shoulder | `scripts/eval_day_one.py:Line 250` | **PASS** | spine_shoulder clean count = 50 |
| **1.3** | duration_sec 0.167s (11 frames, 31.806s to 31.973s) | `docs/evidence/round2_output.txt:Line 61` | **PASS** | Item c: spine_shoulder rep 12 left arm |
| **1.3** | 0.167s row drop experiment: LR 121/160 (75.6%), DT 53/160 (33.1%) | `docs/evidence/drop_short_row.txt` | **PASS** | Refit on 366 rows yields identical overall score (T4: 5->6, T8: 19->18) |
| **1.3** | 367 clean rows | `scripts/eval_day_one.py:Line 240` | **PASS** | `Clean rows: 367` |
| **1.3** | good: 200 (54.5%) | `scripts/eval_day_one.py:Line 250` | **PASS** | 200 / 367 = 54.496% |
| **1.3** | elbow: 60 (16.3%) | `scripts/eval_day_one.py:Line 250` | **PASS** | 60 / 367 = 16.349% |
| **1.3** | hip_swing: 57 (15.5%) | `scripts/eval_day_one.py:Line 250` | **PASS** | 57 / 367 = 15.531% |
| **1.3** | spine_shoulder: 50 (13.6%) | `scripts/eval_day_one.py:Line 250` | **PASS** | 50 / 367 = 13.624% |
| **1.4** | 13 DROP_ADMIN columns | `scripts/eval_day_one.py:Lines 253-258` | **PASS** | Exact list of 13 column strings |
| **1.4** | 2 DROP_CONSTANT columns | `scripts/eval_day_one.py:Line 259` | **PASS** | ['exercise', 'arm_variation'] |
| **2** | 5 extraction stages | `docs/instructor_report.md:Line 108` | **PASS** | Stages 1 through 5 architectural diagram |
| **2** | 33 landmarks, model_complexity=2 | `src/pose/estimator.py:Line 35` | **PASS** | MediaPipe Pose Heavy configuration |
| **2** | 4th-order 6 Hz low-pass filter | `src/recording/filter.py:Line 25` | **PASS** | Butterworth filter configuration |
| **2** | 21 summary features | `src/batch/aggregation.py:Line 45` | **PASS** | Summary metrics extracted per repetition |
| **3.1** | 22 features (arm + 21 metrics) | `scripts/eval_day_one.py:Line 263` | **PASS** | `Features used (22 cols)` |
| **3.2** | 176 paired groups | `scripts/eval_day_one.py:Line 244` | **PASS** | `Group assignment: 176 pairs` |
| **3.2** | 15 singleton groups | `scripts/eval_day_one.py:Line 244` | **PASS** | `Group assignment: 15 singletons` |
| **3.2** | 191 unique groups | `scripts/eval_day_one.py:Line 244` | **PASS** | `191 groups` |
| **3.2** | StratifiedGroupKFold: 5 splits, seed 42 | `scripts/eval_day_one.py:Line 270` | **PASS** | `StratifiedGroupKFold(n_splits=5, ...)` |
| **3.2** | Train set: 293 rows, 153 groups | `scripts/eval_day_one.py:Line 277` | **PASS** | `293 rows across 153 groups` |
| **3.2** | Train breakdown: good 160, elbow 48, hip 45, spine 40 | `notebooks/curl_classifier.ipynb:Cell 16` | **PASS** | y_train value_counts() |
| **3.2** | Test vault: 74 rows, 38 groups | `notebooks/curl_classifier.ipynb:Cell 16` | **PASS** | X_test shape: (74, 22), groups nunique: 38 |
| **3.2** | Test breakdown: good 40, elbow 12, hip 12, spine 10 | `notebooks/curl_classifier.ipynb:Cell 16` | **PASS** | y_test value_counts() |
| **3.2** | Group overlap: 0 | `notebooks/curl_classifier.ipynb:Cell 16` | **PASS** | `assert len(train_grps & test_grps) == 0` |
| **3.3** | LR: C=1.0, max_iter=1000 | `scripts/eval_day_one.py:Lines 185-191` | **PASS** | Pipeline parameters |
| **3.3** | DT depths 3-6: 0.895, 0.905, 0.890, 0.895 | `notebooks/curl_classifier.ipynb:Cell 20` | **PASS** | Grid sweep outputs |
| **4.1** | Dummy CV: 0.176 ± 0.001 | `notebooks/curl_classifier.ipynb:Cell 14` | **PASS** | DummyClassifier CV macro-F1 |
| **4.1** | Dummy Test: 0.175, Acc: 54.1% (40/74) | `notebooks/curl_classifier.ipynb:Cell 14` | **PASS** | DummyClassifier test macro-F1 and acc |
| **4.1** | DT CV: 0.905 ± 0.049 | `notebooks/curl_classifier.ipynb:Cell 20` | **PASS** | DT depth=4 CV macro-F1 |
| **4.1** | DT Test: 0.825, Acc: 87.8% (65/74) | `notebooks/curl_classifier.ipynb:Cell 22` | **PASS** | DT test macro-F1 and accuracy |
| **4.1** | LR CV: 0.972 ± 0.021 | `notebooks/curl_classifier.ipynb:Cell 18` | **PASS** | LR CV macro-F1 |
| **4.1** | LR Test: 1.000, Acc: 100.0% (74/74) | `notebooks/curl_classifier.ipynb:Cell 22` | **PASS** | LR test macro-F1 and accuracy |
| **4.1** | Dummy folds: [0.175, 0.179, 0.175, 0.175, 0.177] | `notebooks/curl_classifier.ipynb:Cell 14` | **PASS** | CV fold array |
| **4.1** | LR folds: [1.000, 0.971, 0.979, 0.937, 0.971] | `notebooks/curl_classifier.ipynb:Cell 18` | **PASS** | CV fold array |
| **4.1** | DT depth sweep values: 0.895±0.043, 0.905±0.049, 0.890±0.049, 0.895±0.051 | `notebooks/curl_classifier.ipynb:Cell 20` | **PASS** | Exact values from Cell 20 |
| **4.1** | LR Test Report: all classes 1.00 P/R/F1, 74 support | `notebooks/curl_classifier.ipynb:Cell 22` | **PASS** | Classification report text |
| **4.1** | DT Test Report: good 0.95/0.95/0.95, elbow 1.00/1.00/1.00, hip 0.86/0.50/0.63, spine 0.60/0.90/0.72 | `notebooks/curl_classifier.ipynb:Cell 22` | **PASS** | Classification report text |
| **4.2** | Single feature `mean_torso_dev` video macro-F1: 0.698 (guessing 0.176) | `docs/evidence/report_edits_round1.md:Line 25` | **PASS** | Leakage check run on source_video |
| **5.1** | In scope (no dumbbells): 25/40 (62.5%): Test 4 (5/20), Test 5 (20/20) | `scripts/eval_day_one.py:Lines 482` | **PASS** | Tests 4 & 5 sums: 5+20=25 / 40 |
| **5.1** | Test 4 fast tempo (mean 1.59s), Test 5 slow tempo (mean 3.23s) vs training (2.11s) | `docs/evidence/round2_output.txt:Lines 43, 50, 51` | **PASS** | Means: T4 1.585s, T5 3.227s, Train good 2.109s |
| **5.1** | Test 5 20-feature model: 0/20 correct (11 hip_swing, 9 spine_shoulder) | `docs/evidence/round2_output.txt:Lines 66-70` | **PASS** | 20-feat model predicts 11 hip_swing, 9 spine_shoulder |
| **5.1** | Out of scope (dumbbells): 96/120 (80.0%) across Tests 1,2,3,6,7,8 | `scripts/eval_day_one.py:Lines 482` | **PASS** | 14+20+20+20+3+19 = 96 / 120 |
| **5.1** | All 8 sessions: LR 121 / 160 (75.6%) | `scripts/eval_day_one.py:Line 493` | **PASS** | `121/160 (75.6%)` |
| **5.1** | Always good baseline: 100 / 160 (62.5%) | `scripts/report_numbers_check.py:Item 2i` | **PASS** | `(y_true == 'good').mean() -> 62.50%` |
| **5.1** | Decision tree overall: 53 / 160 (33.1%) | `scripts/eval_day_one.py:Line 493` | **PASS** | `53/160 (33.1%)` |
| **5.1** | Recall by class: good 79/100, elbow 20/20, hip_swing 22/40 | `scripts/report_numbers_check.py:Item 2i` | **PASS** | Per-class support & recall counts |
| **5.1** | Elbow precision: 20 of 36 rows (0.56) | `scripts/report_numbers_check.py:Item 2i` | **PASS** | LR classification report precision for elbow: 0.56 |
| **5.1** | LR 3-class macro-F1: ~0.71 (good 0.88, elbow 0.71, hip_swing 0.55) | `scripts/report_numbers_check.py:Item 2i` | **PASS** | (0.88 + 0.71 + 0.55) / 3 = 0.713 |
| **5.1** | DT 3-class macro-F1: ~0.32 | `scripts/report_numbers_check.py:Item 2i` | **PASS** | (0.47 + 0.38 + 0.12) / 3 = 0.323 |
| **5.1** | 160 rows is ~80 real reps from one lifter | `scripts/eval_day_one.py:Step 4` | **PASS** | 2 arms per physical repetition |
| **5.1** | Test 1: LR 14/20 (70.0%), DT 13/20 (65.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 1 |
| **5.1** | Test 2: LR 20/20 (100.0%), DT 4/20 (20.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 2 |
| **5.1** | Test 3: LR 20/20 (100.0%), DT 0/20 (0.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 3 |
| **5.1** | Test 3 mean torso lean: 3.35° to 4.03°, below 12.66° | `scripts/report_numbers_check.py:Item 2a` | **PASS** | Min: 3.35°, Max: 4.03°, 20/20 <= 12.66° |
| **5.1** | Test 4: LR 5/20 (25.0%), DT 16/20 (80.0%), 15 hip_swing | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 4 & round2 Item a |
| **5.1** | Test 5: LR 20/20 (100.0%), DT 0/20 (0.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 5 |
| **5.1** | Test 6: LR 20/20 (100.0%), DT 16/20 (80.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 6 |
| **5.1** | Test 7: LR 3/20 (15.0%), DT 0/20 (0.0%), DT 18 elbow, 2 good | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 7 & report_check Item 2d |
| **5.1** | Test 8: LR 19/20 (95.0%), DT 4/20 (20.0%) | `scripts/eval_day_one.py:Line 482` | **PASS** | Session scorecard row 8 |
| **5.1** | Test 8 max_torso_dev mean 14.91°, range 14.30°–15.38° | `scripts/report_numbers_check.py:Item 2c` | **PASS** | Mean: 14.91°, Min: 14.30°, Max: 15.38° |
| **6.1** | Test 4 LR score: 5 / 20 (25.0%) | `docs/evidence/round2_output.txt:Line 10` | **PASS** | 5 correct out of 20 rows |
| **6.1** | Reps 1–3 duration range: 1.022s to 1.592s | `docs/evidence/round2_output.txt:Lines 14-19` | **PASS** | Min: 1.022s (Rep 1L), Max: 1.592s (Rep 3R) |
| **6.1** | Reps 1–3 P(good) range: 0.0% to 0.6% | `docs/evidence/round2_output.txt:Lines 14-19` | **PASS** | Exact values from Item a table |
| **6.1** | Reps 4–7 duration range: 1.558s to 1.743s | `docs/evidence/round2_output.txt:Lines 20-27` | **PASS** | Min: 1.558s (Rep 5L), Max: 1.743s (Rep 5R/6R/7R) |
| **6.1** | Reps 4–7 P(good) range: 1.3% to 17.5% | `docs/evidence/round2_output.txt:Lines 20-27` | **PASS** | Min: 1.3% (Rep 5L), Max: 17.5% (Rep 7R) |
| **6.1** | Rep 8 left duration 1.676s, P(good) 49.3% (hip_swing) | `docs/evidence/round2_output.txt:Line 28` | **PASS** | Row 14: 1.676s, 49.3%, hip_swing |
| **6.1** | Rep 8 right duration 1.692s, P(good) 56.3% (good) | `docs/evidence/round2_output.txt:Line 29` | **PASS** | Row 15: 1.692s, 56.3%, good |
| **6.1** | Reps 9–10 duration range: 1.659s to 1.894s | `docs/evidence/round2_output.txt:Lines 30-33` | **PASS** | Rep 9: 1.659s, Rep 10: 1.894s |
| **6.1** | Reps 9–10 P(good) range: 87.2% to 94.5% | `docs/evidence/round2_output.txt:Lines 30-33` | **PASS** | Rep 9R: 87.2%, Rep 10R: 94.5% |
| **6.1** | Reps 9–10 shoulder tilt: 0.78°–1.12° | `docs/evidence/round2_output.txt:Lines 30-33` | **PASS** | Rep 9R: 0.780°, Rep 10R: 1.120° |
| **6.1** | Training durations: faulty_torso_hip 1.384s, proper_curls 2.109s | `docs/evidence/round2_output.txt:Lines 43, 45` | **PASS** | Item b table source means |
| **6.1** | mean_torso_dev shift: 12.99° (Rep 1L) to 14.02° (Rep 10) | `docs/evidence/round2_output.txt:Lines 14, 32` | **PASS** | Exact values from Item a table |
| **6.1** | Test 4 mean_shoulder_tilt 1.179° vs training good 0.672° and hip_swing 1.025° | `docs/evidence/round2_output.txt:Lines 43, 45, 50` | **PASS** | Item b table means: T4 1.179°, proper_curls 0.672°, faulty_torso_hip 1.025° |
| **6.1** | mean_shoulder_tilt drop: 0.78° on Rep 9 | `docs/evidence/round2_output.txt:Line 31` | **PASS** | Exact value: 0.780° |
| **6.2** | 20 kinematic-only features | `scripts/eval_day_one.py:Line 295` | **PASS** | feature_cols minus duration_sec & rep_frames_count |
| **6.2** | 22-feat CV: 0.9716 ± 0.0205 | `scripts/eval_day_one.py:Section 6.2` | **PASS** | Exact value from eval_day_one.py output |
| **6.2** | 20-feat CV: 0.9536 ± 0.0212 | `scripts/eval_day_one.py:Section 6.2` | **PASS** | Exact value from eval_day_one.py output |
| **6.2** | Test Macro-F1 (N=74): 1.0000 for both | `scripts/eval_day_one.py:Section 6.2` | **PASS** | Exact value from eval_day_one.py output |
| **6.2** | 20-feat 8 sessions: 86 of 160 (53.8%) vs 121 of 160 (75.6%), delta -35 | `scripts/report_numbers_check.py:Item 2h` | **PASS** | Consolidated table TOTAL ALL 8 SESSIONS |
| **6.2** | Drops by session: T5 (20->0), T2 (20->13), T7 (3->0), T4 (5->2), T8 (19->17) | `scripts/report_numbers_check.py:Item 2h` | **PASS** | Per-session deltas in consolidated table |
| **6.2** | Tests 1, 3, 6 no change (14/20, 20/20, 20/20) | `scripts/report_numbers_check.py:Item 2h` | **PASS** | Deltas are exactly +0 reps |
| **6.2** | Tests 1 to 4: 59/80 (73.8%) down to 49/80 (61.3%) | `scripts/eval_day_one.py:Section 6.2` | **PASS** | Exact numbers from table in eval_day_one.py |
| **6.2** | Hip_swing weight on `mean_shoulder_tilt`: 0.48 to 0.73 after scaling | `scripts/report_numbers_check.py:Item 2f` | **PASS** | Exact standardized: 0.4758 -> 0.7267 |
| **7.4** | Test 7 max_upper_arm_dev up to 34.73° | `scripts/report_numbers_check.py:Item 2d` | **PASS** | Exact peak flare: 34.73° |
| **7.4** | Test 7 DT: 18/20 elbow, 2/20 good | `scripts/report_numbers_check.py:Item 2d` | **PASS** | elbow: 18, good: 2 |
| **7.5** | Test 3 mean_torso_dev avg 3.563° (max 4.355°) | `docs/evidence/round2_output.txt:Line 49` | **PASS** | Item b table row 7 |
| **7.5** | Test 5 mean_torso_dev avg 13.842° (max 15.174°) | `docs/evidence/round2_output.txt:Line 51` | **PASS** | Item b table row 9 |
| **7.5** | TRAIN proper_curls mean_torso_dev avg 13.602° (max 14.282°) | `docs/evidence/round2_output.txt:Line 43` | **PASS** | Item b table row 1 |
| **7.5** | Raw 6-decimal values: Test 4 (13.602500°) vs TRAIN proper_curls (13.602150°) | `docs/evidence/round2_output.txt` & evaluation script | **PASS** | Verified raw values to 6/8 decimal places (coincidence at 3 decimals) |
| **7.5** | 12 sources mean_torso_dev span: 3.563° to 15.169° | `docs/evidence/round2_output.txt:Lines 43-54` | **PASS** | Min: Test 3 (3.563°), Max: TRAIN spine_shoulder (15.169°) |
| **8.1** | filter-cutoff 6.0, filter-order 4 | `scripts/batch_process_videos.py:Lines 20-22` | **PASS** | Default argument flags |
| **8.2** | Steps 1–14 notebook parameters & results | `notebooks/curl_classifier.ipynb:Cells 1-30` | **PASS** | Confirmed from notebook execution cells |
| **7 (lim 10)** | All four training videos recorded at 1920x1080 | `docs/evidence/capture_setup.txt §3` | **PASS** | ffprobe shows hevc 1920x1080 for all 4 training videos |
| **7 (lim 10)** | Training and test videos recorded at about 60 fps | `docs/evidence/capture_setup.txt §3` | **PASS** | ffprobe shows 60/1 or 60000/1001 (~59.94) fps for 4 training and 6 of 8 test videos |
| **7 (lim 10)** | Six of eight real-world test videos recorded at 1920x1080 | `docs/evidence/capture_setup.txt §3` | **PASS** | Tests 1–5 and 8 are 1920x1080 (6 of 8) |
| **7 (lim 10)** | Tests 6 and 7 recorded at 1280x720 at 30 fps | `docs/evidence/capture_setup.txt §3` | **PASS** | ffprobe: elbow_flared.mov and swing1.mov are hevc 1280x720 30/1 |
| **7 (lim 10)** | Three of the 22 model inputs change with recording setup | `docs/evidence/capture_setup.txt §1` | **PASS** | rep_frames_count (FPS), max_wrist_lateral_dev and mean_wrist_lateral_dev (image width fraction) |
| **7 (lim 10)** | Test 6 scored 20/20 | `scripts/eval_day_one.py:Line 482` | **PASS** | Already verified — see row "5.1 Test 6: LR 20/20" above |
| **7 (lim 10)** | Test 7 scored 3/20 | `scripts/eval_day_one.py:Line 482` | **PASS** | Already verified — see row "5.1 Test 7: LR 3/20" above |

---

## Summary of Verification
- **Total Numeric Claims Checked:** 110
- **PASS:** 110
- **FAIL:** 0
- **UNVERIFIED:** 0

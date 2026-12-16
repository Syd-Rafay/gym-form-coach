# Report edits, round 1 (settled items only)

All numbers below come from the pasted output of `scripts/eval_day_one.py` and `scripts/report_numbers_check.py` (models fit on all 367 clean rows). Section 6.1 is NOT here: wait for round 2 evidence.

## 1. Section 5, headline block (replace "Headline Performance Breakdown")

**In scope (no dumbbells): Tests 4 and 5, both good form.** The model got 25 of 40 rows right (62.5%): 5 of 20 in Test 4 and 20 of 20 in Test 5.

**Out of scope (dumbbells; weighted curls are future work): Tests 1, 2, 3, 6, 7, 8.** 96 of 120 rows right (80.0%). I show these as a stress test, not as the main result.

**All 8 sessions together:** 121 of 160 rows (75.6%). A model that always said "good" would get 100 of 160 (62.5%), so the gain over that is modest. The decision tree got 53 of 160 (33.1%), which is below that baseline.

**By class (rows right):** good 79/100, elbow 20/20, hip_swing 22/40. spine_shoulder was not tested in the real-world sessions at all. Elbow calls are often wrong: only 20 of the 36 rows called elbow really were (precision 0.56). Macro-F1 over the three classes that exist: about 0.71 for logistic regression (good 0.88, elbow 0.71, hip_swing 0.55) and about 0.32 for the decision tree.

20 rows is about 10 real reps, because left and right arms of the same rep are counted separately. The real-world set is about 80 real reps from one lifter.

## 2. Section 5.1 table, cells to change

- Test 3, DT: "DT failed: all 20 rows called elbow. These rows have mean torso lean of 3.35 to 4.03°, far below the tree's 12.66° cut."
- Test 4, LR: "15 rows called hip_swing (reps 1 to 7 and the left arm of rep 8). See Section 6.1." Remove the words "cadence bias".
- Test 7, DT: "18 rows called elbow, 2 called good."

## 3. Section 4.2, point 4 (replace)

"The models' most important features make physical sense (torso lean for hip_swing, upper-arm flare for elbow). That is reassuring, but it is not proof. The same features also separate the four videos from each other: one feature alone, `mean_torso_dev`, can tell which video a row came from with macro-F1 0.698 (guessing gives 0.176). This is not a hidden leak, but it is the reason a perfect test score cannot be trusted."

(The 0.698 comes from the earlier run. Re-run it once if you want to cite it with raw output.)

## 4. Section 3.1 and Stage 5, feature count

"22 features: `arm` (0 = left, 1 = right) plus 21 measurements taken from each rep." Stage 5 can keep "21 summary features".

## 5. Section 6.2 (replace the text under the experiment)

"To test whether speed clues were causing trouble, I trained a second logistic regression without `duration_sec` and `rep_frames_count` (20 features). I compared both models on all 8 sessions, with both fit on all 367 clean rows.

It did worse overall: 86 of 160 rows right (53.8%) against 121 of 160 (75.6%), which is 35 fewer correct rows. The drops were Test 5 (20 to 0), Test 2 (20 to 13), Test 7 (3 to 0), Test 4 (5 to 2) and Test 8 (19 to 17). Tests 1, 3 and 6 did not change. On Tests 1 to 4 only, the result is 59/80 (73.8%) down to 49/80 (61.3%).

This shows the model relies heavily on speed in some sessions, and removing it does not make the model more general. I do not know why accuracy dropped. The weights on other features moved only a little (for example, hip_swing's weight on `mean_shoulder_tilt` went from 0.48 to 0.73 after scaling), which is not enough to explain it."

Delete the +2.69 and +2.03 figures. They cannot be reproduced.

Small differences of 1 to 4 rows between the 293-row fit and the 367-row fit are noise. Say which fit each table uses.

## 6. Section 7, Limitations (add)

- "The real-world sessions never tested spine_shoulder, so I have no evidence about that class."
- "The real-world set is about 80 real reps from one lifter. Differences of a few reps should not be over-read."
- "Weighted curls and pronated grip are outside the scope of this project and are future work."

## 7. Hold for round 2

- Section 6.1 (tempo): the "first 7 reps 1.02 to 1.59 s" and "clean upright torso" claims are wrong as written, and the "87 to 95%" claim only holds for reps 9 and 10.
- A limitation about how much torso values differ between sessions (needs the per-session table).
- The 0.167 s `spine_shoulder` training row (needs checking before any cleaning text is written).

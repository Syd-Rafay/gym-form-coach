> **Superseded:** contains errors (frame-rate direction, Test 6 ratio, feature count). Do not use.

# Capture Setup Limitations Proposal

**Status:** DRAFT — do NOT apply to docs/instructor_report.md until reviewed.
**Task:** 6 (read-only evidence; proposal only)
**Date:** 2026-11-17

---

## Proposed sentences for the report's limitations section

> Two of the 22 classifier inputs depend on capture setup rather than biomechanics:
> `max_wrist_lateral_dev` (the highest-weighted feature for the hip-swing class,
> ranked 2nd of 22 by standardised coefficient magnitude) is a normalised
> image-space distance whose value scales with how much of the frame the subject
> fills, and `rep_frames_count` (ranked 3rd) counts raw frames at the native
> video frame rate, so a one-second repetition recorded at 30 fps produces half
> as many frames as the same repetition at 60 fps.

> The two fault-class test videos recorded at a different capture setup
> (Test 6: elbow, 1280×720 at 30 fps; Test 7: hip swing, 1280×720 at 30 fps)
> show wrist deviation means roughly twice as large as the corresponding training
> classes (Test 7 mean 0.069 vs training hip-swing mean 0.032), which is
> consistent with both the lower frame rate inflating rep_frames_count and the
> narrower frame width inflating the normalised wrist drift; Test 7 is also the
> session with the lowest accuracy (3/20 correct).

---

## Evidence trace

| Claim | Source file : location |
|-------|------------------------|
| max_wrist_lateral_dev rank 2 of 22, coef 1.1479 | docs/evidence/capture_setup.txt §5 |
| rep_frames_count rank 3 of 22, coef 1.0545 | docs/evidence/capture_setup.txt §5 |
| Test 6 resolution 1280×720, fps 30/1 | docs/evidence/capture_setup.txt §3 |
| Test 7 resolution 1280×720, fps 30/1 | docs/evidence/capture_setup.txt §3 |
| Test 7 max_wrist_mean 0.0685 vs TRAIN_faulty_torso_hip 0.0318 | docs/evidence/capture_setup.txt §5 |
| Test 7 LR score 3/20 | docs/evidence/e2e/csv_rescore.txt (Regime B, Test 7 LR row) |
| wrist_lateral_dev computed from normalised image coords | src/exercise/curl_state_machine.py lines 1022–1024 |
| rep_frames_count not normalised | docs/evidence/capture_setup.txt §4 |

---

## What these sentences do NOT claim (deliberately)

- They do not say the model is wrong; they say two inputs are capture-setup sensitive.
- They do not quantify how much accuracy is lost due to capture setup alone
  (that would require a controlled ablation not performed here).
- They do not modify any verified number in docs/evidence/report_claims_check.md.

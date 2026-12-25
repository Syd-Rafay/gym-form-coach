# Repository & Worktree Inventory

**Date:** 2026-12-25  
**GitHub remote:** `https://github.com/Syd-Rafay/gym-form-coach.git`  
**GitHub visibility:** **PUBLIC** (`private: false`, default branch: `main`)

## Folder Inventory

| Folder | Type | Branch @ HEAD | Remote Branch | Unpushed Commits | Modified / Untracked | Size |
|---|---|---|---|---:|---|---:|
| `gym-form-coach` | main clone | `docker` @ `bf812dc` | none | 17 (vs `origin/main`) | 8 mod / 16 unt | 9.2G |
| `gym-form-coach-demo-final` | worktree | `demo-final` @ `41e2d4e` | `origin/demo-final` | 0 | 1 mod / 1 unt | 220M |
| `gym-form-coach-external-dataset` | worktree | `external-dataset` @ `8385fa9` | none (at `origin/main` ancestor) | 0 (vs `origin/main`) | 0 / 0 | 39M |
| `gym-form-coach-ios-port` | worktree | `ios-port` @ `ec065c2` | `origin/ios-port` | 0 | 0 / 9 unt | 210M |
| `gym-form-coach-model-v2` | worktree | `model-v2` @ `ec065c2` | none (same HEAD as `origin/ios-port`) | 0 vs `origin/ios-port` (25 vs `origin/main`) | 1 mod / 2 unt | 92M |
| `gym-form-coach-portfolio-organize` | worktree | `portfolio-organize` @ `3211426` | `origin/portfolio-organize` | 0 | 0 / 0 | 39M |
| `gym-form-coach-retrain-sessions` | worktree | `retrain-sessions` @ `844f170` | `origin/retrain-sessions` | 0 | 0 / 0 | 40M |
| `gym-form-coach.worktrees/get-the-task-done` | worktree | `hardening` @ `e39c45d` | none | 19 (vs `origin/main`; 2 above `docker`) | 1–3 mod / 0 unt | 40M |

*(Note: `/private/tmp/gfc-docs-log` is a temporary worktree for branch `docs-log` @ `3e87e6e`, already pushed to `origin/docs-log`.)*

## Other Local Branches (Not Checked Out in a Folder)

| Branch @ HEAD | Remote Branch | Unpushed Commits |
|---|---|---:|
| `Claude_fixes` @ `8047806` | `origin/Claude_fixes` | 0 |
| `agents/get-the-task-done` @ `5417d2f` | none (equals `origin/main`) | 0 |
| `docs/hosted-demo-not-available` @ `0aaa258` | `origin/docs/hosted-demo-not-available` | 0 |
| `main` @ `8385fa9` | `origin/main` (behind remote) | 0 |
| `render-demo` @ `e4f010d` | `origin/render-demo` | 0 |
| `wip-before-docker` @ `9aab336` | none | 1 (clean history) |

## History & Safety Scan Findings

- **`docker` & `hardening` commit history (vs `origin/main`):**
  - 0 blobs > 10 MB.
  - 0 secret/token/password/connection-string hits (excluding `docs/applications/`).
  - **Disallowed files present in history:**
    - `docs/applications/eth_ssrf_notes_dec15_2026.md` (personal application notes — **DO NOT PUSH**)
    - `experiments/fps_30_training/train_b1_30fps_subsampled.csv` (movement CSV — **DO NOT PUSH**)
  - Safe archives must be branched cleanly from `origin/main` without those files.
- **`wip-before-docker` commit history (vs `origin/main`):**
  - 0 disallowed files, 0 secrets, 0 blobs > 10 MB. Safe to push under `wip-before-docker`.
- **`gym-form-coach` uncommitted/untracked items excluded from backup:**
  - `data/fps_60_vs_30_output/` (movement CSVs, logs, partial JSON)
  - `docs/presentation/` (`.pptx` presentation binaries)
  - `docs/evidence/docker_share_check.txt`, `docs/evidence/docker_share_filelist.txt` (~1.9 MB filelists)
  - `scratch/` (demo CSV, error fixtures)
  - `notebooks/curl_classifier.ipynb` (modified locally, excluded because unverified outputs)
  - `.vscode/settings.json`, `*.code-workspace` (IDE state)
- **`gym-form-coach-ios-port` untracked items excluded:**
  - `docs/evidence/ios_probe/proper_curls/` (CSVs + `landmarks_legacy.jsonl.gz`)
  - `ios/CurlCoach/CurlCoach.xcodeproj/project.xcworkspace/`, `gym-form-coach.code-workspace` (IDE state)
- **`gym-form-coach-model-v2` untracked items excluded:**
  - `models_archive/` (model binaries — **DO NOT PUSH**)
  - `ios/CurlCoach/CurlCoach.xcodeproj/project.xcworkspace/` (IDE state)
- **`gym-form-coach-demo-final` untracked items excluded:**
  - `ios/CurlCoach/CurlCoach.xcodeproj/project.xcworkspace/` (IDE state)

## Backup Strategy
- Never force push, never push to `main`, never push `docker` or `hardening` directly.
- Push clean `wip-before-docker` as `wip-before-docker`.
- Push safe `archive/docker`, `archive/hardening`, `archive/ios-port-untracked`, `archive/demo-final-uncommitted` (and `archive/model-v2-uncommitted` if clean of personal paths/IDs) branched from remote branches.

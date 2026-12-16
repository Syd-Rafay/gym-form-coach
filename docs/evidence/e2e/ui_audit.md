# Frontend Honesty Audit: Real Data vs. Simulated/Mock Screens

**Audit Date:** 2026-11-17  
**Scope:** Review Mode Unweighted Bicep Curls (Face-on Camera)  
**Verification:** Build verified clean via `pnpm build` (built in 541ms).

---

## 1. Screen-by-Screen Data Classification Table

| Screen Name | Classification | Source File & Line Evidence | Added Honesty Label | Notes |
| :--- | :---: | :--- | :--- | :--- |
| **SetSummaryScreen** | **REAL DATA** | `frontend/src/components/SetSummaryScreen.tsx#L7-L8, L38-L39, L83-L160` | Existing `SAMPLE DATA` badge (line 50) retained for fixture mode | Renders genuine model inference outputs (probabilities, classes, timestamps) returned by `POST /api/analyze`. |
| **HistoryScreen** | **SIMULATED/MOCK** | `frontend/src/components/HistoryScreen.tsx#L18-L25` (`const SESSIONS_DATA: Session[] = [...]`) | `Simulated preview` badge added next to title | Hardcoded static session array and SVG trend chart; no backend database or persistent storage exists. |
| **SettingsScreen** | **SIMULATED/MOCK** | `frontend/src/components/SettingsScreen.tsx#L80-L82, L167-L178` | `Simulated preview` badge added next to title | Local ephemeral in-memory React state (`metricUnits`, `showCounter`); hardcoded athlete profile Alex M.; no persistence. |
| **CalibrationScreen** | **SIMULATED/MOCK** | `frontend/src/components/CalibrationScreen.tsx#L21-L23, L43-L49` (`const DEMO_SEQUENCE = [...]`) | `Simulated preview` badge added to top bar | Real webcam feed (`useWebcam`), but pose alignment states are driven by a hardcoded 2.5s demo sequence rather than real-time CV. |
| **LiveCoachingScreen** | **SIMULATED/MOCK** | `frontend/src/components/LiveCoachingScreen.tsx#L35-L44, L110-L120` (`const JOINTS = {...}`, manual `handleRepTap`) | `Simulated preview` badge added to mobile HUD top bar | Real webcam feed, but SVG skeleton overlay has hardcoded coordinates and reps increment on manual click. Live Python engine runs via `src/main.py`. |
| **Exercise Selection** | **REAL DATA** *(with simulated cards)* | `frontend/src/App.tsx#L31-L46, L204-L227` | `Simulated preview` badge added to Live AI Camera HUD card; `Coming soon` badge on Squat card | Genuine functional navigation entrypoint for Video Review mode; secondary options are marked as simulated/coming soon. |

---

## 2. Evidence Verification Summary
- **SetSummaryScreen:** Unmodified results logic. Receives live model results (`status`, `rows`, `summary`, `warnings`).
- **HistoryScreen:** Labeled with `Simulated preview` pill (`bg-amber-500/10 text-amber-400`).
- **SettingsScreen:** Labeled with `Simulated preview` pill (`bg-amber-500/10 text-amber-400`).
- **CalibrationScreen:** Labeled with `Simulated preview` pill (`bg-amber-500/10 text-amber-400`).
- **LiveCoachingScreen:** Labeled with `Simulated preview` pill (`bg-amber-500/10 text-amber-400`).
- **Exercise Selection:** Labeled with `Simulated preview` pill on Live Camera HUD option.

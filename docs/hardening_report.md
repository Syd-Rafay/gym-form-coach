# Hardening report

## Stage 1 — fresh-clone reproduction check

Base: `docker` at `bf812dc589d2a65150d09edb6a4d1f9087f8c5b7`.

Fresh clone: `$TMPDIR/gfc-hardening-fresh.mZqgAu/repo`.

### Passed

- Cloned the repository branch and created a new Python 3.11.9 virtual environment.
- Node.js was available (`v24.18.0`).

### Failed

- README backend start command: `.venv/bin/uvicorn src.api.server:app --port 8000` exited 127 because `uvicorn` was not installed in the new environment.
- README frontend start command: `pnpm --prefix frontend dev` exited 1 because Corepack could not read `<LOCAL_HOME>/.cache/node/corepack/lastKnownGood.json` (`EPERM`).
- README evaluation command: `.venv/bin/python scripts/eval_day_one.py` failed with `ModuleNotFoundError: No module named 'numpy'`.

The README says the virtual environment is “already set up” but does not include the installation command needed to create one with project dependencies.

### UNVERIFIED

- Whether the pnpm/Corepack permission failure reproduces outside this sandbox.

## Commit hashes

- Docker base: `bf812dc589d2a65150d09edb6a4d1f9087f8c5b7`
- Stage 1 fresh-clone findings: `ad84bc3efdfb0c7bc0801945818885a8e7ca1c7b`

## Stage 2 — dependency pins

### Passed

- Confirmed every package in `requirements.txt` uses an exact `==` pin, including `scikit-learn==1.9.0`.
- Added exact pins for pytest and its test-only dependencies in `requirements-dev.txt`; it includes the pinned runtime requirements.
- Confirmed the frontend has both npm and pnpm lockfiles with resolved package versions.

### UNVERIFIED

- A clean full dependency installation was not run during this stage.

### Commit

- Stage 2 dependency pins: pending

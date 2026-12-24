# Hosted demo: not available

Date: 2026-12-24

Branch and commit: `render-demo` (`e4f010d`), based on `main`.

A hosted upload demo was not deployed. In a local Docker test limited to 512 MiB RAM and 0.1 CPU (an emulation of a free-tier plan, not a run on Render), a 10-second synthetic blank clip took 149.96 s and peaked at 442.6 MiB. A blank clip finds no pose, so this is a resource check only, not a real-clip measurement and not a model-quality result. No real curl clip was tested under these limits. Making it faster would require changing the pose settings or dropping frames, which would change the features the classifier was trained on, so this was not done. The test code is on the `render-demo` branch (e4f010d). The app runs locally; see the setup steps above.

Upload rejection checks: a file over 25 MB returned HTTP 413; a clip over 10 seconds returned HTTP 400.

The HistoryScreen "Form Accuracy" KPI was removed because it only measured the share of "good" predictions.

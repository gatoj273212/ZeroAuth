# ZeroAuth documentation

## Walkthrough

- [Captioned demo](zeroauth-demo.webm) shows enrollment, passkeys and a controlled change in typing rhythm.
- [Presentation](presentation.html) opens locally in a browser. Use the arrow keys to move between slides.
- [Session overview](overview.png) and [workspace](workspace.png) show the running prototype.

## Implementation and evaluation

- [System architecture](../README.md#architecture) explains the device and server responsibilities.
- [Continuous authentication](continuous_auth.md) covers the score, API, privacy limits and participant trial protocol.
- [Browser smoke test](../scripts/browser_smoke.py) reproduces the synthetic demonstration.
- [Trial evaluator](../scripts/evaluate_windows.py) summarizes consented exports locally.

## Earlier benchmark experiments

The [dataset report](dataset_report.md), [model methodology](ml_methodology.md), [adaptive learning notes](adaptive_learning.md) and [benchmark results](../frontend/data/benchmark_results.json) describe earlier experiments. They do not measure handover detection in the free-text workspace.

---
title: Wafer map triage
emoji: 🔬
colorFrom: blue
colorTo: red
sdk: docker
app_port: 8501
pinned: false
short_description: Calibrated defect triage for WM-811K wafer maps
---

# Wafer map triage

Upload a batch of wafer maps, or click **Use the demo batch** to triage 200 maps from production lots the model never saw.
Maps the model can't call confidently, or that look unlike anything it was trained on, come first for a human.

Code, evaluation and the two-page summary: https://github.com/bluefinnian/wafer-triage

This Space is built from that repo by `.github/workflows/deploy_hf_space.yml`; edit there, not here.

---
title: Wafer map triage
emoji: 🔬
colorFrom: blue
colorTo: red
sdk: static
pinned: false
short_description: Calibrated defect triage for WM-811K wafer maps
---

# Wafer map triage

Upload a batch of wafer maps, or click **Use the demo batch** to triage 200 maps from production lots the model never saw.
Maps the model can't call confidently, or that look unlike anything it was trained on, come first for a human.

The app runs entirely in your browser ([stlite](https://github.com/whitphx/stlite): Streamlit on Pyodide), so the first load
takes 20 to 40 seconds. The CNN runs as a NumPy copy of the PyTorch model; on the 200 demo maps it gives the same prediction
and route for every map (largest confidence difference about 1e-6, `src/check_numpy_twin.py`). The no-reviewer second-stage checker
(gradient boosting on CNN scores plus full-resolution shape features) also runs as a NumPy export and lands on the same side
of its threshold for every demo map.

The **Try it on your own maps** page (sidebar) scores your own files: STDF, SEMI E142 XML, CSV die lists, .npz maps, or a
picture of a wafer map (PNG/JPEG plot or screenshot). Everything runs inside your browser tab, so your files are never uploaded.
Example files (drawn by the repo's synthetic map generator) are one click away.

The **Reviewer workspace** page (sidebar) walks through flagged wafers with reasons, similar confirmed wafers and a lot view.
It also reads STDF, SEMI E142 XML and CSV files; try the demo lots with (simulated) bin codes.
In the browser, saved reviews last only while the tab is open; download them as CSV from the Corrections log tab.
The **Trends** page shows defect-rate alerts by product and tester on a WM-811K demo history (testers and times simulated).
The scoring API, drop folder and Docker setup in the repo are for a local or fab install, not this demo (see docs/INTEGRATION.md).

Code, evaluation and the two-page summary: https://github.com/bluefinnian/wafer-triage

This Space is built from that repo by `.github/workflows/deploy_hf_space.yml`; edit there, not here.

# v0.36.4 — Label layout patch

Apply over v0.36.3 and the existing v0.36 live UI. Replace `app.py`, `emission_style_v036.py`, `experiment_report_v036.py` and `live_ui/live.js` in their existing locations. Keep the existing `live_ui/index.html` and `plotly.min.js`, optimizer modules, MPI database and other files. Reboot Streamlit and refresh the browser.

Channel headers share a single baseline. Close headers shift sideways without changing detector bands. Signal labels are always above headers; two signals share a row if they fit. With both harmonics visible, fluorescence labels occupy higher rows. Close labels use additional rows. The live browser uses measured text widths; native Plotly uses conservative estimated widths. Provenance suffixes are hidden on plot labels only and full names remain in hover and source details. Absolute plots label only the traces actually displayed.

Eight existing regression tests and three new label tests passed. Standalone Chromium rendering was checked using the actual MPI tdTomato payload at 1052 and 1200 nm and during slider changes, with non-overlapping label bounding boxes. Full hosted Streamlit was not tested. No changes to the optimizer or spectral data.

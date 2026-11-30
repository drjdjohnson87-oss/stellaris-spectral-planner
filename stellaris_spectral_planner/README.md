# STELLARIS DIVE Spectral Planner v0.29

Update from v0.28: replace `app.py` and add `library_v029.py` in the same folder. Keep `optimizer_v027.py`, `temporal.py`, `optimizer.py` (used by temporal.py), `store.py`, `core.py`, `plotting.py`, `fpbase_adapter.py` and requirements unchanged. Reboot Streamlit after committing. No new dependencies.

## Changes
- 19 unique starting configurations, indexed by nine tissue/application categories. Shared configurations are referenced, not duplicated. Includes kidney, bone, skeletal muscle, brain, liver, skin, heart and tumour.
- Indicator presets prefer FPbase with the existing estimated-emission fallback.
- Configuration warnings for overlapping channels, harmonics outside the detector or active windows, and more requested signals than detectors.
- Global 4Tune overlay checkbox affects the plot only; individual channel checkboxes govern active channels and temporal calculations.
- Previous optimization marked stale when relevant settings change.
- About / limitations section.

## Quick acceptance checks (on deployed Streamlit)
1. Load a general SHG + THG preset; confirm 1250 nm, 412–422 and 620–630 nm; other channels unchecked.
2. Switch tissue, load a brain or heart preset, check picker behavior. If FPbase lacks the requested GCaMP, confirm the estimated-EM fallback and optimizer opt-in warning.
3. Optimize a fluorescence + SHG setup. Change a channel manually: previous results should be marked stale. Move two active bands into overlap: configuration warning should appear.
4. Hide the global 4Tune overlay and confirm active channel settings and temporal results are retained. Individual unchecked channels should be excluded.
5. Save/reload settings JSON and export the manual LAS X setup CSV.

## Scientific limits
Presets are starting configurations, not validated experimental protocols or simultaneous excitation recommendations. Some require sequential excitation; see preset notes. Estimated emission shapes are not measured spectra. Missing 2P data do not establish lack of excitation; 3P excitation is not modeled. Detector response and sample brightness are not calibrated. Simulated TauGating is not the measured instrument response or a confirmed LAS X gate configuration.

Context: multiphoton in vivo imaging (https://pmc.ncbi.nlm.nih.gov/articles/PMC11373887/), cancer intravital imaging (https://pmc.ncbi.nlm.nih.gov/articles/PMC9912378/), liver multiphoton imaging (https://doi.org/10.1002/jbio.201600083), skin multiphoton imaging (https://doi.org/10.1111/exd.14899), metabolic imaging (https://pmc.ncbi.nlm.nih.gov/articles/PMC10733979/). The precise wavelengths and detector windows are authored planning examples, not settings extracted from these papers.

## Local checks
Python syntax and pure-Python preset, model, and warning validation passed. Live Streamlit and live API testing were not performed (Streamlit is not installed in the test runtime).

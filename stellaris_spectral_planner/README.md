# DIVE spectral planner v0.30

Replace `app.py` and add `optimizer_v030.py`, `brightness.py`, `experiment_report.py`, and `session_store.py` alongside the existing v0.29 files. Keep `library_v029.py`, `temporal.py`, `optimizer.py` (used by temporal.py), `core.py`, `fpbase_adapter.py`, `plotting.py` and existing requirements. Reboot Streamlit after committing.

## What's new
- Standard / Advanced switch. Advanced exposes custom imports, adjustable crosstalk, molecular brightness, calibrated count estimates and simulated TauGating. Standard exposes presets, target/background selection, detector settings, optimizer, normalized and 2P-weighted emission, and export.
- Mark any of the four selected fluorophores as background-only. They still enter harmonic ranking and fluorescence crosstalk, but receive no dedicated detector. This does not add extra fluorophore slots.
- Imported spectra and local edits now exist only in the browser's Streamlit session. Old shared CSVs are not read or modified; export any old custom entries before upgrading if you need them. Reference sources are fetched on demand; upstream FPbase responses are cached, never user uploads. Session imports disappear at reboot/disconnect, so export selected spectra and settings for reuse. Upload the re-importable selected-spectra CSV in Advanced mode first, then load settings JSON. Old v0.29 exported spectra can be re-imported after renaming `value_raw` to `intensity` and adding metadata if available.
- Prepare a printable experiment report under Save / share. Download the self-contained HTML and open it in a browser to print or save as PDF. Report includes plots, active channels, roles, data sources, current spectral metrics and warnings; simulated temporal results are not included. No extra dependencies. The report is for manual planning, not LAS X configuration import.

## Signal scales
- Normalized: peak emission = 1 for each dye.
- Relative 2P weighted: measured normalized 2P excitation at MP wavelength times peak-normalized emission and optional user relative multiplier. No cross-dye brightness calibration by default.
- 1P brightness: extinction coefficient times quantum yield times relative absorption/excitation at the selected 1P line. Not a 2P prediction.
- 2P molecular brightness: user supplies measured peak action cross-section in GM (already includes quantum yield), scaled by measured normalized 2P excitation at current wavelength. Do not enter peak absorption cross-section without multiplying by quantum yield. Assumes matched measurements; not counts or tissue brightness.
- Calibrated counts/s: user supplies independently measured integrated reference counts/s over known detector-range emission for each fluorophore at current MP and same specimen, power and detector conditions. The model distributes those counts by emission shape assuming flat spectral detection. Re-enter calibration if conditions change. It is not a prediction of absolute harmonic brightness.
- In molecular/calibrated modes, curves are densities normalized over known emission within 380–800 nm. Band metrics integrate over each active window. In normalized/relative 2P modes band metrics are mean peak-relative intensity. Unknown data remain unknown. No extrapolation or 3P model. Optimizer continues to use normalized emission-first ranking; brightness mode does not silently alter channel allocation.

## Validation
Run `pytest -q test_v030.py` for synthetic target/background, scaling, report and mocked session isolation tests. Four tests passed during preparation; Python syntax checked. Actual Streamlit UI and live API calls were not tested in this environment (Streamlit absent). Test on deployment: switch modes, load a preset, mark a background, optimize, compare scaled plots, change MP and confirm counts need recalibration, download/reopen report, and verify two browser sessions cannot see each other's imports. Verify warnings and detector settings in LAS X.

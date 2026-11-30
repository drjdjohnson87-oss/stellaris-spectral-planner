# DIVE Spectral Planner v0.33

Update on top of v0.32. Replace app.py and add brightness_v033.py, optimizer_v033.py, experiment_report_v033.py to the existing application directory. Retain curated_v032.py, session_store_v032.py and all earlier dependencies. Reboot Streamlit. No new dependencies.

## Changes
- Two display choices in both user modes: Normalized and Absolute (GM, where available). The same selection sets the optimizer basis. Removed manual scaling inputs and extra brightness modes. Legacy saved configurations with other display modes open in Normalized mode; previous manual scalers are not used.
- Absolute excitation displays 2P action cross-section only; absolute emission displays a molecular brightness density proxy at the current MP wavelength. No normalized trace or second axis in the absolute plot. Missing values are labelled; switch to Normalized to see relative spectra. The 1P curves remain in Normalized mode only. No raw absorption/action overlay.
- Absolute density divides by the area of the full available emission reference, not just 380–800 nm. Incomplete emission spectra still limit quantitative interpretation. No claim of calibrated detector counts.
- Fluorescence-only fitting keeps the current MP wavelength, includes the principal measured emission peak whenever possible, avoids swallowing another target's distinct peak where feasible, and widens bands to collect useful signal. Only requested harmonic bands reserve detector space. Potential unrequested harmonic contamination is reported rather than silently blocking a fluorescence peak. Missing background coverage is flagged, not treated as zero crosstalk. Greedy allocation remains a compromise, not a global optimum.
- Absolute optimization uses available action cross-sections when all required values are covered; otherwise it explicitly falls back to normalized optimization. Existing presets, TauSense, library and exports remain.

## Sources and limitations
Unchanged curated reference library from v0.32. GCaMP6/7 action spectra are approximate digitizations, six protein references use absorption × literature QY, and five archived dye/protein GM references remain unverified as action spectra. No new raw measurements in this release. FPbase normalized 2P spectra cannot be interpreted as GM; its EC and QY scaling is primarily a 1P brightness calculation. See existing v0.32 coverage.csv. Unknown is not zero. Molecular comparisons assume equal chromophore abundance, same excitation conditions and flat spectral detection. Harmonic strength and 3P excitation are not modelled.

## Tests
Run pytest -q test_v033.py in the application folder. Ten synthetic regression tests passed, including absolute-only plot, unavailable GM, reference preservation, fluorescence peak selection with unrequested SHG, separate target peaks and missing background coverage. Python syntax checked. Live Streamlit and FPbase integration not tested.

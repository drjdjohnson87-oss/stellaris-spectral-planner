# v0.36 — Live spectra and laser-to-signal view

Patch for v0.35.1. Replace `app.py` and `README.md`. Add `live_spectra.py`, `emission_style_v036.py`, `experiment_report_v036.py`, and the entire `live_ui/` directory (three files, including local Plotly JavaScript). Keep all v0.35.1 and earlier dependencies, including the MPI data archive. Reboot Streamlit. No new Python dependencies. The optional `test_v036.py` is not needed for deployment.

## Interface

- Main-page tunable wavelength slider and compact exact-nm field. The browser component moves excitation/harmonic markers, rescales available absolute emission and refreshes the laser-to-signal map on input events without a server round-trip. Release or commit the exact field (Enter or blur) to update the canonical experiment wavelength, optimizer, warnings, reports and exports. Normalized emission shapes correctly remain unchanged with excitation wavelength.
- Both beam enable controls remain independent. Fixed 1045-only mode disables tunable adjustment unless comparison is enabled. Existing saved settings and optimization behavior are retained. The background-only selection sits below the spectra; optimizer follows it.
- All harmonic labels are above the emission plot, with separate lanes for channel and harmonic labels. Four neutral detector bands and wavelength-coloured curves retained.
- Laser → signal → detector view shows excitation relative to each probe's own measured 2P peak and optional GM, requested harmonic lines, matching detector windows, and candidate single/dual-beam coverage of requested targets in distinct windows. A 10% relative-excitation screening threshold is a convenience heuristic, not a physical threshold. Peak coverage does not establish sufficient captured fluorescence or clean separation; other spectral overlap, harmonic generation, laser power and instrument response remain important. Missing measurements stay unknown; no extrapolation. Inactive beam columns are comparisons, not predictions of an enabled beam. The active dual prediction remains an equal-weight independent 2P proxy. No changes to the optimizer, MPI reference data, or TauSense model.
- Turn off **Live spectral dragging** in the sidebar for the native Streamlit slider, exact entry, graphs and comparison tables if embedded components are blocked or laggy. Native graphs update on committed values. Detailed numerical checks, reports and optimization are calculated at the committed wavelength in either mode.

## Validation

23 Python regression tests passed (MPI, previous single/dual laser tests, new live payload/state/plot tests). Browser component tested in headless Chromium with a simulated Streamlit render/commit host, using MPI GCaMP6s: slider input before commit, exact field, missing GM, single-beam matching, both outputs and fixed-only mode. JavaScript syntax checked. Actual Streamlit server runtime and hosted integration not tested locally. Plotly.js is bundled offline from the installed Plotly Python distribution (MIT license; upstream license header retained). No data from the procurement quotation or MPI archive is distributed in this patch. MPI acknowledgement remains intact.

## Prior release documentation

# v0.35.1 — independent laser checkboxes

Patch for v0.35. Replace `app.py` and `README.md`; add `laser_v0351.py`, `optimizer_v0351.py`, `emission_style_v0351.py`, `experiment_report_v0351.py`. Keep all earlier modules, including `laser_v035.py`, and the MPI library. Reboot Streamlit. No new dependencies. `test_v0351.py` is optional.

- Independent Tunable MP and Fixed 1045 nm checkboxes support tunable-only, fixed-only and both outputs. At least one output remains enabled. The tunable setting is retained in fixed-only mode. Default remains tunable only on fresh sessions.
- Both-output mode shows both excitation markers, both accessible SHG signals and tunable THG on the same plot. Fixed THG is outside the detector range. Shared detector optimization can reserve a band for fixed SHG. Overlapping requested harmonics are merged if necessary and cannot be individually distinguished spectrally. The optimizer prefers separate bands where feasible. Four planning channels are retained.
- Absolute-mode dual emission and optimization use the sum of independent molecular action contributions under equal effective excitation weights, NOT calibrated detected signal. Missing either action value makes the sum unknown; normalized fallback is explicit. Normalized emission shapes are not summed. Individual beam plots and excitation values are available in the comparison expander. Cross-beam two-photon absorption, sum-frequency generation, other mixed-frequency nonlinear processes, detector response, 3P excitation, unequal power and pulse overlap are not modeled. Confirm the useful tuning range with the beam merger, particularly around 1045 nm. TauSense remains single-output only.
- Settings, CSV, and report retain the selected outputs. Legacy settings remain supported. MPI acknowledgement unchanged; no MPI data or procurement documents are included in this patch.
- Validation: 19 automated tests across the dual, original laser and MPI test suites, plus syntax and archive checks. Streamlit runtime not available locally; live UI untested.

## Prior release documentation

# v0.35 — independent fixed 1045 nm output

Update for v0.34 (including the MPI acknowledgement release). Replace `app.py` and add `laser_v035.py`, `emission_style_v035.py` and `experiment_report_v035.py`. Keep all existing dependencies and the local MPI archive. Reboot Streamlit. The ZIP is a patch; it intentionally does not redistribute the MPI data again.

- Select Tunable or Fixed 1045 nm under Excitation. Switching outputs preserves the tunable wavelength and independent harmonic choices. The fixed output cannot be tuned by the optimizer. At 1045 nm the SHG is 522.5 nm (suggested 518–528 nm window), THG is 348.33 nm (outside nominal 4Tune). Detector ranges and all four planning channels remain unchanged.
- Optional Compare both outputs shows both excitation markers, a table of separate harmonic wavelengths and active-channel coverage, relative excitation or action cross-section at each wavelength, and a separate emission plot for the other beam using the current windows. In Absolute mode, the alternate beam also has a channel estimates table. Unknown values stay unknown. The main optimizer and TauSense apply only to the selected output.
- Comparison is for independent acquisitions. No simultaneous excitation, cross-beam frequency mixing, laser power, pulse duration or beam-overlap model. Relative excitation is normalized within each fluorophore; absolute GM estimates are molecular brightness, not detected photons.
- Settings JSON, setup CSV and report include laser output and stored tunable wavelength. Old settings default to Tunable. Comparison plots and tables are included in the report when enabled. MPI credit is retained.
- Tests: 13 passed (7 existing MPI and 6 new laser tests). Syntax and archive integrity checked. Live Streamlit rendering not tested. No new dependencies.

## Prior release documentation

# DIVE v0.34 — MPI database integration

Based on v0.33.1. Install in your existing app folder: replace `app.py`; add `mpi_db.py`, `mpi_data.json.gz`, `harmonic_v034.py`, `optimizer_v034.py`, `emission_style_v034.py`, `experiment_report_v034.py`. Keep all previous modules. No new dependencies. Restart Streamlit. The test and CSV audit files are optional and need not be deployed. If the MPI archive is absent, the old catalogue remains available (the user may need to reselect previously saved MPI choices).

**Permission:** the compressed data is derived from the supplied private MPI SQL dump, not a public download. Before committing it, the audit CSV files, or any extracted spectra to a public GitHub repository or publicly accessible app, confirm that the MPI team permits redistribution and that original-source restrictions are respected. This package has not been uploaded to GitHub. No quotation information is included.

## Data and selection

Original 2022-11-16 SQL contains 1,851 dataset rows, 1,043 catalogue records including optical components, 95 sources and 1,234,121 spectral points. The extracted spectral bundle contains 779 selectable entries (including separately labelled variants), 748 usable 1P, 641 EM, 173 2P and 9 archived 3P curves. Optical components, calcium ratio entries and invalid/empty spectra are not imported as fluorophores. Original numerical samples are retained at their native sampling intervals, except repeated wavelength samples are averaged and invalid samples discarded. Negative values are retained in the archive and clipped for plotting, with affected counts documented. 3P is archived, not modeled or mixed into GM. Each curve retains dataset ID and available source reference, conditions, notes and URL.

- `[MPI]` catalogue entries work without FPbase or a MySQL server. Curated names and common aliases use reviewed MPI choices; untagged GCaMP aliases default to Ca-saturated. Ca-free and alternative measurement entries remain independently selectable. Two studies of jRCaMP1a are kept separate.
- `[previous reference]` retains the previous curated reference for aliases with a replacement. `[FPbase]` (when matching FPbase catalogue names are available) fetches an independent reference. The rest of the original FPbase and custom catalogue stays available.
- Do not average different studies, unknown states, different chromophore bases, or duplicate source measurements. `mpi_compare.csv` compares 19 overlapping curves from 13 old curated references. It includes normalized RMSE and peak shifts; raw RMSE only for compatible units. A live exhaustive FPbase comparison was not performed. Different source values, e.g. EGFP and GCaMP6f, are not averaged. MPI is preferred for these defaults because it supplies broader or more detailed source-attributed spectra.
- 57 2P curves classified as action GM (Cornell DRBIO, verified Janelia calcium series, etc.), 12 as absorption GM (selected Drobizhev records; multiply by database QY as estimate). Other curves are available normalized but not in GM mode. There are 55 entries with both usable quantitative 2P and emission. No arbitrary magnitude-based units inference. The SQL schema has no explicit per-spectrum unit field; classification is conservative and based on identified source conventions. Verify uncertain source records before enabling absolute scaling. Some MPI spectra were digitized by the MPI team from published figures, not raw laboratory measurements.
- Cornell action cross section convention: https://www.drbio.cornell.edu/TwoPhotonXsec.html ; Janelia GCaMP6f/RCaMP1h: https://www.janelia.org/node/46166 ; Drobizhev 2011 doi:10.1038/nmeth.1596 ; Zhang et al 2023 doi:10.1038/s41586-023-05828-9 ; MPI viewer: https://public.brain.mpg.de/SpectraViewer/ .

## Planner

Normalized/Absolute selection and existing optimization retained. GM emission uses action brightness at current MP multiplied by area-normalized available EM. Not predicted counts. Missing data are not zero, and fallback to normalized optimization may still occur; details are in the Optimization notes expander. No extrapolation or automatic 3P modeling. Four planning channels are kept. Harmonic-only and fluorescence-aware optimizer both clamp 10 nm bands at 380 and 800 nm while keeping the actual harmonic within range. The display guides use the same clamped interval. Wavelength-coloured styling from v0.33.1 preserved.

Validation: 7 automated tests (all 779 entries, real-data action values, missing GM, calcium states, harmonic boundaries and real-data optimization) and Python syntax validation. No live Streamlit/FPbase test. The complete dump contains legacy source data, and no experimental detector-response or 3P brightness model is included.

## Acknowledgements

Many thanks to Stephan Junek and the Imaging Facility at the Max Planck Institute for Brain Research for generously sharing the SpectraViewer database. [SpectraViewer](https://public.brain.mpg.de/SpectraViewer/). Original spectral sources are retained for attribution.

# STELLARIS DIVE Spectral Planner v0.31 — reference library update

Replace `app.py`, `brightness.py`, `session_store.py`, and `experiment_report.py` in the same folder as your working v0.30 app. Add `curated_2p.py`. Keep `optimizer_v030.py`, `library_v029.py`, `temporal.py`, `core.py`, `plotting.py`, `fpbase_adapter.py` and requirements unchanged. Reboot Streamlit. The optional `reference_2p.csv` is an audit/export copy of the bundled values; no CSV upload or deployment of the CSV is required. `test_v031.py` is optional and can be run with pytest alongside the existing test.

## What changes

* The 17 references appear in the existing searchable selector without manual import. GCaMP6s/6f and jGCaMP7b/c/f/s use calcium-bound references, even if FPbase is unavailable. Legacy names ending in `[estimated EM]` resolve to the new reference for these six indicators. GCaMP8 remains unchanged.
* For common dyes and fluorescent proteins, the app uses the bundled numerical 2P data and retrieves matching EX/EM and metadata from FPbase on demand. A wider existing FPbase 2P curve is retained instead of replacing it with a narrower reference. Separate curves are never spliced. If FPbase cannot supply the emission, the bundled 2P curve remains available but emission-dependent predictions cannot be made. Refresh catalogue to retry missing emission.
* Source, coverage, quantity and units are stored per spectral curve and shown in the provenance panel. Custom imports remain session-private. User-imported GM values are not automatically treated as action cross-sections.
* The GM signal mode automatically uses the action-curve peak when the source explicitly identifies action cross-sections. User overrides are still supported. Drobizhev absorption curves and ambiguous archived Zipfel GM data do not automatically become absolute fluorescence brightness. No extrapolation: unknown wavelength values remain NaN.
* No change to optimizer algorithm, 4Tune controls, TauSense or preset layout. The report version is updated.

## Bundled 2P references

| Name | Range (nm) | Raw quantity | Points |
|---|---:|---|---:|
| GCaMP6s | 720–1080 | action_cross_section | 19 |
| GCaMP6f | 720–1080 | action_cross_section | 19 |
| jGCaMP7b | 720–1080 | action_cross_section | 19 |
| jGCaMP7f | 720–1080 | action_cross_section | 19 |
| jGCaMP7s | 720–1080 | action_cross_section | 19 |
| jGCaMP7c | 720–1080 | action_cross_section | 19 |
| EBFP2 | 550–958 | absorption_cross_section | 42 |
| ECFP | 550–1008 | absorption_cross_section | 47 |
| EGFP | 730–1070 | absorption_cross_section | 35 |
| Citrine | 590–1106 | absorption_cross_section | 53 |
| mCherry | 740–1400 | absorption_cross_section | 67 |
| tdTomato | 680–1400 | absorption_cross_section | 73 |
| Alexa Fluor 488 | 700–1000 | cross_section_unspecified | 16 |
| Alexa Fluor 568 | 740–1000 | cross_section_unspecified | 14 |
| Alexa Fluor 594 | 760–1000 | cross_section_unspecified | 13 |
| YFP | 700–1000 | cross_section_unspecified | 16 |
| DsRed | 810–990 | cross_section_unspecified | 18 |

## Provenance and limitations

1. Dana et al., Nature Methods (2019), doi:10.1038/s41592-019-0435-6, Supplementary Figures 1 and 3b. https://doi.org/10.1038/s41592-019-0435-6 — coarse manual readings of published calcium-bound spectra, not original numerical arrays. The excitation curves are sampled at 20 nm and approximate GM values; the emission curves are approximate relative readings in 500–660 nm, not a complete emission spectrum. No fabricated blue tail, Ca-free state, lifetime or 1P curve. Low-signal tails are especially uncertain. Do not treat unknown THG-band emission as zero. For quantitative work replace these with author numerical arrays or local measurements.
2. SWC Advanced Microscopy Facility, https://swcmicroscopy.com/2p-cross-section/ and https://github.com/SWC-Advanced-Microscopy/2p_crosssection_viewer (repository Apache-2.0). Drobizhev numerical absorption spectra for six FPs: retained numerical samples roughly every 10 nm, rounded to five significant digits. See Drobizhev et al., Nature Methods 2011, https://pmc.ncbi.nlm.nih.gov/articles/PMC4772972/. Zipfel/Cornell numerical data for Alexa Fluor 488/568/594, YFP and DsRed are retained at approximately their archived sampling grid (some closely spaced samples omitted for DsRed), rounded to five significant digits. Cornell describes its current database as action cross-sections, while SWC labels its archived curves absorption. Because the quantity convention was not independently confirmed for those exact historical files, those values are kept as GM cross-sections of unspecified type and not used automatically for action brightness. YFP is not substituted for EYFP, and EBFP2 is not substituted for mTagBFP2. Source-specific conditions may vary. Each source URL points to the exact original filename. See https://www.drbio.cornell.edu/TwoPhotonXsec.html.
3. Additional 2P datasets exist for jGCaMP8s/m/f and red calcium indicators. Zhang et al. Nature 2023 doi:10.1038/s41586-023-05828-9, Extended Data Fig. 5, is a priority, but usable point arrays or a readable figure were not obtained for this update. Do not mislabel estimated emission models as measured 2P. Long-wave Alexa data, NAD(P)H, FAD, and other commonly used dyes are also worthwhile future additions. Three-photon excitation is not modeled.

Validation: Python syntax compilation and nine pytest tests (five new and four previous regression tests) passed in an isolated test directory with the existing optimizer. Streamlit and FPbase were not installed in the test runtime; actual browser behavior and FPbase lookups remain untested. Two pandas FutureWarnings were emitted during simulated session store concatenation; no test failures.

# v0.36.3 optimizer patch
Apply over v0.36.2. Replace app.py, optimizer_v034.py, optimizer_v0351.py and experiment_report_v036.py. Add edge_rank.py. test_edge_rank.py is optional for local regression tests. Retain all other files and restart Streamlit.

For harmonic ranking only, a measured emission endpoint <=10% of peak with a locally rising trend toward the interior is held constant outside recorded coverage. This is a conservative heuristic, not a measured tail or guaranteed upper bound. High or poorly behaved edges remain unknown. No spectral arrays or plotted curves are changed. Excitation is never extrapolated.

For harmonic + fluorescence plans, preserve at least 90% of the best comparable weakest-target excitation × remaining measured emission proxy before ranking overlap; near-equivalent overlap favors strong targets. Absolute ranking uses the GM proxy relative to target utility when available. Fluorescence-only plans retain current MP wavelength. Harmonic-only plans favor suppression of unwanted fluorescence. No laser-power or harmonic-brightness calibration is implied.

Actual MPI tdTomato test: both display modes choose 1052 nm, SHG 521–531 nm, fluorescence 550–695 nm. Edge estimate 2.879% of peak. Four new tests and existing MPI regression tests run locally; hosted Streamlit not tested.

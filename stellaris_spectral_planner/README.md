# DIVE spectral planner v0.33.1 — visual update

Based on the deployed v0.33 app (GitHub app.py blob b8d83d57a0dd5db8cc9573d6ef4a8ca35f1f898b).

## Install

- Replace `app.py`.
- Add `emission_style.py` and `experiment_report_v0331.py` in the same folder.
- Keep every other existing Python file, including `plotting.py`, unchanged.
- Reboot the Streamlit app after committing. No additional dependencies.

## Visual changes

- Emission trace hue follows the measured emission peak, independent of selection order. Similar peaks are distinguished by line styles; colours are perceptually adjusted and far-red/NIR colours are illustrative.
- SHG/THG markers are solid, dynamically wavelength-coloured, and labelled. The optional 10 nm guide fill uses the same hue. Out-of-view lines are omitted; the existing sidebar wavelength warnings remain.
- 4Tune bands have no outline: neutral translucent shading, a stronger neutral top strip, and distinct numbered labels. Adjacent labels use separate vertical lanes. The sidebar has wavelength-coloured swatches and the emission plot has a compact channel range summary with corresponding colours.
- The channel summary displays the optimizer's assigned target only if its saved result still matches the live configuration; otherwise it displays channel number and range only. It follows the global visibility toggle.
- Normalized and absolute emission use the same style, with no change to numerical data. The excitation graph is unchanged. The downloadable report uses the updated graph styling.

## Validation

Five automated plot/style tests passed (colour stability, unchanged normalized data, solid harmonic lines, borderless bands, channel label collision avoidance, visibility, similar-peak styles, and safe channel labels). Additional integration checks passed for the existing absolute plot scaling and HTML report export. Python syntax checks passed. Streamlit is not installed in the testing environment; no live browser check or FPbase request was performed.

No MPI data/import changes, optimizer changes, or brightness-estimation changes are included. The underlying data limitations of v0.33 remain.

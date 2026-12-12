# BEIP 2.0
Research dashboard for Balkan energy, economy and SEEPEX historical evaluation.

Upload the contents of this folder to the existing repository root. Keep the entrypoint `balkan_simulator.py`. Include the `data/` and `.streamlit/` directories. Streamlit Cloud installs `requirements.txt` automatically. Local launch: `pip install -r requirements.txt` then `streamlit run balkan_simulator.py`.

Data: user-supplied Master Panel and SEEPEX exports. Forecast metrics are reconstructed historical results; validation metrics are recorded summaries. Chapter 4 ML metrics and clusters are recorded summaries, not live model outputs. Fixed Effects is a new exploratory fit. No live market forecast, causal policy claim or grid-loss estimate. Missing and invalid percentages are documented. SQL runs in a restricted in-memory connection; public deployment should additionally enforce resource/time limits.

Validation: Python syntax checked; full Streamlit execution requires the dependencies and has not been tested in the authoring environment.

# Rules for this repository

- Project code is in AgriTwin_DigitalTwin/. Full specification: docs/PROJECT_SPEC.md. Paper: docs/paper.pdf.
- Do only the batch I ask for. Do not start later phases.
- Extend existing code; do not rebuild working parts. Keep it modular and readable for undergraduate students.
- Python, scikit-learn, SHAP, Stable-Baselines3 PPO, Streamlit, SQLite. Use pathlib and relative paths. Must run on Windows.
- Never fabricate data, metrics, references or test results. Never hardcode predictions.
- The dataset is a sample. Label all results as sample-data and simulation-based.
- No IoT, physical irrigation control, farmer feedback loops or crop-specific logic.
- Manual data entry only. No sensors, sensor APIs, automated monitoring, hardware or automated fertiliser application.
- PPO stays irrigation-only. No nutrient depletion, uptake, fertiliser-response or leaching models. Never invent thresholds or fertiliser doses.
- Never modify results/legacy/ once created.
- Do not run git commit or push; I commit myself.
- End every batch with: files changed, commands actually run with outcomes, what was not tested, open problems. Append this to docs/PROGRESS.md.

# AgriTwin_DigitalTwin
    pip install -r requirements.txt
    python main.py validate        # scenario tests + replay of the 160 recorded transitions
    python main.py train 100000 0  # PPO, seed 0 (repeat for seeds 1..4)
    python main.py results         # tables + figures in results/<source>/ (adds PPO if trained)

Parameters are inferred from the sample workbook, not from agronomic references.
PPO code (ppo/train_ppo.py) was written but NOT executed in the authoring sandbox.

## Batch 2 workbook settings

Existing results are sample-data and simulation-based. Use a copy of
[the collection template](dataset/Data_Collection_Template.xlsx).
Keep the sheet names and Data_Dictionary. Each classifier row is one
observation. Record one transition per episode and step in chronological
order. Document interval, soil depth, measurement methods and label
provenance separately. Leave simulated_reward blank for field data.

In PowerShell set both variables before starting Python for verified data.

    $env:AGRITWIN_DATASET = 'dataset\institution.xlsx'
    $env:AGRITWIN_SOURCE = 'real'

Defaults are the bundled workbook and sample. Relative paths resolve from
AgriTwin_DigitalTwin. In config.py map incoming headers to canonical names
with COLUMN_MAP. For missing unit metadata supply UNITS by canonical name.
Units must match exactly. Temperature bounds of -90 to 60 degrees Celsius
are screening assumptions. Review dataset.RANGES for each new source.

Use dataset.load_dataset() for classifier rows and dataset.load_rl_data()
for transitions. Each DataFrame carries source, path, sheet and file SHA-256
in attrs. DatasetError.report identifies missing and invalid cells by Excel
row and flags duplicate record IDs or episode/step pairs.
Outputs go to results/<source>/ and models/<source>/. Changing workbooks
within a source does not invalidate existing models. Check the printed hash
and keep versions separate manually. Simulation parameters remain sample-derived.

Install requirements-dev.txt and run python -m pytest -q from this directory.

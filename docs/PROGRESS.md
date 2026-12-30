# Project progress

## 2026-12-28 · Batch 1 · Phase 1

Sample-data and simulation-based results only. See [AUDIT.md](AUDIT.md) for the full validation transcript, comparisons and limitations.

### Files changed

* Created AgriTwin_DigitalTwin/results/legacy/ with 12 outputs, 14 original source and supporting files under source/, and SHA256SUMS.txt. Added .gitattributes to preserve exact archive bytes across Git checkouts.
* Pinned seven direct dependencies in AgriTwin_DigitalTwin/requirements.txt. Added docs/AUDIT.md and this log. No live Python, workbook, model, figure or CSV changed.
* Removed three project cache directories and 15 bytecode files, including 14 tracked files. The ignored .venv is outside the deliverable.

### Commands and outcomes

Commands ran from the repository root using Windows PowerShell and the existing CPython 3.12.4 virtual environment.

* `git status --short`, `git ls-files` and `Get-Content` identified the initial files, project instructions and source. Inline `.venv/Scripts/python.exe -B -` checks used pathlib, shutil and hashlib to snapshot and byte-compare the originals before edits. All 26 SHA-256 entries verified again after edits.
* `pip install --target "$env:TEMP/agritwin-audit-pdf-1228" --disable-pip-version-check pypdf` via the virtual environment installed a temporary PDF reader outside the project. Reading it required access to that temporary directory. Extracted all six pages. Inline Python read every workbook sheet, model metadata, training curves and evaluation tables.
* `git rm --cached -- 'AgriTwin_DigitalTwin/**/__pycache__/*.pyc'` staged 14 deletions. The first cleanup guard stopped on OneDrive reparse points. After checking paths and link types, PowerShell `Remove-Item -LiteralPath` removed only project bytecode and empty cache directories. `git ls-files '*.pyc'` and the project filesystem scan were empty.
* `.venv/Scripts/python.exe -B -m pip check` found no broken requirements. `.venv/Scripts/python.exe -B -m pip install --dry-run --no-index --no-deps -r AgriTwin_DigitalTwin/requirements.txt` confirmed all seven pins installed.
* `.venv/Scripts/python.exe -B AgriTwin_DigitalTwin/main.py validate` passed eight scenarios and matched 160/160 storage and drainage rows. A repeat run matched the transcript exactly. Inline Python replayed seven policies in memory and matched 11,200 saved rows. Matplotlib could not persist its user font cache in the sandbox, which did not prevent evaluation.

### Not tested

No fresh dependency installation, PPO retraining, figure regeneration, independent dataset, physical validation or field trials. No later-phase features implemented.

### Open problems

The same sample informed the dynamics, reward and weather pool. Reported losses omit overflow. PPO irrigated on 11/4,800 simulated decisions and the objective penalizes every irrigation action immediately. No independent evidence supports real-world effectiveness. The existing validation verdict omits several checks. See the audit for details.

## Batch 2 | Phase 11 foundations | 2026-12-28

### Files changed

Added AgriTwin_DigitalTwin/config.py, dataset/__init__.py,
dataset/Data_Collection_Template.xlsx, tests/test_dataset.py,
requirements-dev.txt and root pytest.ini. Updated README.md,
digital_twin/weather_model.py, experiments/{validation,generate_results}.py,
ppo/train_ppo.py and this log. Created results/{sample,real} and
models/{sample,real} with .gitkeep files. Moved nine active sample result
files and three sample PPO archives into their corresponding sample folders.
Left results/legacy/ untouched.

### Commands and outcomes

* PowerShell Get-Content, Get-ChildItem, git status --short, git ls-files,
  git grep, rg and inline virtual-environment Python inspected source and
  workbook schemas. Inline Python and PowerShell created files, moved active
  artifacts and checked both sample sheets (180 classifier rows, 160 transitions).
* python -m pytest --version found no pytest. Initial pip install was network
  blocked. The approved .venv/Scripts/python -m pip install pytest
  --disable-pip-version-check installed 9.2.0.
* python -m pytest -q --tb=short passed six tests. Replacing deprecated
  ExcelFile.parse with pd.read_excel cleared 29 warnings on rerun.
* python main.py validate passed twice from the project or via its root-relative
  path. Sample-data, simulation-based results matched eight scenarios and
  160/160 rows each for storage and drainage.
* Inline Python importing train and calling load_ppo_policies exposed an
  indentation error. After correction all three sample models loaded.
  Matplotlib could not persist its user font cache. git diff --check passed.

### Not tested

No verified real workbook, physical measurements, Excel desktop UI, fresh
environment installation, PPO retraining or result regeneration.

### Open problems

Source and units depend on provider declarations. Temperature screening
bounds are assumptions. Sequence continuity needs independent review.
File SHA-256 is attached to loaded frames and printed by scripts. Changing
files within one source does not automatically invalidate earlier models.
Dynamics remain sample-derived.

## Batch 3 | Phase 2 classifier | 2026-12-28

### Files changed

Added classifier/{__init__,train_classifier,evaluate_classifier,predict}.py,
tests/test_classifier.py, models/sample/classifier/{random_forest,gradient_boosting,soft_voting}.joblib
and results/sample/classifier/{out_of_fold.csv,per_fold.csv,metadata.json}
under AgriTwin_DigitalTwin. Updated dataset/__init__.py, main.py,
requirements.txt, README.md and docs/PROGRESS.md.

### Commands and outcomes

* Get-Content, git grep, git status, git diff, pip show and inline Python
  inspected the spec, workbook, farm counts and environment. The sample
  dictionary explicitly identifies synthetic rule-generated labels.
* Virtual environment python -m pip install scikit-learn joblib
  --disable-pip-version-check installed scikit-learn 1.10.0 and Joblib
  1.6.0 with dependencies. python -m pip check and git diff --check passed.
* python -m pytest -q --tb=short passed all 10 tests.
* python AgriTwin_DigitalTwin/main.py train_classifier completed eight
  held-out farms with three-way grouped inner tuning and final full-data
  refits. Sample-data, simulation-based mean farm accuracy and macro F1
  were 0.821820 and 0.815131 for RF, 0.834629 and 0.833840 for GB,
  0.841617 and 0.836656 for equal-weight soft voting.
* Inline Python matched all 180 out-of-fold records to the workbook and
  recomputed all 24 fold scores. A wildcard import shadowed the prediction
  function in the verification command. With explicit imports all three
  saved bundles matched the metadata and hash and predicted 180 rows each.

### Not tested

No real institutional data, independent field labels, fresh environment
install or later-phase calibration and explanations.

### Open problems

The illustrative rule's exact formula is unspecified. Agreement with these
synthetic labels cannot establish field performance. Only eight farm IDs
were available. Repeated runs replace classifier artifacts within a source.

## Batch 3 follow-up | Windows pytest permissions

* Changed root conftest.py, pytest.ini, .gitignore and this log. Each run
  gets a fresh temporary directory with cleanup. Disabled pytest disk caching.
* Get-Content on the supplied transcript identified five WinError 5 setup
  errors and two cache warnings. From AgriTwin_DigitalTwin, running
  ..\.venv\Scripts\python -m pytest -v outside the sandbox passed all
  10 tests in 15.35 seconds without warnings. git diff --check passed.
* Not tested with other Windows accounts or explicit --basetemp overrides.
* Existing inaccessible directories remain untouched. Cache-dependent
  options such as --last-failed are unavailable with this configuration.

## Batch 5 | Phase 4 classifier explanations

### Files changed

Added AgriTwin_DigitalTwin/classifier/explainability.py and
tests/test_explainability.py. Updated README.md, requirements.txt and this
log. Generated results/sample/classifier/shap/ with global_importance.csv,
local_contributions.csv, explanations.txt, per-class summary and bar PNGs
and waterfall.png for AGT-0104 (Low). Saved models were unchanged.

### Commands and outcomes

* Get-Content and git status inspected the existing model contract and
  metadata. Virtual environment python -m pip install shap
  --disable-pip-version-check --no-cache-dir installed SHAP 0.54.1.
  python -m pip check and git diff --check passed.
* python -m classifier.explainability ran twice. Exact model-agnostic SHAP
  used 32 seeded final-training rows and verified all 540 uncalibrated
  soft-voting probabilities across 180 sample-data, simulation-based rows.
  Matplotlib could not persist its user font cache but saved all plots.
* python -m pytest -q --tb=short initially had 11 passes and one failure
  for generic SHAP output names. After binding names to model.classes_,
  all 12 passed, including held-out farm additivity and background checks.
* Inline Python verified seven PNGs and all 540 exported sums. Maximum
  absolute reconstruction error was 1.23e-15 or less. Inspected waterfall.

### Not tested

No real institutional workbook, independent field validation or fresh install.

### Open problems

These are in-sample model descriptions with synthetic labels. Background
choice and masking correlated measurements can affect contributions.
No causal conclusions follow.

## Batch 6 | Phase 5 Digital Twin | 2026-12-29

### Files changed

Updated AgriTwin_DigitalTwin/digital_twin/{soil_water_model,farm_environment,weather_model}.py,
README.md and this log. Added digital_twin/scenarios.py, tests/test_digital_twin.py
and results/sample/digital_twin/{settings.json,transitions.csv,comparison.csv}.
The original water_balance and default environment behavior remain available.

### Commands and outcomes

* Get-Content and git status inspected the specification, existing simulator,
  replay and downstream interfaces. Inline Python edited files and checked CSVs.
* From AgriTwin_DigitalTwin, python main.py validate passed eight scenarios
  and matched storage and drainage for all 160 recorded sample transitions.
* python -m digital_twin.scenarios ran ten scenarios in both modes with
  seed 42 and 30 steps. Sample-data, simulation-based storage matched on
  all 300 paired steps. Peak absolute residual was 35.1 mm in legacy and
  7.11e-15 mm or less in physical mode. Drought ET fell from 46.596 mm
  charged to 45.958 mm available. Heavy rain produced 782.836 mm of
  explicitly accounted overflow over the physical run.
* python -m pytest -q --tb=short passed 23 tests. git diff --check passed.

### Not tested

No field measurements, external workbook, new calibration or policy training.

### Open problems

The assumed root depth, reference moisture, weather scenarios and excess
water split need independent validation. Matching storage follows from
the same clipping limits. Balanced accounting alone cannot validate the
underlying dynamics. Legacy moisture uses a different scale.

## Batch 6B-1 | Phase 5B soil nutrient what-if | 2026-12-30

### Files changed

Updated AGENTS.md, docs/PROJECT_SPEC.md and this log. Under
AgriTwin_DigitalTwin/ added digital_twin/{nutrients,whatif}.py and
tests/test_whatif.py. Updated digital_twin/farm_environment.py, main.py
and classifier/{predict,explainability}.py to share the saved ensemble
and training workbook checks. Preserved the existing Batch 6 work,
water equations, PPO interface, saved models and results/legacy/.

### Commands and outcomes

From the repository root using PowerShell and .venv/Scripts/python.exe -B
as Python, all analysis results below are sample-data, simulation-based.

* Get-Content, Get-ChildItem, Select-String, rg --files, git status --short,
  git diff and inline Python inspected the code, workbook ranges and
  sample IDs. git diff --check passed with line-ending notices.
* `python AgriTwin_DigitalTwin/main.py whatif` ran before and after CLI
  formatting changes. AGT-0104 returned the original plus 12 comparisons.
  Measured moisture was 45.1%. The paired simulated values were 28.733%
  and 30.000%. The hypothetical estimate with 10 mm was 46.367%.
* `python AgriTwin_DigitalTwin/main.py whatif --record-id AGT-0138 --nitrogen-mg-kg 0 --moisture-limits 0 30`
  flagged the nitrogen edit outside the training range and retained the
  32.233% estimate while withholding both irrigated predictions.
* `python -m pytest -q --tb=short AgriTwin_DigitalTwin/tests/test_whatif.py`
  passed the initial 24 tests. After three more cases, the full
  `python -m pytest -q --tb=short` passed all 50. Existing tests fit
  temporary classifiers. The what-if workflow only loads the saved model.
* `python AgriTwin_DigitalTwin/main.py validate` passed eight scenarios
  and matched storage and drainage for all 160 sample transitions.

### Not tested

No independent workbook, field measurements, physical validation, fresh
installation or PPO training. No test of multi-step nutrient effects.

### Open problems

The classifier records lack linked storage and effective rainfall.
The one-step pairing assumes midpoint storage by default, fully effective
rain and the existing root-zone conversion. The hypothetical moisture
transfer remains unvalidated. Sample labels are synthetic, probabilities
are uncalibrated and individual feature ranges cannot detect every unseen
combination. Scenario differences cannot establish nutrient response.

## Batch 6B-2 | Phase 5B nutrient scenario results

### Files changed

Under AgriTwin_DigitalTwin/ added classifier/calibration.py and
models/sample/classifier/soft_voting_calibrator.joblib. Updated config.py,
digital_twin/whatif.py, tests/test_whatif.py, README.md and this log.
Existing models and legacy results remain unchanged.

### Commands and outcomes

* Get-Content, Get-ChildItem, rg, git log --all, git status --short and
  git diff --check inspected prior work and changes. No Batch 4 method
  or fitted calibrator was present. The saved fold CSV contains labels only.
  The diff check passed with line-ending notices.
* Inline virtual-environment Python fitted three normalized one-vs-rest
  sigmoids on 180 training predictions from eight held-out farms. Temporary
  RF-GB fits used inner grouped tuning. The first run warned about deprecated
  C=inf. After switching to equivalent alpha=0, a fresh fit in a temporary
  directory reproduced all 540 calibrated probabilities exactly.
* `python AgriTwin_DigitalTwin/main.py whatif --record-id AGT-0138`
  printed both probability tables, changes, descriptive percentiles and
  soil contributions. The raw class changed from High to Moderate under
  irrigation alone. SHAP stayed on raw High. All results represent
  sample-data, simulation-based model sensitivity on synthetic labels.
* `python -B -m pytest -q --tb=short` passed 52 tests, including sums,
  changes, fixed-class SHAP reconstruction, missing scores and empty
  and populated institutional reference ranges.

### Not tested

No independent farm calibration evaluation, external institutional ranges,
field measurements or physical validation.

### Open problems

The sigmoid fallback cannot be confirmed as the missing Batch 4 method.
Reproducibility does not establish improved calibration. Sample percentiles
are descriptive only. SHAP explains raw model sensitivity and cannot
establish physical nutrient dynamics or cause and effect.

## Batch 7 | Phase 6 irrigation-only PPO | 2026-12-30

### Files changed

Added docs/PPO_PHASE6.md and updated this log. Under AgriTwin_DigitalTwin/
updated main.py and ppo/evaluate_ppo.py. Added ppo/{diagnose,irrigation,
phase6,report}.py and tests/test_phase6.py. Saved two smoke policies,
four checkpoints, two reward logs, settings and six evaluation CSVs in
models/sample/phase6/ and results/sample/phase6/ under
smoke_20261230_215705_095432. Existing models and legacy results are unchanged.

### Commands and outcomes

All reported results are sample-data, simulation-based. Used the existing
virtual environment with Python -B.

* Get-Content, Get-ChildItem, git status --short and git diff --check
  inspected code and outputs. The diff check passed.
* From AgriTwin_DigitalTwin, `python -m ppo.diagnose` compared a 5 mm
  initial pulse with zero on 12 paired sequences per cell before design
  selection. At 38 mm over eight steps the mean legacy return change was
  -1.2032 with sampled rain and +1.0818 without rain. The reward terms
  and weights were fixed before smoke evaluation in docs/PPO_PHASE6.md.
* From the root, `python AgriTwin_DigitalTwin/main.py train_ppo --smoke`
  completed 64 training steps each for seeds 0 and 1 and five paired
  30-step episodes per policy including four baselines. Mean returns
  were -63.7513 and -66.1723 versus -27.3702 for the rule baseline.
  Inline Python verified 900 steps, 30 episodes, reward logs, six ZIPs,
  action and band fractions and both return SD calculations.
* `python -m pytest -q --tb=short AgriTwin_DigitalTwin/tests/test_phase6.py AgriTwin_DigitalTwin/tests/test_whatif.py AgriTwin_DigitalTwin/tests/test_digital_twin.py`
  passed all 46 tests including Batch 6B soil state, scenarios, calibration
  and SHAP checks.

### Not tested

Only the short smoke run was requested. Full training and 200 episodes
per policy remain unrun. No full repository test suite, independent
weather or field validation. Full command from AgriTwin_DigitalTwin
is `python main.py train_ppo --timesteps 100000 --episodes 200`.

### Open problems

Smoke returns cannot establish performance or convergence. The reporting
band, reward scales and weather transformations are experimental assumptions.
The weather pools are disjoint but water equations use the same sample.
Only one smoke episode per regime leaves within-regime episode SD undefined.

## Batch 8 | Phase 7 integrated prediction

### Files changed

Added AgriTwin_DigitalTwin/integrated_predict.py and
AgriTwin_DigitalTwin/tests/test_integrated_predict.py. Extended
AgriTwin_DigitalTwin/digital_twin/whatif.py with shared validation,
effective rainfall and single-request comparisons. Updated
docs/PROJECT_SPEC.md and this log. No saved model or legacy output changed.

### Commands and outcomes

* Get-Content, Get-ChildItem, Select-String, git status --short and
  git diff inspected the Phase 6 artifacts, classifiers and soil workflow.
  git diff --check passed with a line-ending notice.
* Inline virtual-environment Python inspected fitted feature and class
  orders. It ran integrated_predict on AGT-0138 and serialized the result
  with json.dumps(..., allow_nan=False). In this sample-data, simulation-based
  check, raw High stress confidence was 63.68% and the smoke policy
  independently selected 0 mm.
* `.venv/Scripts/python.exe -B -m pytest -q --tb=short` passed all 70
  tests. Checks included individual RF and GB predictions, soft voting,
  raw SHAP reconstruction, effective rain, manual and PPO what-if amounts,
  invalid observations and model contracts, moisture warnings and unchanged
  PPO and water outputs after soil-only edits.

### Not tested

No full Phase 6 policy was available. No linked field data, independent
physical validation or stress-aware PPO training. The optional eight-input
design is documented only.

### Open problems

The default selects seed 0 of the latest available full run or explicitly
labels the smoke fallback. Smoke actions only exercise the software.
Starting storage defaults to 30 mm and effective rain defaults to total
rain when omitted. The moisture conversion and hypothetical difference
remain unvalidated. Synthetic-label sensitivity cannot establish causes.

## Batch 9 | Phases 9 and 10 | Research results and nutrient sensitivity

### Files changed

Extended the in-progress Batch 9 files under AgriTwin_DigitalTwin. These
include main.py, config.py, classifier/calibration.py, ppo/report.py,
experiments/held_out.py, experiments/metrics.py, experiments/figures.py,
experiments/paper.py and tests/test_paper.py. Updated README.md and this
log. Generated results/sample/reports/20261230_224152_794497/ with 37 CSV
tables, metrics.json, metrics.xlsx and 25 numbered PNGs. No models or
results/legacy files changed.

### Commands and outcomes

* Get-Content, Get-ChildItem, git status --short and git diff inspected the
  specification, existing implementation and saved artifacts. Get-Process
  and Get-Date checked progress. An optional Get-CimInstance processor
  query was denied. Environment.ProcessorCount was available. git diff
  --check passed with Windows line-ending notices.
* From AgriTwin_DigitalTwin, `../.venv/Scripts/python.exe -B main.py results`
  completed on the sample workbook. All eight held-out folds reproduced
  the saved RF, GB and soft-vote labels. Inner grouped probabilities at
  each fold's saved settings supplied its calibration. Exact raw SHAP
  used the same fold training background across comparisons.
* From the repository root, `.venv/Scripts/python.exe -B -m pytest -q
  AgriTwin_DigitalTwin/tests/test_paper.py --tb=short` passed three tests.
  Updated the deprecated Excel reader call and added a grouping test.
  `.venv/Scripts/python.exe -B -m pytest -q --tb=short` passed all 74 tests.
* Inline virtual-environment Python ran the water and PPO evaluations,
  checked all folds' settings and NPK constraints, opened the CSV, JSON
  and Excel exports and verified table names, row counts, scope and
  unavailable physical metrics. Checked the fold grids, probability
  sums, selected sensitivity means, paired groups and agreement with
  Phase 6 policy means. Inspected figure previews and ran
  experiments.figures.render on the exported JSON after spacing and tick
  changes. Repeated the checks and verified all 25 PNGs at approximately
  320 DPI. The full suite preceded these final figure layout adjustments.

### Sample-data, simulation-based findings

The existing config fixed training percentiles 0, 25, 50, 75 and 100
before this run. Joint NPK uses the fold's 75th percentiles and irrigation
uses 10 mm. All three comparisons reuse the observation's weather, model
and SHAP seeds and a deterministic paired water simulation. Among 180
records, 170 were in range and 10 had original inputs outside the training
ranges. The 180 elevated NPK edits are separate extrapolations. On the
170 in-range pairs the calibrated class changed on 24 irrigation-only,
5 nutrient-only and 26 combined edits. For potassium, the three middle
grid positions changed no calibrated classes. The calibrated mean High
probability change for NPK alone was about -0.068 percentage points,
compared with +0.244 raw. The curves retain changes of direction.

### Not tested

No institutional workbook, independent field measurements or full
five-seed PPO run was available. The full results command was run once.
Additional input guards added during that run were checked separately
against all eight folds and through the small report test.

### Open problems

Only Phase 6 smoke policies were available, with two seeds, 64 training
steps each and five evaluation episodes per policy. One episode per
weather regime leaves within-regime episode SD unavailable. Neither
convergence nor field performance is established. Independent physical
validation and field savings are marked not available. The labels are
synthetic and moisture transfer is hypothetical. Sensitivity describes
model behavior only. Exact SHAP made the full command take about 12
minutes on this machine.

## Batch 10 | Phase 8 part 1 | Manual dashboard and SQLite

### Files changed

In AgriTwin_DigitalTwin, added app.py, .streamlit/config.toml,
dashboard/{__init__,common,entry,overview,stress}.py, database/{__init__,store}.py,
tests/test_database.py and tests/test_dashboard.py. Extended config.py,
integrated_predict.py, requirements.txt and README.md. Updated this log.
The three pages use manual entries and integrated predictions stored in
local SQLite. Tests and browser checks used separate temporary databases.
No changes to trained models or results/legacy.

### Commands and outcomes

* Get-Content, Get-ChildItem, git status and git diff inspected the existing
  integration, tests, settings and changes. The scoped
  `git diff --check -- AgriTwin_DigitalTwin docs` passed with line-ending
  notices. The repository-wide check reported an unrelated whitespace-only
  edit on line 13 of root conftest.py, which was left untouched.
* Virtual-environment `python -m pip show streamlit plotly` found neither.
  After a sandbox network denial, `python -m pip install streamlit plotly`
  succeeded with approval. Streamlit 1.69.0 and Plotly 7.3.0 were installed.
  `python -m pip check` reported no broken requirements.
* Inline Python read the sample schema and SQLite version. Two initial
  AppTest probes stalled on the Windows asyncio local socket pair in the
  sandbox, confirmed with faulthandler. Stopped only those probes and
  removed their two empty temporary directories. Approved AppTest runs
  outside the sandbox completed the sample workflow.
* From the repository root, `.venv/Scripts/python.exe -B -m pytest -q
  --tb=short AgriTwin_DigitalTwin/tests/test_database.py
  AgriTwin_DigitalTwin/tests/test_dashboard.py` passed all five tests
  initially and again after final display adjustments. The full
  `.venv/Scripts/python.exe -B -m pytest -q --tb=short` passed 79 tests
  before those adjustments. Checks included empty states, reset, units,
  invalid submissions, manual and sample analysis, timestamps and versions,
  range warnings and isolation of hypothetical soil comparisons.
* Installed playwright-core with npm.cmd in a Windows temporary folder
  after a sandbox download denial. Inline Node and headless Edge launched
  `python -B -m streamlit run` on localhost with a temporary database
  wrapper calling app.main. Checked all three pages at desktop width and
  Overview at 390 px. Adjusted the form, header and chart margins. One
  intermediate browser disconnect logged WinError 10054 during shutdown.
  The final run completed cleanly and confirmed readable chart axes.

### Not tested

No independent field validation, institutional data, full PPO policy,
multi-user deployment or physical mobile device tests. No later pages
were added.

### Open problems

All results remain sample-data, simulation-based. The available smoke
policy only exercises the pipeline. The workbook has no soil-test source,
so sample loads default to Estimate with the workbook record ID retained.
The overview reads the latest saved analysis in the shared local database.
The soil comparison holds observed moisture and weather fixed and uses
zero irrigation. Training limits provide extrapolation warnings only.
Institutional reference ranges remain unset. First inference can take
time to load the models and compute SHAP.

## Batch 11 | Phase 8 part 2 | Simulation, irrigation, history and performance

### Files changed

Added dashboard/simulation.py, dashboard/water.py, dashboard/irrigation.py,
dashboard/history.py and dashboard/performance.py under AgriTwin_DigitalTwin.
Updated app.py, database/store.py, tests/test_dashboard.py, README.md and
this log. Existing SQLite tables support both soil and water scenarios.
No Soil Nutrient Analysis page, model changes or legacy results changes.

### Commands and outcomes

* Get-Content, Get-ChildItem, Select-String, git status --short and
  git diff --check inspected existing code, reports and changes. The diff
  check passed with Windows line-ending notices.
* Ran `.venv/Scripts/python.exe -B -m pytest -q --tb=short
  AgriTwin_DigitalTwin/tests/test_dashboard.py -k "simulation_irrigation_history or saved_performance"`.
  The water and History test passed. The report test used an incorrect
  AppTest image selector. Corrected it and verified ordered figure captions
  18–25. The rerun with `-k saved_performance` passed.
* Inline Node with Playwright Core and headless Edge launched
  `python -B -m streamlit run` on localhost with an isolated sample database.
  Visited all four new pages, ran and saved a water comparison and inspected
  screenshots. Inline HTML dropped the farm SVG. Switched to st.image and
  confirmed the farm rendering in a second browser run. Added a message
  when all three irrigation choices are zero.
* `.venv/Scripts/python.exe -B -m pytest -q --tb=short` passed all 81
  tests. Coverage includes constant nutrients, water balance, paired policy
  replay, date and farm filters, separate CSV contents, scenario isolation,
  missing reports, mismatched source labels and saved sensitivity figures.
  AppTest and Edge ran with approval outside the local socket sandbox.

### Not tested

No genuine institutional report, full PPO run, independent field data or
physical mobile device. CSV payloads were tested in Python. Browser file
downloads were not exercised.

### Open problems

Results remain sample-data, simulation-based. The saved PPO policy is a
smoke run. Simulation repeats the chosen weather and irrigation at every
step and compares against zero irrigation. It provides no forecast.
History treats manual soil tests and estimates as entries. All rows started
from Load sample and all hypothetical scenarios are excluded from trends.
The source of manual values cannot be independently verified.

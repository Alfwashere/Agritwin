# AgriTwin_DigitalTwin
    pip install -r requirements.txt
    python main.py validate        # scenario tests + replay of the 160 recorded transitions
    python main.py train 100000 0  # PPO, seed 0 (repeat for seeds 1..4)
    python main.py results         # Phase 9 tables and Phase 10 figures from saved artifacts

Parameters are inferred from the sample workbook, not from agronomic references.
The results command uses the Phase 6 PPO runs. See the report instructions below.

## Batch 10 dashboard

From the repository root in PowerShell, use the project environment. Launch
from the project directory so Streamlit loads the local theme.

    .\.venv\Scripts\python.exe -m pip install -r AgriTwin_DigitalTwin\requirements.txt
    Set-Location AgriTwin_DigitalTwin
    ..\.venv\Scripts\python.exe -m streamlit run app.py

Overview and Crop-Stress Analysis start empty. In Farm Data Entry, enter
one observation by hand or choose **Load sample**. The example starts with
**Estimate** because its soil-test provenance is unknown. Its record ID
stays attached even if you edit the values. For manual entry, choose the
source that applies to N, P, K and pH. **Reset** clears the form. **Analyse**
runs the integrated models and saves a new record. Initial storage and
effective rainfall are optional. Blank fields use midpoint storage and
the entered rainfall for the water simulation.

Overview shows the latest saved analysis and five recent observations.
Crop-Stress Analysis shows individual predictions, raw and calibrated
probabilities and local SHAP contributions. Its hypothetical soil comparison
keeps moisture and weather fixed and uses zero irrigation. Saving a comparison
creates a separate scenario linked to the original observation. It cannot
change the soil cards. Range warnings describe model extrapolation or the
optional supplied reference ranges in config.py. The sample-data,
simulation-based results have no independent field validation.

SQLite stores records locally in `database/agritwin_sample.db`. Observation
dates and analysis timestamps (UTC) are separate. Each analysis records
the workbook SHA-256 and a combined fingerprint of the ensemble, calibration
and PPO artifacts. The app uses the existing sample integration and needs
the corresponding saved models. All users of the same local database see
its latest saved record. Keep the database private.

## Batch 11 dashboard pages

Use the same Streamlit launch command above. The local dashboard uses
sample-data, simulation-based models. Start by saving an analysis.

* **Digital Twin Simulation** starts from the latest observation. Adjust
  temperature, relative humidity, effective rainfall, starting storage,
  irrigation per step and duration. Each step repeats the chosen weather.
  The comparison starts at the same storage and receives no irrigation.
  Use the step slider to inspect the soil profile. The blue area represents
  simulated storage relative to capacity. N, P, K and pH remain fixed for
  both runs. Save a run explicitly to include it in hypothetical history.
* **Irrigation Management** replays one saved PPO action alongside the
  rule-based and no-irrigation policies with identical starting conditions.
  The action, water use and reward describe a single simulated step. The
  bundled smoke model only exercises the pipeline.
* **History** filters observations and linked scenarios by farm and
  inclusive observation dates. Trends include manual soil tests and
  estimates. Entries started with Load sample and all hypothetical edits
  stay out of trends. The observations CSV includes the sample record ID
  where applicable. The separate scenarios CSV labels each row Hypothetical
  and includes the original observation ID, save time and full scenario
  JSON. Water runs include both step sequences.
* **Model Performance** works without a saved farm entry. It reads
  protocol, CSV tables and numbered PNGs from the selected timestamped
  report under results/sample/reports or results/real/reports. The source
  must match the scope in each displayed table. Select Nutrient sensitivity
  to inspect the sweeps, farm variation, separate extrapolations and
  figures 18 through 25. No training runs when opening the page.

## Batch 9 research results

Run `python main.py results` from this directory. Each run creates a fresh
`results/<source>/reports/<timestamp>/` with one CSV per table, the same
tables in `metrics.json` and `metrics.xlsx`, and figures 01 through 25 as
320 DPI PNGs. Start with the protocol sheet. Exact SHAP for every held-out
edit can take several minutes. Keep the original workbook, fitted soft vote,
classifier metadata and fold settings, twin settings, Phase 6 policy ZIPs,
settings and training reward logs together. The command checks the workbook
against the training metadata and never writes into the legacy directory.

The bundled results are **sample-data, simulation-based**. Stress labels are
synthetic. The newest full Phase 6 run takes priority. The fallback smoke
run only checks the software. Each policy uses the same seeded weather and
starting storage. `episode_sd` summarizes variation over episodes for a
given policy. `seed_sd` summarizes variation across independently trained
PPO policies. A single observation has no sample SD. Learning curves report
logged returns and rolling means. They cannot establish convergence by
themselves. Internal replay compares the balance calculation with workbook
transitions using recorded ET. ET error compares estimated demand with the
workbook estimate. Independent physical validation is **not available**.

### Reading the held-out comparisons

Each farm is excluded from its own evaluation. The report clones the saved
ensemble, restores the fold's selected depths and random seed, then refits
preprocessing and both classifiers. Inner leave-one-farm-out predictions
on the remaining farms at those depths fit the three normalized sigmoids.
If saved out-of-fold predictions exist, the original RF, GB and vote labels
must agree. Exact SHAP uses up to 32 training rows per fold and explains
each raw class probability with a fixed background for all edits.

- `grids` gives actual N, P, K and pH values at the five preselected
  training percentiles in `config.py`. Each sweep changes one field at a time.
- The paired comparison uses a 10 mm irrigation step, setting NPK to the
  fold's 75th percentiles, or both. `paired_conditions` records both
  simulations. Weather comes from the original row. There is no random
  weather draw in this step. The classifier receives the measured value
  plus the simulated moisture difference. These are hypothetical inputs.
- `sensitivity` contains per-record edits. Positive deltas indicate an
  increase relative to the original. `_pp` means percentage points.
  Means of `raw_changed` and `cal_changed` are fractions changing class.
  `sweep_means` pools eligible records. `sweep_farms` and `sweep_farm_sd`
  give farm means and their unweighted sample standard deviation.
- The main figures use in-range pairs. `outside_*` includes range
  violations on original or edited inputs and keeps matched trios together.
  `elevated_*` separately reports joint NPK extrapolation at each maximum
  plus 10% of its training span. Figure 24 marks this comparison separately.
  `range_groups` reports counts and means. Physically invalid edits are
  retained without scores. In-range combinations can still be unfamiliar
  to the model. These comparisons cannot establish biological responses,
  fertiliser requirements or field water savings.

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

## Batch 3 classifier

From AgriTwin_DigitalTwin run the following commands.

    python -m pip install -r requirements.txt
    python main.py train_classifier

The sample workbook's Data_Dictionary describes the stress labels as
synthetic and generated by an illustrative rule. The exact formula is
unspecified. These sample-data, simulation-based scores measure agreement
with those labels on held-out farm IDs. They cannot establish field accuracy.

Each outer fold holds out one farm. Within the remaining farms, GroupKFold
selects maximum depth by mean macro F1 separately for each classifier.
Each fit learns its own median imputer. Soft voting averages the two class
probability vectors equally. Only the eight ordered measurements in
classifier.FEATURES enter the models. IDs and dates are excluded.

See results/<source>/classifier/ for out_of_fold.csv, per_fold.csv and
metadata.json. Console scores are unweighted averages over farms.
After evaluation, tuning repeats on all farms for the final Joblib bundles
in models/<source>/classifier/. Each bundle contains model and metadata.
A new run replaces previous classifier files for the same source.

To predict from a DataFrame named observations in canonical units, use
the following Python code. Supply all eight columns. Partial missing
measurements are imputed. Load only trusted Joblib files.

    from classifier.predict import predict
    labels = predict(observations)

## Batch 5 classifier explanations

From AgriTwin_DigitalTwin, install requirements.txt and run the following
with the matching trained soft-voting bundle and workbook.

    python -m classifier.explainability

The command checks the workbook hash and source. It explains the final
classifier on its training rows. It samples up to 32 training records
using the saved seed. Exact SHAP evaluates subsets of eight measurements
against this background through the full ensemble predict_proba function.
The base value is the mean background probability for the named class.
Signed contributions are in probability units, so +0.05 means +5 percentage
points. Their sum plus the base must match the uncalibrated probability
within 1e-8 for every row and class.

Under results/<source>/classifier/shap/, global_importance.csv ranks mean
absolute contributions separately for each class. Each summary dot is one
row. Its horizontal position is the signed contribution and its color
shows the feature value. Bar plots show average absolute size.
local_contributions.csv includes all eight signed terms for every class.
explanations.txt describes the two largest terms for each predicted class.
waterfall.png explains the first row's predicted class. To explain other
observations in canonical units, use the following from Python.

    from classifier.explainability import load_training, explain
    model, training, metadata = load_training()
    values, background = explain(model, training, observations, metadata["seed"])

Sample-data, simulation-based explanations describe the fitted classifier
and its synthetic labels. They depend on the background selection. Masking
can combine correlated measurements in unrealistic ways. These explanations
do not establish biological causes or performance on new farms.

## Batch 6 water balance and scenarios

Run these commands from AgriTwin_DigitalTwin. The first checks the original
sample replay using recorded ET and starting storage for each row. The
second runs both modes on the same sampled weather and actions.

    python main.py validate
    python -m digital_twin.scenarios --horizon 30 --seed 42

Use --s0 35 to specify starting storage in mm. Low and excess moisture
scenarios override that setting with 5% and 100% of the storage range
above the minimum. The usual starting interval is 15 to 55 mm, sampled
uniformly. Normal weather resamples the workbook and applies 5 mm per
step. Low rain multiplies sampled rainfall by 0.2, heavy rain adds 30 mm,
high temperature adds 10 C up to 60 C, and drought removes both rain
and irrigation throughout the run. Other runs use normal weather and
0, 10 or 15 mm per step. These are illustrative stress tests.
results/<source>/digital_twin/ contains settings.json, transitions.csv
and comparison.csv. Running again replaces these outputs.

### Manual initialization in Python

    from dataset import load_rl_data
    from digital_twin.weather_model import WeatherModel
    from digital_twin.farm_environment import FarmDigitalTwin
    from digital_twin.soil_water_model import SoilWaterParams

    params = SoilWaterParams(s_min=5, s_max=60, eta_irr=0.8, drain_frac=0.35,
                             root_depth_mm=300, moisture_at_min_pct=10)
    env = FarmDigitalTwin(WeatherModel(load_rl_data()), params,
                          horizon=30, mode="physical", s0_range=(15, 55))
    obs, _ = env.reset(seed=42, options=dict(s0=35, temperature_c=30,
                                           humidity_pct=70, rain_mm=2))
    obs, reward, done, truncated, info = env.step(1)

Options override the first observation only. Later weather comes from
the seeded sampler. Actions 0 through 3 apply 0, 5, 10 or 15 mm.
For arbitrary depths use digital_twin.soil_water_model.transition directly.
The environment defaults to mode="legacy" for compatibility. The new
transition function defaults to physical. The original water_balance
function retains its two-value return and legacy calculation.

### Assumptions and units

All depths are mm per simulation step. Rain is effective rainfall. Water
entering storage from irrigation is eta_irr times the applied depth.
Physical mode limits ET demand to water above s_min after inputs.
Only water above s_max after ET is partitioned into drainage (drain_frac)
and surface overflow (the remainder). Overflow already accounts for
runoff from this cap. No other runoff or deep drainage is modeled.

    residual = S + rain + eta_irr * irrigation - actual_ET
               - drainage - overflow - S_next

Positive residual means omitted loss, negative means withdrawals exceeded
available water. Legacy mode reports zero explicit overflow and charges
full ET demand in et and actual_et, even during shortage. Physical mode
reports water-limited ET. Both report potential_et separately.

Legacy moisture is 100 * S / s_max, a normalized storage index.
Physical moisture assumes uniform volumetric water content across the
root zone. At minimum storage the reference content is moisture_at_min_pct.

    moisture_pct = moisture_at_min_pct + 100 * (S - s_min) / root_depth_mm

Default root depth 300 mm and reference 10% are simulation assumptions
without agronomic validation. With default bounds 0 to 60 mm this gives
10% to 30% volumetric moisture. Changing the conversion changes the
reported observation only. The sample-derived ET rule and drainage
fraction also require independent calibration. All bundled comparisons
are sample-data and simulation-based.

## Soil what-if comparisons

Run `python main.py whatif --record-id AGT-0138` from this directory.
All results describe sample-data, simulation-based model sensitivity on
synthetic labels. They cannot demonstrate physical nutrient dynamics or
cause and effect. Confirm with a soil test and a qualified agricultural adviser.

Each table starts with the original observation. The probability tables
report percentages and changes from that row in percentage points.
`WhatIf.compare` returns raw `probability_<class>` and
`calibrated_probability_<class>` as fractions. Both `delta_<class>_pp`
and `calibrated_delta_<class>_pp` are in percentage points.

The available project history contains no Batch 4 calibration method.
The fallback fits a sigmoid per class to leave-one-farm-out RF-GB
probabilities and normalizes the three scores. Each temporary ensemble
uses only the remaining farms for tuning and fitting. The separate
`soft_voting_calibrator.joblib` records class order and workbook and
model hashes. Calibration quality on independent farms remains unknown.

SHAP explains the original raw winning class throughout. The CLI shows
the four soil contributions in percentage points. In Python, add
`shap_base` and all eight `shap_<feature>` values to recover the raw
class probability. Rows with invalid moisture have no scores. An invalid
original prevents comparisons and SHAP class selection.

Percentiles are descriptive only and count sample values at or below each
classifier input. Training-range warnings are separate from optional
institutional comparisons. Leave `config.SOIL_REFERENCE_RANGES` empty
unless an institution provides inclusive (lower, upper) bounds keyed by
`nitrogen_mg_kg`, `phosphorus_mg_kg`, `potassium_mg_kg` or `soil_ph`.
These bounds only affect warnings.

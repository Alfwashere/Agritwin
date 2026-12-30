I am developing an academic research project titled:

"AgriTwin++: An Explainable Digital Twin Framework for
Crop-Stress Assessment and PPO-Based Irrigation Decision Support"

I have attached two files:

1. Agritwin-main.zip — existing project source code.
2. Project darft last1(1).pdf — incomplete research paper
   describing the proposed system.

Carefully analyse both files before making any modifications.

Your task is to extend, improve and integrate the existing
project into a complete, functional, research-oriented
application.

Do not unnecessarily rebuild the project from scratch.
Preserve existing working components, maintain modular
architecture and modify existing files wherever necessary.

IMPORTANT DATASET INFORMATION

The existing Excel dataset is a sample dataset intended
for preliminary experimentation and functional validation.

We will collect real agricultural data from agricultural
institutions later.

Design the complete system so that the sample dataset
can easily be replaced with real agricultural data without
rewriting the entire application.

Do not fabricate experimental results, accuracy scores,
agricultural measurements or field-performance claims.

---

## PHASE 1: ANALYSE THE EXISTING PROJECT

Inspect the complete ZIP file, including:

- digital_twin/farm_environment.py
- digital_twin/soil_water_model.py
- digital_twin/weather_model.py
- ppo/train_ppo.py
- ppo/evaluate_ppo.py
- ppo/baseline.py
- experiments/validation.py
- experiments/generate_results.py
- main.py
- requirements.txt
- Existing trained PPO models
- Existing evaluation results
- AgriTwin_Sample_Dataset.xlsx

Identify implementation gaps, errors, inconsistencies
and differences between the research paper and source code.

Preserve the existing trained models and experimental
results separately for comparison before making changes.

Remove unnecessary cache files such as **pycache**
and .pyc files from the final deliverable.

---

## PHASE 2: IMPLEMENT CROP-STRESS CLASSIFICATION

Create a new classifier module using Python and
Scikit-learn.

Use the Classifier_Data sheet from the existing Excel
dataset.

Input features:

1. temperature_c
2. relative_humidity_pct
3. rainfall_mm
4. soil_moisture_pct
5. soil_ph
6. nitrogen_mg_kg
7. phosphorus_mg_kg
8. potassium_mg_kg

Target variable:

crop_stress_label

Output classes:

- Low
- Moderate
- High

Implement the following algorithms:

1. Random Forest Classifier
2. Gradient Boosting Classifier
3. Soft-Voting Ensemble combining Random Forest
   and Gradient Boosting

Initially use equal weights for soft voting.

Implement:

- Data validation
- Missing-value handling
- Duplicate detection
- Feature selection and ordering
- Invalid input detection
- Appropriate preprocessing
- Reproducible random seeds
- Hyperparameter tuning using training data only
- Prevention of data leakage

Use farm-grouped cross-validation where appropriate,
including Leave-One-Farm-Out evaluation for the
existing sample dataset.

Do not use record_id or farm_id directly as predictive
features.

Save the trained classifiers and preprocessing pipeline
using Joblib.

Create separate scripts for training, prediction
and evaluation.

---

## PHASE 3: IMPLEMENT CONFIDENCE SCORE

Calculate the prediction confidence using the maximum
class probability produced by the soft-voting ensemble.

Confidence Score =
Maximum Ensemble Class Probability × 100

Display:

- Predicted crop-stress class
- Confidence percentage
- Probability of Low stress
- Probability of Moderate stress
- Probability of High stress

Implement and evaluate probability calibration where
the dataset permits.

Include:

- Brier Score
- Expected Calibration Error (ECE)
- Reliability diagram
- Comparison of calibrated and uncalibrated probabilities

Ensure calibration is performed without using the final
test data.

Do not interpret raw confidence as guaranteed accuracy.

---

## PHASE 4: IMPLEMENT EXPLAINABLE AI USING SHAP

Integrate SHAP explainability into the crop-stress
classification module.

Implement:

- Global feature importance
- SHAP summary plot
- SHAP bar plot
- Local prediction explanation
- SHAP waterfall plot
- Feature contributions for individual predictions

Provide understandable explanations describing which
input features contributed to the predicted stress class.

Use an appropriate SHAP explainer compatible with the
multiclass RF-GB soft-voting ensemble.

Ensure explanations correspond to the actual model
output being explained.

Do not present feature contributions as scientifically
proven biological causes.

SHAP explanations should apply to the classification
model and must not be incorrectly presented as
explanations of PPO decisions.

---

## PHASE 5: IMPROVE THE EXISTING DIGITAL TWIN

Preserve and improve the existing Gymnasium-based
Digital Twin environment.

Currently, the Digital Twin simulates:

- Soil-water storage
- Temperature
- Humidity
- Rainfall
- Irrigation
- Evapotranspiration
- Drainage

Improve the simulation by implementing:

1. Configurable soil-water parameters.
2. Configurable initial soil conditions.
3. Explicit overflow and runoff accounting.
4. Physically consistent water-balance calculations.
5. Lower and upper storage boundaries.
6. Appropriate handling of insufficient available
   water for evapotranspiration.
7. Manual initialization of environmental conditions.
8. Reproducible simulation using random seeds.
9. Configurable simulation duration.
10. Scenario-based weather simulation.

Include the following simulation scenarios:

- Normal weather
- Low rainfall
- Heavy rainfall
- Prolonged drought
- High temperature
- Low soil moisture
- Excess soil moisture
- No irrigation
- Different irrigation quantities

The current soil-moisture conversion is a placeholder.

Implement a configurable and documented conversion
between soil-water storage and soil moisture using
appropriate soil parameters when available.

Do not invent scientifically validated agricultural
parameters.

Clearly distinguish sample assumptions from
agronomically validated values.

Preserve the original sample-data replay mode separately
if necessary, so that improvements to physical consistency
can be compared with the original simulator.

---

## PHASE 6: IMPROVE PPO REINFORCEMENT LEARNING

The existing PPO model uses Stable-Baselines3.

Retain PPO as the reinforcement learning algorithm.

IMPORTANT EXISTING PROBLEM:

Previous evaluation results show that the PPO agent
selected no irrigation approximately 99.77% of the time.

Investigate and correct the underlying reasons for
this behaviour.

Possible causes include:

- Excessive simulated rainfall
- Low evapotranspiration
- Excessive irrigation penalties
- Insufficient penalties for water deficiency
- Limited environmental diversity
- Short episode duration

Improve the reward function to balance:

- Maintaining adequate soil-water conditions
- Minimizing unnecessary irrigation
- Preventing water deficiency
- Preventing excessive irrigation
- Reducing drainage and water waste

Document every reward component and its weight.

Do not artificially force the agent to irrigate or
manipulate reward parameters simply to produce
better-looking results.

Use the existing irrigation action space initially:

Action 0 – No irrigation: 0 mm
Action 1 – Low irrigation: 5 mm
Action 2 – Medium irrigation: 10 mm
Action 3 – High irrigation: 15 mm

Train and evaluate PPO under multiple weather
conditions and initial soil-water conditions.

Implement:

- Multiple independent training seeds
- Configurable training timesteps
- Training reward logging
- Model checkpoint saving
- Reproducible evaluation
- Separate training and evaluation scenarios
- Comparison against existing baseline policies

Retain the following baselines:

1. No irrigation
2. Always medium irrigation
3. Random irrigation
4. Rule-based irrigation

Where computationally feasible, train using at least
five independent random seeds and evaluate using
at least 200 episodes per policy.

Compare all policies using identical evaluation
conditions.

Report actual performance even if PPO does not
outperform the baseline.

---

## PHASE 7: INTEGRATE CLASSIFIERS, DIGITAL TWIN AND PPO

Create a centralized integration module named
integrated_predict.py.

The expected workflow is:

Manual agricultural data input
↓
Data validation and preprocessing
↓
Random Forest and Gradient Boosting
↓
Soft-voting ensemble
↓
Crop-stress prediction
↓
Confidence score and SHAP explanation
↓
Digital Twin initialization using compatible inputs
↓
PPO irrigation decision
↓
Simulation of recommended irrigation action
↓
Dashboard output

Initially implement integration while preserving
the existing PPO observation format.

The classifier and PPO should receive compatible
inputs from the same farm observation.

Display their outputs together.

Keep measured soil moisture, simulated soil moisture,
total rainfall and effective rainfall distinct.

Additionally, design an optional stress-aware PPO
environment that can accept the three predicted
crop-stress probabilities as additional observations.

Only implement this advanced integration when
appropriate linked classifier and simulation data
are available.

If the PPO observation space is changed, retrain
the PPO model before using it.

Do not directly feed additional variables into an
existing incompatible PPO model.

Do not assume that high crop stress automatically
requires irrigation, since stress may also result
from nutrient deficiencies, unsuitable pH or
excess moisture.

---

## PHASE 8: DEVELOP A COMPLETE STREAMLIT DASHBOARD

Create a professional, responsive and user-friendly
web dashboard using:

- Python
- Streamlit
- Plotly
- Pandas
- SQLite
- Custom CSS where necessary

Dashboard title: AgriTwin++

Design style:

- Modern agricultural analytics interface
- Forest green, sage green, white and earthy colours
- Clean typography
- Professional sidebar navigation
- Rounded metric cards
- Interactive charts
- Consistent spacing and alignment
- Clear and meaningful icons
- Responsive layout
- Beginner-friendly farmer interface

Avoid a basic or unfinished-looking Streamlit design.

Create the following pages:

PAGE 1: OVERVIEW

Display:

- Temperature
- Humidity
- Rainfall
- Soil moisture
- Soil pH
- Current crop-stress prediction
- Confidence score
- Simulated irrigation recommendation
- Recent farm observations
- Soil-water storage graph

PAGE 2: FARM DATA ENTRY

Create manual input forms for:

- Farm name or farm ID
- Observation date
- Temperature
- Relative humidity
- Rainfall
- Soil moisture
- Soil pH
- Nitrogen
- Phosphorus
- Potassium
- Relevant simulation initialization parameters

Include:

- Input validation
- Measurement units
- Missing-value warnings
- Load sample data button
- Reset button
- Analyse farm button

PAGE 3: CROP-STRESS ANALYSIS

Display:

- Random Forest prediction
- Gradient Boosting prediction
- Ensemble prediction
- Confidence score
- Class-probability chart
- SHAP feature importance
- Individual prediction explanation
- Understandable interpretation

PAGE 4: DIGITAL TWIN SIMULATION

Develop an interactive virtual farm representation.

Include:

- Current soil-water storage
- Simulated soil moisture
- Rainfall
- Evapotranspiration
- Irrigation
- Drainage
- Overflow
- Predicted next soil-water state

Allow users to modify:

- Temperature
- Humidity
- Rainfall
- Initial soil-water storage
- Irrigation amount
- Simulation duration

Include a Run Simulation button and interactive
graphs showing how the virtual farm changes over time.

Include what-if scenario comparisons.

A meaningful 2D visual representation and interactive
graphs are sufficient. A 3D farm is optional.

PAGE 5: IRRIGATION MANAGEMENT

Display:

- PPO-recommended irrigation action
- Recommended irrigation quantity in mm
- Predicted soil-water storage after irrigation
- Expected simulated reward
- Comparison with rule-based irrigation
- Comparison with no irrigation
- Water usage comparison

Clearly label recommendations as simulation-based
and unvalidated for real-world agricultural use.

PAGE 6: HISTORY

Use SQLite to store:

- Farm observations
- Prediction timestamps
- Crop-stress predictions
- Confidence scores
- Simulation results
- Irrigation recommendations
- Model versions

Allow users to:

- View previous records
- Filter records by date and farm
- View historical trends
- Export records as CSV

PAGE 7: MODEL PERFORMANCE

Create a separate research-oriented page displaying:

- Classification metrics
- Confusion matrices
- Confidence calibration metrics
- SHAP summary plots
- Digital Twin validation results
- PPO training curves
- PPO baseline comparisons
- Experimental result tables

Clearly distinguish between sample-data results
and real-data results.

All dashboard values must be connected to actual
model predictions, calculations or stored records.

Do not hardcode fake model predictions or metrics.

---

## PHASE 9: GENERATE RESEARCH PAPER METRICS

Automatically calculate and save the following
experimental results.

A. CLASSIFICATION METRICS

Calculate separately for Random Forest,
Gradient Boosting and Soft-Voting Ensemble:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Weighted F1-score
- Confusion matrix
- Multiclass ROC-AUC where appropriate
- Classification report
- Cross-validation results

B. CONFIDENCE METRICS

- Brier Score
- Expected Calibration Error
- Log Loss
- Reliability diagram

C. DIGITAL TWIN METRICS

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Maximum absolute error
- Soil-water storage error
- Drainage error
- Evapotranspiration error
- Water-balance residual
- Scenario validation results
- Simulation repeatability

Clearly distinguish internal replay consistency
from independent physical validation.

D. PPO METRICS

- Mean episodic reward
- Standard deviation
- Total irrigation consumption
- Average irrigation per episode
- Final soil-water storage
- Drainage and overflow
- Percentage of time within acceptable range
- Percentage of time below acceptable range
- Percentage of time above acceptable range
- Irrigation action distribution
- Training convergence
- Performance across random seeds
- Water usage difference against baselines
- Performance under different weather scenarios

Report uncertainty appropriately and distinguish
independent training seeds from evaluation episodes.

Do not claim real-world water savings or crop-yield
improvements using simulation results alone.

---

## PHASE 10: GENERATE RESEARCH-QUALITY GRAPHS

Automatically generate and save publication-quality
graphs, including:

1. Class distribution graph
2. Classifier accuracy comparison
3. Precision, Recall and F1-score comparison
4. Confusion matrix for each classifier
5. ROC curves where applicable
6. Confidence reliability diagram
7. SHAP summary plot
8. SHAP feature importance plot
9. SHAP waterfall plot
10. Actual sample versus simulated soil-water storage
11. Water-balance component graph
12. PPO training convergence curve
13. PPO versus baseline reward comparison
14. Irrigation consumption comparison
15. PPO action distribution
16. Soil-water storage over time
17. Weather scenario comparison

Save figures in high-resolution PNG format suitable
for inclusion in an IEEE-style research paper.

Use at least 300 DPI for publication figures.

Save calculated metrics in CSV, JSON and Excel formats
where appropriate.

---

## PHASE 11: REAL DATASET REPLACEMENT SUPPORT

The current dataset will eventually be replaced
with verified agricultural institution data.

Implement:

- Configurable dataset paths
- Dataset schema validation
- Column mapping
- Unit validation
- Missing-value checks
- Dataset source tracking
- Dataset version tracking
- Model retraining support
- Clear separation of sample and real data
- Recalculation of all evaluation metrics

Create a data collection template describing the
required variables, units and expected labels.

Document which agricultural measurements are needed
for classifier training and which sequential
measurements are needed for Digital Twin calibration.

Do not fabricate real agricultural data.

---

## PHASE 12: TESTING AND VALIDATION

Perform the following tests:

- Dataset loading
- Data preprocessing
- Random Forest training
- Gradient Boosting training
- Ensemble prediction
- Confidence calculation
- SHAP explanation generation
- Digital Twin state transitions
- PPO training and inference
- Baseline comparisons
- Integrated predictions
- Dashboard functionality
- SQLite database operations
- Invalid input handling
- Model loading and saving
- Complete end-to-end application workflow

Fix all identified errors.

Check that all modules work together and that
the project can run on a Windows computer.

Use relative paths or pathlib instead of
machine-specific absolute paths.

If a dependency or computational limitation prevents
testing, clearly report which tests were not executed.

Never claim that a component was tested successfully
unless it was actually executed.

---

## PHASE 13: PROJECT STRUCTURE AND DOCUMENTATION

Organize the final project approximately as follows:

AgriTwin_DigitalTwin/
│
├── dataset/
├── classifier/
│ ├── train_classifier.py
│ ├── predict.py
│ ├── evaluate_classifier.py
│ └── explainability.py
│
├── digital_twin/
│ ├── farm_environment.py
│ ├── soil_water_model.py
│ └── weather_model.py
│
├── ppo/
│ ├── train_ppo.py
│ ├── evaluate_ppo.py
│ └── baseline.py
│
├── experiments/
├── models/
├── dashboard/
├── database/
├── results/
├── tests/
├── config.py
├── integrated_predict.py
├── app.py
├── main.py
├── requirements.txt
└── README.md

Provide a comprehensive README explaining:

- Project overview
- System architecture
- Installation instructions
- Virtual environment creation
- Dependency installation
- Dataset preparation
- Classifier training
- PPO training
- Digital Twin validation
- Generating experimental results
- Launching the dashboard
- Replacing the sample dataset with real data
- Troubleshooting common errors

Provide simple commands such as:

pip install -r requirements.txt

python main.py train_classifier

python main.py validate

python main.py train_ppo

python main.py results

streamlit run app.py

Ensure these commands are actually implemented.

---

## PHASE 14: RESEARCH PAPER SUPPORT

Based on the completed implementation, generate a
separate research documentation report containing:

1. Updated system architecture.
2. Actual operational workflow.
3. Dataset description.
4. Preprocessing methodology.
5. Classifier configurations.
6. Digital Twin mathematical equations.
7. PPO state space, action space and reward function.
8. Experimental setup.
9. Results and evaluation tables.
10. Graphs and figure captions.
11. Interpretation of actual results.
12. Limitations.
13. Future enhancements.
14. Changes required in the existing research paper.

Generate content suitable for an IEEE-style
research paper.

Clearly distinguish:

- Implemented components
- Tested components
- Preliminary sample-data results
- Proposed future improvements
- Real-world validation still required

Do not invent references or experimental findings.

---

## IMPORTANT PROJECT CONSTRAINTS

- Retain Python as the primary programming language.
- Use Streamlit for the dashboard.
- Retain Random Forest and Gradient Boosting.
- Retain soft-voting ensemble classification.
- Retain SHAP explainability.
- Retain PPO reinforcement learning.
- Retain manual agricultural data entry.
- Retain the software-based Digital Twin concept.
- Do not introduce mandatory IoT sensors.
- Do not introduce physical irrigation automation.
- Do not introduce periodic farmer feedback.
- Do not introduce crop-specific intelligence.
- Do not make unnecessary changes to working code.
- Keep the code modular, readable and understandable
  for undergraduate computer science students.
- Include meaningful comments and documentation.
- Do not fabricate results to achieve higher accuracy.
- Do not hardcode predictions or performance metrics.

---

## FINAL DELIVERABLES

Provide:

1. Complete updated project ZIP file containing
   all source code and necessary project resources.

2. Trained classification models and PPO models
   where training was successfully executed.

3. Functional Streamlit dashboard.

4. Updated requirements.txt.

5. README.md with step-by-step Windows installation
   and execution instructions.

6. Experimental results and evaluation metrics.

7. Research-quality graphs.

8. Agricultural data collection template.

9. Research paper modification report.

10. A detailed summary explaining:
    - What existed in the original project
    - What was added
    - What was modified
    - What was successfully tested
    - What problems were identified and fixed
    - What remains pending
    - How to replace sample data with real data

Do not simply provide isolated code snippets.

Actually create and modify the project files,
integrate all modules, execute the available tests
and return a downloadable updated ZIP file.

If the entire implementation cannot be completed
in one execution, divide the work into logical
phases, preserve completed files and clearly
document remaining tasks.

---

## Addendum | Phase 5B | Soil nutrient assessment and what-if analysis

Batch 6B-1 uses manual observations only. The sample command demonstrates
the workflow with one existing classifier record. All results are
**sample-data, simulation-based**. The saved RF-GB soft vote estimates
crop stress for the entered soil values and independent edits. Differences
describe the model's sensitivity to its inputs. They cannot establish
biological effects, soil sufficiency or fertiliser requirements.

### Virtual soil state

Store `nitrogen_mg_kg`, `phosphorus_mg_kg`, `potassium_mg_kg` and
`soil_ph` from the manual observation. In `FarmDigitalTwin`, pass the
observation in the reset options under `observation`. It supplies the four
soil properties for that episode. Existing water and weather options still
control the water simulation. Water steps leave these properties constant.
Only an explicit scenario edit changes them. The original observation
remains intact. Resets without a soil observation retain the water-only
interface. PPO stays irrigation-only with its existing inputs and actions.

Exclude sensors, sensor APIs, automated monitoring, hardware and automated
fertiliser application. Do not model depletion, uptake, fertiliser response
or leaching. Do not invent agronomic thresholds or fertiliser doses.

### Three moisture definitions for this and later batches

1. **Measured moisture** (`measured_moisture_pct`) is the original
   `soil_moisture_pct` input, in percent. Preserve it unchanged. On sample
   records this is the workbook value in the role of a manual measurement.
2. **Physically simulated moisture** (`simulated_moisture_pct`) comes
   from the scenario's final storage using `storage_to_moisture` in
   physical mode. Record the paired control separately as
   `simulated_without_irrigation_pct`. The conversion uses the configured
   root depth and moisture at minimum storage. The legacy normalized
   storage percentage has a different meaning.
3. **Hypothetical moisture** (`hypothetical_moisture_pct`) is an
   unvalidated estimate for the classifier. Use the following assumption
   to transfer only the simulated effect of irrigation, in percentage
   points, to the measured input.

   ```text
   hypothetical_moisture_pct = measured_moisture_pct
       + (simulated_moisture_with_irrigation_pct - simulated_without_irrigation_pct)
   ```

   With no irrigation the difference is zero. Only the classifier input
   copy receives this estimate. Never represent it as a validated physical
   measurement.

Run both branches for the same duration with identical initial storage,
soil parameters, temperature, humidity, rainfall and ET demand. This batch
uses one physical step. The classifier sheet has no linked starting storage
or effective rainfall. Assume the midpoint of the configured storage range
unless supplied explicitly, and use the observed rain as fully effective
in both simulations. These are illustrative assumptions. Pass irrigation
separately to the unchanged water balance. Never add it to `rainfall_mm`.
The default comparison uses the existing 10 mm simulation action.

Require complete finite inputs in the existing workbook units and ranges.
N, P and K must be nonnegative and their combined mass cannot exceed one
kg per kg. Require pH in [0, 14], valid storage and nonnegative irrigation.
Validate the physical conversion over the configured storage range.
Hypothetical moisture limits default to [0, 100] percent and may be
narrowed within those bounds. Retain any out-of-bounds estimate, flag
it and withhold scoring for that row. Never silently clip. If the original
is unscored, all changes relative to it are unavailable.

### Comparisons and use

From `AgriTwin_DigitalTwin/`, run `python main.py whatif` for the first
sample row or `python main.py whatif --record-id AGT-0138` for a selected
row. Use `--help` after `whatif` for edit and simulation options. For
manual input, `digital_twin.whatif.WhatIf().compare(observation)` accepts
a mapping of the eight classifier features.

- Move each of N, P and K separately halfway towards its training minimum
  and maximum. At or above the maximum, increase by half the sample span.
  At or below the minimum, halve the value. Zero remains zero. Combined
  NPK uses all three upward edits. Change pH separately to the sample
  median, or the maximum if already at the median.
- Compare irrigation alone, nutrients alone and irrigation with those same
  nutrient edits. Default edits use sample NPK medians. Explicit absolute
  N, P, K or pH edits replace that default set and leave unspecified
  properties unchanged. Elevated concentrations use the sample maxima.
  These are descriptive sample values with no agronomic classification.
- Compare each copy with the original using the saved preprocessing and
  RF-GB ensemble. Show the predicted class and changes in uncalibrated
  class probabilities in percentage points. Verify the training workbook
  hash, source and feature order first. Flag each classifier input outside
  its observed training minimum or maximum, including on the original.
  Such predictions are extrapolations. Even individually in-range values
  can form combinations absent from training.

## Phase 7 | Integrated manual prediction

From AgriTwin_DigitalTwin, use the eight canonical classifier fields in
a manual mapping. This sample-data, simulation-based example reads one
workbook row in place of manual input.

```python
from dataset import load_dataset
from integrated_predict import integrated_predict, what_if

sample = load_dataset()
observation = sample.iloc[0].to_dict()
result = integrated_predict(observation)
paired = what_if(observation, irrigation_mm=0, edits={"soil_ph": sample.soil_ph.median()})
```

Use absolute N, P, K or pH edits in the same units as the observation.
Omitting `irrigation_mm` selects the deterministic PPO amount. An explicit
zero means no irrigation. `what_if` returns the untouched baseline under
`original` and the hypothetical input under `scenario`. The separate
`ppo_water` block always describes PPO's own action. Its reward comes from
the Phase 6 objective. No choice here controls physical equipment.

### Model and unit contracts

* The fitted RF and GB pipelines inside the saved soft vote supply their
  individual predictions. Their encoded class indices map to the vote's
  named classes. Check the actual feature order, model metadata, training
  workbook, calibration contract and PPO observation and action spaces.
  Confidence is 100 times the maximum probability for each of the raw
  and calibrated distributions. Neither guarantees accuracy. SHAP values
  use raw probability units for the original raw winning class. Add all
  eight contributions to the base to reconstruct that class probability.
  Soil percentiles are descriptive. Synthetic-label sensitivity cannot
  establish causes, nutrient dynamics or a need for irrigation.
* `rainfall_mm` is total rain for the classifier. Report it as
  `total_rainfall_mm`. Supply `effective_rainfall_mm` separately between
  zero and total, or assume 100% effective for this step. Use only that
  effective depth for PPO and both water simulations. Irrigation is a
  separate depth and never changes either rain field.
* `measured_moisture_pct` copies the classifier input. There is no
  validated inverse mapping to storage. Supply `initial_storage_mm`
  independently or use the midpoint (30 mm). Initial and final simulated
  percentages use the physical conversion
  `moisture_at_min_pct + 100 * (storage_mm - s_min) / root_depth_mm`
  with the existing sample assumptions of 10%, 0 mm and 300 mm respectively.
  `simulated_moisture_pct` refers to final storage after one step.
  `hypothetical_moisture_pct` uses the Phase 5B paired difference above.
  Keep out-of-limit estimates visible with a warning and no score for
  that row. Never treat the estimate as a validated measurement.
* The five PPO inputs are starting storage, initial simulated moisture,
  temperature, humidity and effective rain. The same manual observation
  initializes the twin's separate soil properties. Neither stress nor
  nutrient edits influence PPO or the water balance. Use a trusted
  Phase 6 ZIP via `ppo_path` or seed 0 from the newest available full
  run, falling back to a labelled smoke policy for pipeline testing.

### Optional stress-aware policy design only

A future eight-input policy could append three stress probabilities in
fixed Low, Moderate, High order to the five physical inputs. It requires
time-aligned, same-farm observations linking soil tests and stress labels
to water states, weather, applied actions and subsequent outcomes.
The current sheets lack this linkage. Use out-of-fold classifier outputs
available at decision time and evaluate on separate farms and time periods.
Train a new compatible policy and compare it with the five-input policy on
paired conditions before considering use. Keep actions irrigation-only.
No stress-aware policy is implemented or trained in this batch.

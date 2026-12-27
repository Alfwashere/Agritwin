# Phase 1 audit · 28 December 2026

**Sample data and simulation only.** The implementation reproduces its own recorded transitions and saved policy evaluations. The evidence does not establish agronomic accuracy, crop health, field water savings or superiority of PPO.

## Evidence and preservation

Reviewed all Python files, README and requirements under AgriTwin_DigitalTwin, all three workbook sheets, the six-page docs/paper.pdf, checkpoint metadata, training logs and evaluation outputs. Paths below are relative to AgriTwin_DigitalTwin unless specified.

Before any edits, results/legacy/ received the 12 original outputs (three model ZIPs, five CSVs, four PNGs) plus source/ with the 12 Python files, README and original requirements. SHA256SUMS.txt lists all 26 payloads relative to legacy/. Each copy matched its original byte for byte. Git line-ending conversion is disabled only for the snapshot. Keep it read-only. Run experiments from the live tree. The workbook remains in dataset/ and its SHA-256 is `f77aa995c4f0a0261d293435aa24435141f2a0416438dec7dcf3b94026c0574f`.

## Why PPO almost never irrigates

The strongest explanation is the combination of the fitted objective and wet simulation. In digital_twin/soil_water_model.py the immediate reward is

    2 − |next storage − 38| / 19 − 0.08 × irrigation_mm

Holding current storage and weather fixed, adding x mm moves next storage by at most x mm. Even when every millimetre moves storage toward the target, the immediate gain is at most x/19, below the cost of 0.08x. A 5 mm action costs 0.4 and can recover at most 0.2632 immediately. **Zero irrigation strictly wins on immediate reward in every state.** This does not prove it maximizes eight-step return. Persistently low storage can earn future benefits from irrigation, especially early in an episode.

The workbook averages 6.294 mm effective rain versus 1.553 mm estimated ET per step. Rain exceeds ET on 95/160 rows. The agent sees current rain before acting. In the saved no-irrigation run, 1,057/1,600 next states exceeded 46 mm and only 179 fell below 30 mm. Adding water cannot correct excess storage. The cap also erases carryover benefits. Episodes last eight steps and the observation omits time remaining. There is no separate drought, drainage or terminal penalty. The 30–46 mm band is an evaluation assumption only.

### Archived deterministic evaluation

Computed from results/evaluation_steps.csv and summary_table.csv. Each policy ran 200 paired episodes of eight steps. Water and return are episode means. Return is an undiscounted sum. Training uses gamma 0.99.

| Policy | Steps irrigated / 1,600 | Water (mm) | Return | Outside band (%) |
|---|---:|---:|---:|---:|
| No irrigation | 0 | 0 | 9.7201 | 77.25 |
| PPO seed 0 | 0 | 0 | 9.7201 | 77.25 |
| PPO seed 1 | 10 | 0.250 | 9.7310 | 77.25 |
| PPO seed 2 | 1 | 0.025 | 9.7239 | 77.19 |
| Rule-based | 144 | 6.425 | 9.0475 | 76.75 |
| Random | 1,230 | 61.925 | 2.8335 | 87.38 |
| Always medium | 1,600 | 80 | 1.1195 | 93.63 |

All 11 positive PPO actions out of 4,800 were 5 mm. Seed 0 exactly matches no irrigation. The largest mean return difference from no irrigation is about 0.011. The rule irrigates more and spends slightly less time outside the band despite a lower return. These outcomes show that the fitted return and the band measure different objectives. They do not identify a training failure or establish a statistically reliable improvement.

## Circularity and workbook checks

* Classifier_Data contains 180 rows and 12 columns across eight farm IDs and 78 dates. Labels are Low 61, Moderate 59 and High 60. Data_Dictionary (16 rows, three columns) calls them synthetic rule-generated labels and identifies the reward as illustrative. No sheet has null cells or exact duplicate rows in the loaded tables. IDs can mask feature duplicates. Farm and date dependence would matter for any later split.
* DigitalTwin_RL_Data has 160 rows and 12 columns, 20 episodes of eight steps. Within episodes each next storage equals the following start. The four actions map to 0/5/10/15 mm. There is no farm/date link to classifier records. Raw rainfall and effective rainfall have different meanings.
* The source attributes the 60 mm cap, unit irrigation efficiency, 35% excess drainage, floored temperature/humidity ET equation and reward parameters to this sample. No independent calibration set, fitting script, parameter uncertainty or physical provenance is supplied. Applying the code reward to recorded next storage and irrigation reproduces 160/160 simulated rewards within 0.001 (maximum absolute error 0.000684 rounded). Agreement supports the reconstruction. It cannot independently justify the target or water cost.
* experiments/validation.py reuses each recorded start and recorded ET. It checks individual transitions, bypassing fitted ET and accumulated trajectory error. ET is checked separately. PPO learns from interaction with this fitted simulator, without supervised training on action labels. Evaluation changes random seeds but reuses the same empirical weather pool, dynamics and reward. Replay is a regression check and evaluation measures performance under these assumptions. Neither is an independent validation set.

## Paper and implementation

| Paper reference | What the code does and what remains unresolved |
|---|---|
| pp. 1–3, acquisition, classification and explanations | main.py exposes validation, training and results. No manual input workflow, schema/range checks, RF/GB ensemble, split, calibration, SHAP or dashboard exists. The classifier sheet is unused. The draft describes a proposed workflow and explicitly withholds quantitative claims. |
| p. 3, equations 19–21 | The paper distinguishes unconstrained storage, bounded storage and overflow. The validation comment calling the plain equation the paper model is incomplete. The code bounds storage but reports only 35% of excess as drainage. The remaining 65% disappears from the reported balance. Across 104 rows the positive residual above 0.011 mm totals 809.79 mm across the sample, maximum 21.81 mm per row. Compute it as start + rain + applied irrigation − recorded ET − drainage − next. The 56/160 plain matches do not refute the bounded equation. At the lower bound, clipping can also hide unmet ET. |
| pp. 3–4, state and actions | farm_environment.py passes storage, percentage of capacity, temperature, humidity and effective rainfall. The percentage duplicates storage and lacks a measured soil-moisture conversion. The candidate stress and previous irrigation inputs are absent. The four depths are explicit but the physical duration of a step and availability of current rain at decision time are undocumented. |
| pp. 3–5, dynamics and testing | weather_model.py samples temperature and humidity together but draws rain independently with replacement. This loses rain dependence and weather sequences. Reset samples storage uniformly from 15 to 55 mm. No chronological holdout or persistent dry-spell test exists. The rule baseline repeats ET coefficients, so changes to model parameters could silently break comparability. |
| p. 4, equation 23 | A distance-to-target proxy and linear water cost implement only part of the illustrative reward. There is no measured stress reduction or explicit invalid-state term. Relative scaling makes irrigation immediately costly even below target. |
| pp. 4–5, reproducibility and statistics | The README suggests five seeds and describes training as unexecuted in the authoring sandbox. Three saved runs exist. No complete run manifest ties checkpoints to source, dataset and environment. The summary reports episode mean and SD per policy. There is no uncertainty across training seeds or formal stability assessment. A smoothed training curve alone cannot establish convergence. |

## Reproduction and error handling

The three Stable-Baselines3 2.9.2 archives identify seeds 0–2 and 100,352 steps each. Each training CSV contains 12,544 completed episodes ending at that step. PPO collects full 512-step rollouts, explaining the overshoot of the nominal 100,000 budget. The code uses MlpPolicy, batch size 64 and learning rate 0.0003. Reusing a seed overwrites its active outputs. Result generation loads every matching checkpoint, with no compatibility check against the current sample or code.

Using Python 3.12.4, reloaded all checkpoints and ran ppo.evaluate_ppo.run_policy for all seven policies in memory with the default reset seeds 1000–1199. All 11,200 rows matched the saved evaluation (absolute and relative tolerances 1e-8). Rain, temperature and humidity matched across policies for each episode and step. Recomputing summarise from the CSV differed by at most 1.43e-14. This checks reproducibility of inference, not retraining.

The validation heading gives 0.011 mm but drainage uses 0.02 mm. OVERALL depends only on scenario checks and storage. Drainage replay, reward, ET and overflow accounting do not determine that verdict. The entry point prints failures without setting a failing process exit status.

## Existing validation output

Executed from the repository root with `.venv\Scripts\python.exe -B AgriTwin_DigitalTwin/main.py validate`. The following is unedited sample-data simulation output.

```text
Scenario tests
  [PASS] no rain, no irrigation -> storage falls
  [PASS] rain raises storage
  [PASS] irrigation raises storage
  [PASS] higher ET lowers storage
  [PASS] cap: storage never exceeds s_max
  [PASS] overflow produces drainage
  [PASS] no drainage below capacity
  [PASS] storage never negative

Replay of 160 recorded transitions (tolerance 0.011 mm, rounding)
  Storage match (capped model): 160/160, max |err| 0.010 mm
  Drainage match:               160/160, max |err| 0.007 mm
  Plain equation S+R+I-ET-D:    56/160 match (fails on 104 capped rows)
  ET formula max |err| vs recorded: 0.012 mm

OVERALL: PASS
```

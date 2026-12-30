# Phase 6 irrigation experiment

Sample-data, simulation-based. Design fixed before the smoke evaluation.
All settings are experimental assumptions. The existing 30–46 mm reporting
band has no independent agronomic validation.

## Legacy diagnosis

Run `python -m ppo.diagnose` from AgriTwin_DigitalTwin. Each cell uses
12 matched training-weather sequences. Compare a single initial 5 mm
application to no irrigation, then apply zero in both branches. Entries
are mean differences in undiscounted legacy episode return at the old
0.08/mm cost. This probes incentives, without claiming policy optimality.

| Rain | Start mm | 1 step | 8 steps | 30 steps |
|---|---:|---:|---:|---:|
| Sampled | 15 | -0.1559 | 0.2153 | -0.2839 |
| Sampled | 38 | -0.5980 | -1.2032 | -1.2471 |
| Sampled | 55 | -0.5099 | -0.6634 | -0.6634 |
| None | 15 | -0.1368 | 1.7041 | 2.4181 |
| None | 38 | -0.4873 | 1.0818 | 5.7529 |
| None | 55 | -0.6632 | -2.5053 | 1.2087 |

Eight-step sampled rain averaged 6.8021 mm/step versus 1.5791 mm/step
ET demand. Wet starts and rain can make withholding water optimal.
The old immediate storage gain is at most 5/19, below the 0.40 charge.
Removing that charge adds 0.40 in every cell. At 15 mm without rain the
one-step difference becomes +0.2632. Longer dry episodes expose delayed
benefits that a short episode can miss.

## Fixed physical-mode objective

Each step sums five negative terms. S is next storage. All depths use mm.

| Term | Contribution | Reason |
|---|---|---|
| Deficiency | -max(30 - S, 0) / 8 | One half-band of shortfall costs one unit |
| Excess | -max(S - 46, 0) / 8 | Same cost for equal excess |
| Applied irrigation | -I / 60 | One storage capacity costs one unit |
| Drainage | -D / 60 | Charge lost water by the same depth scale |
| Overflow | -O / 60 | Account for the remaining distinct loss |

Within the band there is no storage penalty. No action bonus or quota.
The physical transition separates drainage and overflow. Rain can cause
unavoidable losses. Compare returns only under this shared objective.

## Protocol

Use the last fifth of sorted source episode IDs for evaluation weather
and the rest for training. Bootstrap within each pool. The original
water equations were inferred from the whole sample, so this split does
not establish independent physical validity. Episodes last 30 steps.
Initial storage is uniform over 0–60 mm. Each training episode samples
one rain multiplier uniformly from 0, 0.15, 0.5, 1 and 1.5.
Evaluation cycles through hot drought (+5 C, no rain), 0.1, 0.35, 1
and 2 times rain. Every policy receives the same initial storage and
weather sequence for each episode. The fixed evaluation seed starts
at 1000000. Random actions use a separate generator. PPO acts
deterministically at evaluation. Inputs remain storage, physical moisture,
temperature, humidity and rain. Only 0, 5, 10 and 15 mm are available.

From AgriTwin_DigitalTwin run
`python main.py train_ppo --timesteps 100000 --episodes 200`.
Five independent initializations use seeds 0 through 4. Timesteps are
per seed, rounded up to complete PPO rollouts. Use `--smoke` for a
separate short pipeline check. Never use smoke scores for model selection.

## Reading the outputs

Each command creates matching timestamped directories under
`models/sample/phase6` and `results/sample/phase6`. Keep the original
`train` and `results` commands for legacy experiments. The new command
trains, reloads the final models and evaluates them in one run.

* The full run uses CPU PPO, MlpPolicy, 512-step rollouts, batches of 64,
  learning rate 0.0003 and discount 0.99. The default 100000 request
  completes 100352 steps per seed. Checkpoints default to every 10000
  steps, configurable with `--checkpoint-every`. Use the final seed ZIP
  for the policy after the last update.
* `settings.json` records the source hash, split, scenarios and run sizes.
  Each seed has a reward CSV with completed training episode returns.
* `steps.csv` contains decisions, water accounting and signed reward
  terms. `episodes.csv` contains total return, applied irrigation,
  drainage, overflow, rain and ET demand per episode, final storage and
  fractions of steps by action and storage band. Water quantities use mm.
  Storage fractions use next storage, including both endpoints in range.
* `policy_means.csv` and `episode_sd.csv` summarize episodes within
  each policy, including a separate row per PPO seed, by regime and
  overall. `seed_means.csv` and `seed_sd.csv` summarize those PPO seed
  means only. Both SDs use a sample denominator. An SD is blank when
  there is only one observation, as in each smoke regime per policy.
  The full default pairs 40 episodes per regime across nine policies.

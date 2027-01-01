# Synthetic outpatient EHR workflow dataset

## Objective
Predict total outpatient clinical task completion time from digital interaction
complexity, under fixed clinical case complexity and physician proficiency.

**Unit of observation:** one simulated outpatient consultation. 4,800 observations,
400 unique simulated EHR configurations, 12 independent executions per configuration.
No real patient or clinician records are included. Seed: 42.

**Outcome interval:** initiation of patient evaluation through completion of clinical
documentation and submission of the necessary clinical orders (not delivery of tests
or treatment). The simulation assumes a fixed, non-overlapping 600-second clinical
evaluation block. Typing proficiency, clinical requirements, system response speed
and external interruptions are controlled. In reality, evaluation and documentation
can overlap; the additive structure here is a simplifying assumption.

## Data dictionary

| Column | Meaning | Type / units | ML role |
|---|---|---|---|
| encounter_id | Unique simulated consultation identifier | String | Exclude |
| workflow_id | Identifier for a predefined EHR workflow configuration | String | Group splitting only; exclude |
| required_keystrokes | Keyboard inputs needed for standardized workflow, including repeated entries; varies with automation and input design | Integer count | Predictor |
| required_mouse_events | Clicks and scroll actions needed for standardized workflow | Integer count | Predictor |
| required_screen_transitions | Moves between EHR screens, including repeat visits | Integer count | Predictor |
| navigation_depth | Maximum menu/module hierarchy levels needed to access a required function | Integer, 1–5 | Predictor |
| required_dependencies | Mandatory system prerequisite or validation actions, beyond medically necessary decisions | Integer count | Predictor |
| redundant_entries | Occasions on which information already available in the system must be entered again | Integer count | Predictor |
| consultation_completion_time_sec | Simulated total elapsed time from evaluation initiation to documentation and ordering completion | Continuous, seconds | Target |

Predictors describe a pre-specified, standardized workflow path known before the
consultation begins, rather than retrospective observed counts. Required physical
inputs and transitions already include repeat inputs; separate redundancy and
dependency overheads represent verification/context effort beyond physical input,
not a second charge for the same keystroke or click.

## Empirical evidence and simulation assumptions

| Source | Empirical finding used | How the finding informs the simulation |
|---|---|---|
| [Ebbers et al. (2022), Quantifying the EHR Burden in Head and Neck Cancer Care](https://pmc.ncbi.nlm.nih.gov/articles/PMC9474268/) | In 97 outpatient consultations, mean keystrokes were 1,664 (initial) versus 597 (follow-up); mouse events 593 versus 140; median EHR time 19:16 versus 3:45. | Anchors plausible scales of keystrokes and mouse events. The different case types cannot establish independent effects; their ranges are used only to inform simulation design. |
| [Ratwani et al. (2018), A Usability and Safety Analysis of EHRs](https://pmc.ncbi.nlm.nih.gov/articles/PMC7646875/) | Same simulated radiography ordering task: 7.7 vs 31.1 mean clicks, 24.3 vs 64.1 seconds across sites. | Supports a positive input burden–time relationship in the scenario, not a causal estimate of seconds per click; 1 s/event is an assumed coefficient. |
| [Duncan et al. (2020), A Micro-analytic Approach to Understanding EHR Navigation Paths](https://doi.org/10.1016/j.jbi.2020.103566) | Preoperative nursing task: single-screen systems 101.5 s compared with 176 s for multi-screen system. | Supports adding navigation/context overhead separate from input counts. Not an outpatient estimate. |
| [Impact of a Disease-Focused EHR Dashboard (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540472/) | Median physician previsit review time fell from 7.0 to 4.95 minutes after data were consolidated into a dashboard. | Provides order-of-magnitude context for a tens-to-low-hundreds-of-seconds navigation penalty across full workflows. It does not establish an independent screen-transition coefficient. |
| [Hultman et al. (2016), Usability Testing of Two Ambulatory EHR Navigators](https://pmc.ncbi.nlm.nih.gov/articles/PMC4941856/) | Redesigned navigator increased task completion time and navigational strategies differed across clinicians. | Reminds us that apparent simplification is not invariably faster; our positive expected effects are an explicit controlled-scenario assumption, not a universal finding. |

### Hypothesized data-generating relationship

Let K be keystrokes, M mouse events, S screen transitions, D navigation depth,
P required dependencies and R redundant entries. The simulated outcome in seconds is:

`T = 600 + 0.20*K + 1.00*M + 4.5*S + 9*(D-1) + 0.9*S*(D-1) + 12*P + 7*R + noise`

- The 600-second baseline is an assumed fixed clinical evaluation time.
- The 0.20-second keyboard coefficient is derived from an assumed constant typing
  proficiency of 60 words/minute and five keypresses per word.
- Mouse event, screen transition, hierarchy, dependency and redundancy coefficients
  are modeling assumptions informed by the direction and approximate magnitude of
  prior studies, **not estimates fitted to clinical research data**.
- Dependency and redundancy effects are hypothesized because no independent
  quantitative estimates for their effects were established in the studies reviewed.
- The screen-transition × hierarchy interaction represents extra orientation effort
  when longer navigation paths traverse deeper menus.
- Residual variation is Gaussian with SD of 20 + 3.5% of expected digital task time.
  The outcome is lower-bounded above 600 seconds. Noise, physical input count ranges,
  and all coefficients other than the typing arithmetic are assumptions.
- No patient-level observations, medical outcome or actual healthcare effect is inferred.

## Reproduce and use with MLflow

Run `python generate_ehr_workflow_dataset.py` with NumPy and pandas installed.
The generator supports a seed, number of workflows, repeat count and output path.

Use the six predictor columns, excluding both IDs. Split by `workflow_id` rather
than randomly splitting individual encounters, to avoid seeing the same workflow
configuration in both training and testing. Compare traditional regression models,
recording MAE (seconds), RMSE and R² in MLflow. The known generative formula is a
simulation reference, not a model trained from external data.

**Interpretation limit:** a trained model can learn these simulated relationships,
but neither a good test score nor feature importance establishes real clinical
effects. Validation with measured clinical data is required before clinical inference.

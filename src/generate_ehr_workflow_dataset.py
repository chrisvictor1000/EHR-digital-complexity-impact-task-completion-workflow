"""Reproducible, research-informed synthetic outpatient EHR dataset."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SEED = 42
N_WORKFLOWS = 400
REPEATS = 12
FEATURES = [
    "required_keystrokes", "required_mouse_events", "required_screen_transitions",
    "navigation_depth", "required_dependencies", "redundant_entries"
]
TARGET = "consultation_completion_time_sec"


def generate(seed=SEED, n_workflows=N_WORKFLOWS, repeats=REPEATS):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_workflows):
        # Workflow configurations vary digital burden, not clinical requirements.
        # Automation (templates/prepopulation), controls, and navigation vary partly
        # independently so that all six dimensions can contribute to a model.
        redundant = int(rng.integers(0, 9))
        depth = int(rng.integers(1, 6))
        transitions = int(rng.integers(4 + depth, 35))
        dependencies = int(rng.integers(0, 9))
        # These are counts on a fully specified, standardized workflow path,
        # available before execution. Repeated physical inputs are included.
        keystrokes = int(np.clip(rng.normal(770, 230) + 70 * redundant, 350, 1900))
        mouse_events = int(np.clip(rng.normal(155, 65)
                                  + 4.0 * transitions + 7 * dependencies
                                  + 9 * redundant, 65, 600))
        # Fixed case: 600 seconds of non-overlapping patient evaluation.
        # 0.2 s/keystroke = 60 WPM at 5 keypresses per word (assumption).
        # Remaining terms are plausible scenario assumptions, NOT estimated
        # independent causal coefficients from the cited papers.
        navigation_overhead = (
            4.5 * transitions + 9.0 * (depth - 1)
            + 0.9 * transitions * (depth - 1)
        )
        digital_mean = (
            0.20 * keystrokes + 1.00 * mouse_events + navigation_overhead
            + 12.0 * dependencies + 7.0 * redundant
        )
        for j in range(repeats):
            # Residual execution variation at equal clinical complexity/proficiency;
            # SD is an assumption and allows imperfect prediction.
            noise = rng.normal(0, 20.0 + 0.035 * digital_mean)
            target = round(max(601.0, 600.0 + digital_mean + noise), 1)
            rows.append({
                "encounter_id": f"E{i*repeats+j+1:05d}",
                "workflow_id": f"W{i+1:04d}",
                "required_keystrokes": keystrokes,
                "required_mouse_events": mouse_events,
                "required_screen_transitions": transitions,
                "navigation_depth": depth,
                "required_dependencies": dependencies,
                "redundant_entries": redundant,
                TARGET: target,
            })
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workflows", type=int, default=N_WORKFLOWS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("synthetic_outpatient_ehr_workflow.csv"))
    args = parser.parse_args()
    if args.workflows < 1 or args.repeats < 1:
        parser.error("workflows and repeats must be positive")
    df = generate(args.seed, args.workflows, args.repeats)
    assert not df.isna().any().any()
    assert df.encounter_id.is_unique
    assert (df[TARGET] > 600).all()
    assert (df.required_screen_transitions >= df.navigation_depth).all()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows to {args.output}")

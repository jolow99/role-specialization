"""Fig. 4 (K72DV0 round 5) + SI Figs. S1-S4 team cases; from 2026-11-02 stage_by_stage.py.

  model strip  Bayesian-Walk-BR at the updaters' fit (03_response_fitting/outputs/updaters)
               on the mixed belief (1 − β)·P_N + β·P_0 at the inference fit's τ, ε, β
  belief rows  unmixed P_N at the same τ, ε (what inference reports are scored against)
Utilities (model strip and stage headers) are the intent-averaged V from lib/values.py.
Writes outputs/<name>.{png,pdf} and outputs/chosen_probs.md (probability on each chosen role).

Run from the repository root:
    uv run python analysis/04_team_cases_and_indiv/team_cases.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.beliefs import team_states
from lib.data import load_inference_fit, load_records
from lib.inference import _clean_human_teams, compute_posteriors
from lib.team_case_plot import human_round_record, render6, trim_to_live, walk_predictions
from shared.constants import ROLE_CHAR_TO_IDX

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIT_DIR = Path(__file__).resolve().parents[1] / "03_response_fitting" / "outputs"
PARAMS, _ = load_inference_fit()
WALK_BR = json.load(open(FIT_DIR / "updaters" / "bayes-models.json"))["Bayesian-Walk-BR"]["params"]

CASES = [("2F8H1E", 2, "R3_team_case"), ("11B0J4", 6, "R3_team_case_11B0J4_r6"),
         ("11B0J4", 8, "R3_team_case_11B0J4_r8"), ("K72DV0", 5, "R3_team_case_K72DV0_r5"),
         ("RBRN0Z", 8, "R3_team_case_RBRN0Z_r8")]
S09 = 0.9 * 512 / 72 / 7.0     # main fig at 0.9 linewidth
S10 = 512 / 72 / 7.0           # \linewidth (SI, or main at 1.0)


def prepare_case(records, teams, suffix, rnd):
    r = next(r for r in records if r["game_id"].endswith(suffix) and r["round_number"] == rnd)
    team = teams[(r["game_id"], rnd)]
    rec = trim_to_live(human_round_record((team[0].export_name, r["game_id"], rnd), team, r["env_config"]))
    states = team_states(r, PARAMS["tau_prior"], PARAMS["epsilon"], PARAMS["beta"])
    combos = r["stage_roles"]
    traj = [{"prior": st["mixed"], "intent": st["intent"], "thp": st["thp"], "ehp": st["ehp"],
             "human_combo": combos[s],
             "prev_roles": [ROLE_CHAR_TO_IDX[c] for c in combos[s - 1]] if s else None}
            for s, st in enumerate(states)]
    preds = walk_predictions(traj[:rec["n_stages"]], r["env_config"]["values"], WALK_BR)
    posteriors = compute_posteriors(rec, PARAMS["tau_prior"], PARAMS["epsilon"], PARAMS["beta"])
    return rec, posteriors, preds


def main():
    OUT_DIR.mkdir(exist_ok=True)
    records = load_records()
    teams = {(t[0].game_id, t[0].round.round_number): t for t in _clean_human_teams()}
    lines = ["# Probability on each chosen role", "",
             f"Walk-BR τ_v = {WALK_BR['tau_softmax']:.2f}, ε_s = {1 - WALK_BR['epsilon_switch']:.2f}; "
             f"beliefs τ = {PARAMS['tau_prior']:.2f}, ε = {PARAMS['epsilon']:.3f}, β = {PARAMS['beta']:.3f}.", ""]
    for suffix, rnd, name in CASES:
        rec, post, preds = prepare_case(records, teams, suffix, rnd)
        render6(OUT_DIR / name, rec, post, preds, S09 if name == "R3_team_case" else S10)
        p = np.array([[pr["pred"][i]["FTM".index(pr["combo"][i])] for i in range(3)] for pr in preds])
        lines += [f"## {name} (…{suffix}, round {rnd})", "",
                  "| Stage | P1 | P2 | P3 | mean |", "|--:|--:|--:|--:|--:|"]
        lines += [f"| {s + 1} | " + " | ".join(f"{x:.2f}" for x in row) + f" | {row.mean():.2f} |"
                  for s, row in enumerate(p)]
        lines += [f"| all | | | | {p.mean():.2f} |", ""]
    (OUT_DIR / "chosen_probs.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

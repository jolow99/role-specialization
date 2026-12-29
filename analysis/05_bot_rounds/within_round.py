"""Within-round adaptation in bot rounds: stage 1 vs stage 5 in the same rounds, by type.

Only bot rounds reaching stage 5, so stage 1 and stage 5 compare the same rounds (no
composition change from rounds ending early). Rates of playing the deviate-optimal and
stat-optimal role. Non-updater = P(non-updater) > 0.5. From 2026-11-02 within_round.py.

Run from the repository root:
    uv run python analysis/05_bot_rounds/within_round.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import load_inference_fit
from shared import EXPORTS_DIR
from shared.data_loading import load_all_exports

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def main():
    _, p_nu = load_inference_fit()
    prs = load_all_exports(data_dirs=sorted(EXPORTS_DIR.glob("bayesian-role-specialization-*")))
    dropout_games = {pr.game_id for pr in prs if pr.is_dropout}
    rounds = [pr for pr in prs if pr.game_id not in dropout_games and pr.round.round_type == "bot"
              and pr.round.config.get("optimalDeviateRolesId") and len(pr.round.stages) >= 5]
    out = {}
    for name, keep in (("updaters", lambda p: p <= 0.5), ("non-updaters", lambda p: p > 0.5)):
        rs = [pr for pr in rounds if keep(p_nu[pr.participant_id])]
        role = lambda pr, s: int(pr.round.stages[s].role_idx)
        dev = {s: float(np.mean([role(pr, s) == int(pr.round.deviate_roles[0]) for pr in rs])) for s in (0, 4)}
        stat = {s: float(np.mean([role(pr, s) == int(pr.round.optimal_roles[0]) for pr in rs])) for s in (0, 4)}
        out[name] = {"n_rounds": len(rs), "dev_stage1": dev[0], "dev_stage5": dev[4],
                     "stat_stage1": stat[0], "stat_stage5": stat[4]}
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "within_round.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

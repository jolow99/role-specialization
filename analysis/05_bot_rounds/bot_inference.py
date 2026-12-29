"""Bot rounds: how well humans identify the bots' fixed roles, and how that relates to adapting.

Source for the bot-round section of the paper ("Updaters can identify stubborn teammates, but are
slow to adapt"): updaters identify the bots' roles on 75% of probes (non-updaters 41%; chance 33%).
Also: win/lose split for updaters (same inference accuracy, different role choice).

Data: clean bot rounds (no dropout games), as in 2026-11-02 bot_adaptation.py. Updater /
non-updater split: p_non_updater > 0.5 from 01_inference. From 2026-11-30 bot_inference.py.

Probe scoring: every reported role about a bot, at stages 2+ (stage 1 has no probe), compared with
that bot's fixed role. Bot in-game positions: botPlayers[0] -> lower non-human position,
botPlayers[1] -> higher (CLAUDE.md "Bot Round Ground Truth"). Bots never switch, so inference timing
(stage N reports on stage N-1) does not matter here.

Run from the repository root:
    uv run python analysis/05_bot_rounds/bot_inference.py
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


def load_rounds():
    prs = load_all_exports(data_dirs=sorted(EXPORTS_DIR.glob("bayesian-role-specialization-*")))
    dropout_games = {pr.game_id for pr in prs if pr.is_dropout}
    _, p_nu = load_inference_fit()
    rounds = []
    for pr in prs:
        rnd = pr.round
        if (pr.game_id in dropout_games or rnd.round_type != "bot"
                or not rnd.config.get("optimalDeviateRolesId") or not rnd.stages):
            continue
        pid = pr.player_id
        others = sorted(set(range(3)) - {pid})
        bot_roles = [int(b["strategy"]["role"]) for b in rnd.config["botPlayers"]]
        bots = dict(zip(others, bot_roles))
        probes = []
        for st in rnd.stages:
            probes += [int(role) == bots[t] for t, role in st.inferred_roles.items()]
        rounds.append({
            "pid": pr.participant_id, "grp": "non-updater" if p_nu[pr.participant_id] > 0.5 else "updater",
            "stat": int(rnd.optimal_roles[0]), "dev": int(rnd.deviate_roles[0]),
            "roles": [int(s.role_idx) for s in rnd.stages], "win": rnd.outcome == "WIN",
            "probes": probes})
    return rounds


def summarize(rounds):
    out = {}
    for grp in ("updater", "non-updater"):
        R = [r for r in rounds if r["grp"] == grp]
        pids = sorted({r["pid"] for r in R})
        pooled = [p for r in R for p in r["probes"]]
        pid_probes = [[p for r in R if r["pid"] == pid for p in r["probes"]] for pid in pids]
        per_pid = [np.mean(x) for x in pid_probes if x]
        g = {"n_participants": len(pids), "n_participants_with_probes": len(per_pid),
             "n_rounds": len(R), "n_probes": len(pooled),
             "bot_inference_acc_pooled": float(np.mean(pooled)),
             "bot_inference_acc_participant_mean": float(np.mean(per_pid)),
             "win_rate": float(np.mean([r["win"] for r in R]))}
        for label, sub in (("win", [r for r in R if r["win"]]), ("not_win", [r for r in R if not r["win"]])):
            g[label] = {
                "n_rounds": len(sub),
                "bot_inference_acc": float(np.mean([p for r in sub for p in r["probes"]])),
                "stage1_stat": float(np.mean([r["roles"][0] == r["stat"] for r in sub])),
                "stage1_dev": float(np.mean([r["roles"][0] == r["dev"] for r in sub])),
                "ever_dev": float(np.mean([r["dev"] in r["roles"] for r in sub])),
                "never_left_stat": float(np.mean([all(x == r["stat"] for x in r["roles"]) for r in sub])),
            }
        never = [r for r in R if r["dev"] not in r["roles"]]
        some = [r for r in R if r["dev"] in r["roles"]]
        g["win_rate_never_dev"] = {"rate": float(np.mean([r["win"] for r in never])), "n": len(never)}
        g["win_rate_ever_dev"] = {"rate": float(np.mean([r["win"] for r in some])), "n": len(some)}
        out[grp] = g
    return out


def main():
    rounds = load_rounds()
    res = summarize(rounds)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "bot_inference.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

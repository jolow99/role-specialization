"""Fit the 13 response models per group (updaters, non-updaters, population); from 2026-11-02 fit.py.

Beliefs follow each player's type (01_inference/outputs/participant_types.csv,
P(non-updater) > 0.5): updaters use the mixed posterior at the inference fit's
(tau, eps, beta), non-updaters the fixed FTM prior. Free parameters maximise
per-player agg-LL on the group's rows (lib/fitting.py).

Outputs: outputs/<group>/{bayes-models,non-bayes-models}.json, each with
per model: params, agg_ll, mean_ll, marg_r (on the group), combo_r (team-level, on all
teams with the group's params, each player on their own type's belief), participant_ll.
outputs/nonupd-as-updaters/{updater-params,refit}.json: non-updaters on the updaters' mixed
belief chain (2026-11-12), with the updaters' params or refit; combo_r has every player on that chain.

Run from the repository root:
    uv run python analysis/03_response_fitting/fit_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.beliefs import all_states, player_beliefs, stat_beliefs
from lib.data import Obs, load_inference_fit, load_records
from lib.fitting import fit_1d, fit_bayes
from lib.predict import BASE, BAYES, bayes_marginals, fixed_baselines, random_walk
from lib.scoring import combo_r, metrics, participant_lls

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "outputs"


def fit_group(ob, mask, PM, EV, fixed, joints, records):
    """{"bayes-models": {...}, "non-bayes-models": {...}} for one group."""
    P = fit_bayes(ob, mask, PM, EV)
    eps = fit_1d(lambda e: metrics(random_walk(ob, e), ob, mask)["agg_ll"],
                 np.linspace(0, 1, 21), 0, 1)
    out = {"bayes-models": {}, "non-bayes-models": {}}
    for m in BAYES + BASE:
        if m in BAYES:
            p, M = P[m], bayes_marginals(ob, PM, EV, m, P[m])
        elif m == "Random Walk":
            p, M = {"eps": eps}, random_walk(ob, eps)
        else:
            p, M = ({"k": 5} if m == "Top-5" else {}), fixed[m]
        out["bayes-models" if m in BAYES else "non-bayes-models"][m] = {
            "params": p, **metrics(M, ob, mask), "combo_r": combo_r(M, ob, records, joints.get(m)),
            "participant_ll": participant_lls(M, ob, mask)}
    return out


def score(ob, mask, PM, EV, P, records):
    out = {}
    for m in BAYES:
        M = bayes_marginals(ob, PM, EV, m, P[m])
        out[m] = {"params": P[m], **metrics(M, ob, mask), "combo_r": combo_r(M, ob, records),
                  "participant_ll": participant_lls(M, ob, mask)}
    return out


def main():
    params, p_nu = load_inference_fit()
    records = load_records()
    ob = Obs(records, p_nu)
    PM, EV = player_beliefs(records, ob, params, ob.non_updater)
    fixed, joints = fixed_baselines(records, ob)

    groups = {"updaters": ~ob.non_updater, "non-updaters": ob.non_updater,
              "population": np.ones(ob.n, bool)}
    for g, mask in groups.items():
        res = fit_group(ob, mask, PM, EV, fixed, joints, records)
        (OUT_DIR / g).mkdir(parents=True, exist_ok=True)
        for fam, r in res.items():
            with open(OUT_DIR / g / f"{fam}.json", "w") as f:
                json.dump(r, f, indent=2)
        print(f"\n{g}: {len(np.unique(ob.pid[mask]))} participants, {mask.sum()} choices")
        for m, r in {**res["bayes-models"], **res["non-bayes-models"]}.items():
            print(f"  {m:23s} agg-LL {r['agg_ll']:.4f}  mean-LL {r['mean_ll']:.4f}  "
                  f"marg-r {r['marg_r']:.3f}  combo-r {r['combo_r']:.3f}  {r['params']}")

    # Non-updaters on the updaters' belief chain (2026-11-12): updaters' params, then refit
    nu = ob.non_updater
    PM, EV = stat_beliefs(records, ob, "mixed", all_states(records, params))
    upd = json.load(open(OUT_DIR / "updaters" / "bayes-models.json"))
    P = {"updater-params": {m: upd[m]["params"] for m in BAYES}, "refit": fit_bayes(ob, nu, PM, EV)}
    (OUT_DIR / "nonupd-as-updaters").mkdir(exist_ok=True)
    for name, p in P.items():
        with open(OUT_DIR / "nonupd-as-updaters" / f"{name}.json", "w") as f:
            json.dump(score(ob, nu, PM, EV, p, records), f, indent=2)


if __name__ == "__main__":
    main()

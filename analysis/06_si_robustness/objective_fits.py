"""SI Table S4: the six Bayesian models fit to updaters under each objective;
from 2026-11-02 checks/objective-fits.

Same fit as 03_response_fitting (fit_bayes), maximising marg-r, agg-LL (read from
03_response_fitting/outputs) or mean-LL on updaters' choices; all four metrics at each fit (combo-r on all teams, non-updaters
on their FTM belief). combo-r is not used as an objective: it needs whole teams.
Writes outputs/objective_fits.{json,md,tex} (tex = table rows).

Run from the repository root:
    uv run python analysis/06_si_robustness/objective_fits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.beliefs import player_beliefs
from lib.data import Obs, load_inference_fit, load_records
from lib.fitting import fit_bayes
from lib.predict import bayes_marginals
from lib.scoring import combo_r, metrics

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIT_DIR = OUT_DIR.parents[1] / "03_response_fitting" / "outputs"

OBJECTIVES = {"marg_r": "marg-$r$", "agg_ll": "agg-LL", "mean_ll": "mean-LL"}
ORDER = ["Bayesian-PS", "Bayesian-Walk-PS", "Bayesian-Threshold-PS", "Bayesian-BR",
         "Bayesian-Walk-BR", "Bayesian-Threshold-BR"]


def pstr(p):
    out = []
    if "tau_softmax" in p:
        out.append(f"$\\tau_v{{=}}{p['tau_softmax']:.2f}$")
    if "epsilon_switch" in p:
        out.append(f"$\\varepsilon_s{{=}}{1 - p['epsilon_switch']:.2f}$")
    if "delta" in p:
        out.append(f"$\\delta_{{\\mathrm{{{'PS' if abs(p['delta']) <= 1 and 'tau_softmax' not in p else 'BR'}}}}}"
                   f"{{=}}{p['delta']:.2f}$".replace("=}-", "=}{-}"))
    return ", ".join(out) or "none"


def num(x):
    return f"{x:.3f}".replace("-", "$-$")


def main():
    params, p_nu = load_inference_fit()
    records = load_records()
    ob = Obs(records, p_nu)
    PM, EV = player_beliefs(records, ob, params, ob.non_updater)
    mask = ~ob.non_updater

    out = {}
    for obj in OBJECTIVES:
        if obj == "agg_ll":
            fit = json.load(open(FIT_DIR / "updaters" / "bayes-models.json"))
            P = {m: r["params"] for m, r in fit.items()}
        else:
            P = fit_bayes(ob, mask, PM, EV, obj)
        out[obj] = {}
        for m, p in P.items():
            M = bayes_marginals(ob, PM, EV, m, p)
            out[obj][m] = {"params": p, "combo_r": combo_r(M, ob, records), **metrics(M, ob, mask)}
    with open(OUT_DIR / "objective_fits.json", "w") as f:
        json.dump(out, f, indent=2)

    rows = []
    md = ["| Model | Fit on | Parameters | combo-r | marg-r | agg-LL | mean-LL |", "|---|---|---|--:|--:|--:|--:|"]
    for m in ORDER:
        objs = ["agg_ll"] if m == "Bayesian-PS" else list(OBJECTIVES)
        for k, obj in enumerate(objs):
            r = out[obj][m]
            name = m if k == 0 else ""
            fit_on = "(all)" if m == "Bayesian-PS" else OBJECTIVES[obj]
            rows.append(f"{name} & {fit_on} & {pstr(r['params'])} & "
                        + " & ".join(num(r[c]) for c in ("combo_r", "marg_r", "agg_ll", "mean_ll")) + " \\\\")
            md.append(f"| {m} | {fit_on.replace('$', '')} | {pstr(r['params'])} | "
                      + " | ".join(f"{r[c]:.3f}" for c in ("combo_r", "marg_r", "agg_ll", "mean_ll")) + " |")
        rows.append("\\midrule")
    (OUT_DIR / "objective_fits.tex").write_text("\n".join(rows[:-1]) + "\n")
    (OUT_DIR / "objective_fits.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""SI Table S10: Bayesian models under the paper V(10) and time-aware V(10-2s) value functions, with
mixed / unmixed beliefs, for updaters and three non-updater treatments.

Run from the repository root:
    uv run python analysis/06_si_robustness/time_sensitive.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT_DIR = HERE / "outputs"
FIT_DIR = BASE / "03_response_fitting" / "outputs"

sys.path.insert(0, str(BASE))
from lib.beliefs import all_states, expected_values, own_marginal
from lib.data import Obs, load_inference_fit, load_records
from lib.fitting import fit_bayes
from lib.predict import BAYES, bayes_marginals
from lib.scoring import combo_r, metrics, participant_lls
from lib.values import load_values_by_turns

HORIZON, TURNS_PER_STAGE = 10, 2
GROUPS = {
    "U": "Updaters ($n{=}50$), own beliefs",
    "NU-as-U-nr": "Non-updaters ($n{=}52$) on updaters' belief chain and parameters, no refit",
    "NU-as-U": "Non-updaters ($n{=}52$) on updaters' belief chain, refit",
    "NU-own": "Non-updaters ($n{=}52$), own fixed beliefs, refit",
}
VALUES = {"paper": "Paper $V(10)$", "time-aware": "Time-aware $V(10-2s)$"}


def tbl_beliefs(records, ob, params, states, vt, kind, ftm_rows, time_sensitive=True):
    """(PM, EV). Rows in ftm_rows use the FTM prior; others the stat-prior chain's `kind` belief."""
    p = np.array([params["p_F"], params["p_T"], params["p_M"]])
    ftm = np.einsum("i,j,k->ijk", p, p, p)
    PM, EV = np.empty((ob.n, 3)), np.empty((ob.n, 3))
    for q, (ri, s, pos) in enumerate(zip(ob.ri, ob.s, ob.pos)):
        st, rec = states[ri][s], records[ri]
        t = HORIZON - TURNS_PER_STAGE * s if time_sensitive else HORIZON
        v = vt[f"{rec['stat_profile']}__{rec['optimal_roles']}"][t][:, st["intent"], st["thp"], st["ehp"]]
        b = ftm if ftm_rows[q] else st[kind]
        PM[q], EV[q] = own_marginal(b, pos), expected_values(b, pos, v)
    return PM, EV


def score(ob, mask, PM, EV, records, P):
    out = {}
    for m in BAYES:
        M = bayes_marginals(ob, PM, EV, m, P[m])
        out[m] = {"params": P[m], **metrics(M, ob, mask), "combo_r": combo_r(M, ob, records),
                  "participant_ll": participant_lls(M, ob, mask)}
    return out


def write_tables(R):
    """Table S10 (Bayesian-Walk-BR), and agg-LL of all six models per variant (md only)."""
    num = lambda x, d: f"{x:.{d}f}".replace("-", "$-$")
    md = ["| Group | Utility function | Belief | τ_v | ε_s | combo-r | marg-r | agg-LL | mean-LL |",
          "|---|---|---|--:|--:|--:|--:|--:|--:|"]
    tex = []
    for g, title in GROUPS.items():
        tex += ["\\midrule"] * bool(tex) + [f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        block = {k[1:]: res["Bayesian-Walk-BR"] for k, res in R.items() if k[0] == g and k[1] in VALUES}
        best = max(r["agg_ll"] for r in block.values())
        for (v, b), r in block.items():
            tau, eps, x = r["params"]["tau_softmax"], 1 - r["params"]["epsilon_switch"], f"{r['agg_ll']:.4f}"
            top = r["agg_ll"] == best
            md.append(f"| {g} | {v} | {b} | {tau:.2f} | {eps:.2f} | {r['combo_r']:.3f} | {r['marg_r']:.3f} | "
                      f"{f'**{x}**' if top else x} | {r['mean_ll']:.4f} |")
            tex.append(f"{VALUES[v]} & {b} & $\\tau_v{{=}}{tau:.2f}$, $\\varepsilon_s{{=}}{eps:.2f}$ & "
                       f"{num(r['combo_r'], 3)} & {num(r['marg_r'], 3)} & "
                       f"{f'$\\mathbf{{{x}}}$' if top else num(r['agg_ll'], 4)} & {num(r['mean_ll'], 4)} \\\\")
    md += ["", "agg-LL of every model (best per variant in bold)", "",
           "| Group | Utility function | Belief | " + " | ".join(BAYES) + " |", "|---|---|---|" + "--:|" * len(BAYES)]
    for k, res in R.items():
        best = max(r["agg_ll"] for r in res.values())
        md.append(f"| {' | '.join(k)} | " + " | ".join(
            f"**{r['agg_ll']:.4f}**" if r["agg_ll"] == best else f"{r['agg_ll']:.4f}"
            for r in (res[m] for m in BAYES)) + " |")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "time_sensitive.md").write_text("\n".join(md) + "\n")
    (OUT_DIR / "time_sensitive.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


def main():
    params, p_nu = load_inference_fit()
    records = load_records()
    ob = Obs(records, p_nu)
    nu = ob.non_updater
    none = np.zeros(ob.n, bool)
    states = all_states(records, params)
    vt = load_values_by_turns()
    P_of = lambda res: {m: res[m]["params"] for m in BAYES}

    R = {
        (g, "paper", b): json.load(open(FIT_DIR / f"{name}.json"))
        for g, b, name in (
            ("U", "mixed", "updaters/bayes-models"),
            ("NU-as-U-nr", "mixed", "nonupd-as-updaters/updater-params"),
            ("NU-as-U", "mixed", "nonupd-as-updaters/refit"),
            ("NU-own", "fixed", "non-updaters/bayes-models"),
        )
    }
    for value, belief in (("paper", "unmixed"), ("time-aware", "mixed"), ("time-aware", "unmixed")):
        tsv = value == "time-aware"
        U_b = tbl_beliefs(records, ob, params, states, vt, belief, nu, tsv)
        NU_b = tbl_beliefs(records, ob, params, states, vt, belief, none, tsv)
        R[("U", value, belief)] = score(ob, ~nu, *U_b, records, fit_bayes(ob, ~nu, *U_b))
        R[("NU-as-U", value, belief)] = score(ob, nu, *NU_b, records, fit_bayes(ob, nu, *NU_b))
        R[("NU-as-U-nr", value, belief)] = score(ob, nu, *NU_b, records, P_of(R[("U", value, belief)]))
        if tsv and belief == "mixed":
            R[("U", "time-aware (frozen)", belief)] = score(ob, ~nu, *U_b, records, P_of(R[("U", "paper", belief)]))
            R[("NU-own", "time-aware", "fixed")] = score(ob, nu, *U_b, records, fit_bayes(ob, nu, *U_b))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "time_sensitive.json", "w") as f:
        json.dump({"|".join(k): v for k, v in R.items()}, f, indent=1)
    write_tables(R)


if __name__ == "__main__":
    main()

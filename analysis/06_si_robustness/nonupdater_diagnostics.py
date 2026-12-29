"""SI text on non-updaters: softmax flatness and Bayesian models vs Random Walk;
from 2026-11-02 checks/softmax-flatness and checks/bayes-vs-rw.

Each group's own fit (03_response_fitting/outputs), each player on their own type's belief.
  Flatness  per choice, the spread of expected values over the player's three roles (best − worst)
            and P(top role) under the softmax at the fitted τ_v. Medians [IQR].
  vs RW     TVD: mean total variation distance between predicted role distributions, over the
            group's choices (0 = identical, 1 = disjoint). ΔLL: per-participant log-likelihood minus
            Random Walk's, per choice; how many participants it fits better; Wilcoxon signed-rank p.
Writes outputs/nonupdater_diagnostics.{json,md}.

Run from the repository root:
    uv run python analysis/06_si_robustness/nonupdater_diagnostics.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.beliefs import player_beliefs
from lib.data import Obs, load_inference_fit, load_records
from lib.predict import BAYES, bayes_marginals, random_walk, softmax_rows

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIT_DIR = OUT_DIR.parents[1] / "03_response_fitting" / "outputs"


def q(x):
    lo, med, hi = np.percentile(x, [25, 50, 75])
    return {"median": float(med), "q25": float(lo), "q75": float(hi)}


def tvd(A, B):
    return float(0.5 * np.abs(A - B).sum(axis=1).mean())


def main():
    params, p_nu = load_inference_fit()
    records = load_records()
    ob = Obs(records, p_nu)
    PM, EV = player_beliefs(records, ob, params, ob.non_updater)
    n_choices = Counter(ob.pid)

    fmt = lambda s, d=2: f"{s['median']:.{d}f} [{s['q25']:.{d}f}, {s['q75']:.{d}f}]"
    out, lines = {}, []
    for group, mask in (("non-updaters", ob.non_updater), ("updaters", ~ob.non_updater)):
        fit = {}
        for fam in ("bayes-models", "non-bayes-models"):
            fit.update(json.load(open(FIT_DIR / group / f"{fam}.json")))
        ev = EV[mask]
        rw = random_walk(ob, fit["Random Walk"]["params"]["eps"])[mask]
        rw_ll = fit["Random Walk"]["participant_ll"]
        out[group] = {"value_spread": q(ev.max(axis=1) - ev.min(axis=1))}
        lines += [f"## {group} ({len(rw_ll)} participants, {mask.sum()} choices): "
                  f"value spread {fmt(out[group]['value_spread'], 1)}", "",
                  "| Model | τ_v | P(top role) | TVD vs Random Walk | ΔLL vs RW / choice | better than RW | Wilcoxon p |",
                  "|---|--:|--:|--:|--:|--:|--:|"]
        for m in BAYES:
            M = bayes_marginals(ob, PM, EV, m, fit[m]["params"])[mask]
            d = np.array([(fit[m]["participant_ll"][p] - rw_ll[p]) / n_choices[p] for p in rw_ll])
            r = {"tvd_random_walk": tvd(M, rw), "dll_per_choice": float(d.mean()),
                 "n_better": int((d > 0).sum()), "n": len(d), "wilcoxon_p": float(wilcoxon(d).pvalue)}
            tau = fit[m]["params"].get("tau_softmax")
            if tau:
                r.update(tau=tau, p_top=q(softmax_rows(ev / tau).max(axis=1)))
            out[group][m] = r
            lines.append(f"| {m} | {f'{tau:.2f}' if tau else '—'} | {fmt(r['p_top']) if tau else '—'} "
                         f"| {r['tvd_random_walk']:.3f} | {r['dll_per_choice']:+.4f} "
                         f"| {r['n_better']}/{r['n']} | {r['wilcoxon_p']:.3g} |")
        lines.append("")

    (OUT_DIR / "nonupdater_diagnostics.md").write_text("\n".join(lines))
    with open(OUT_DIR / "nonupdater_diagnostics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

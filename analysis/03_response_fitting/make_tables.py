"""Response-model tables from outputs/ (fit_models.py); from 2026-11-02 model-comp/make_tables.py.

Writes outputs/tables/: <group>_{bayes-models,non-bayes-models}.md, and LaTeX rows
<group>_table2.tex (Table 2, S6, S7), nonupdater-params.{md,tex} (S8), nonupd-as-upd.{md,tex} (S10).

Run from the repository root:
    uv run python analysis/03_response_fitting/make_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

FIT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR = FIT_DIR / "tables"
METRICS = [("combo_r", "combo-r*"), ("marg_r", "marg-r"), ("agg_ll", "agg-LL"), ("mean_ll", "mean-LL")]
REDUCES_TO = {"Bayesian-PS": "Prior Sampling", "Bayesian-Walk-PS": "Random walk over the prior",
              "Bayesian-Threshold-PS": "Prior Sampling", "Bayesian-BR": "Near-flat softmax",
              "Bayesian-Walk-BR": "Random walk over a near-flat softmax", "Bayesian-Threshold-BR": "Bayesian-BR"}


def pstr(p):
    out = []
    if "tau_softmax" in p:
        out.append(f"τ_v = {p['tau_softmax']:.2f}")
    if "epsilon_switch" in p:
        out.append(f"ε_s = {1 - p['epsilon_switch']:.2f}")  # paper's ε_s = 1 − ε_switch
    if "delta" in p:
        out.append(f"δ = {p['delta']:.3f}")
    if "eps" in p:
        out.append(f"ε = {p['eps']:.3f}")
    if "k" in p:
        out.append(f"k = {p['k']} (fixed)")
    return ", ".join(out) or "—"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for group in ("updaters", "non-updaters", "population"):
        for fam in ("bayes-models", "non-bayes-models"):
            res = json.load(open(FIT_DIR / group / f"{fam}.json"))
            n = len(next(iter(res.values()))["participant_ll"])
            best = {k: max(r[k] for r in res.values()) for k, _ in METRICS}
            lines = [f"# {group} — {fam}", "",
                     f"Fit on {n} {group} by per-player agg-LL (λ = 0.01 lapse); higher is better. "
                     "Bold = best in column. *combo-r is team-level: all 204 team-rounds, scored "
                     f"with the {group} fit, each player on their own type's belief.", "",
                     "| Model | Fitted params | " + " | ".join(h for _, h in METRICS) + " |",
                     "|---|---|" + "--:|" * len(METRICS)]
            for m, r in res.items():
                cells = [f"**{r[k]:.3f}**" if r[k] == best[k] else f"{r[k]:.3f}" for k, _ in METRICS]
                lines.append(f"| {m} | {pstr(r['params'])} | " + " | ".join(cells) + " |")
            (OUT_DIR / f"{group}_{fam}.md").write_text("\n".join(lines) + "\n")
        write_tex(group)
    write_params()
    write_nonupd_as_upd()


def write_tex(group):
    """Table 2 rows (LaTeX) for one group's fit, best per column in bold."""
    res = {}
    for fam in ("bayes-models", "non-bayes-models"):
        res.update(json.load(open(FIT_DIR / group / f"{fam}.json")))
    cols = ["combo_r", "marg_r", "agg_ll", "mean_ll"]
    best = {c: max(round(r[c], 3) for r in res.values()) for c in cols}

    def cell(c, x):
        x = round(x, 3) + 0.0
        if x == best[c]:
            return f"\\textbf{{{x:.3f}}}" if x >= 0 else f"$\\mathbf{{{x:.3f}}}$"
        return f"{x:.3f}".replace("-", "$-$")
    rows = [f"{'Top-$k$ ($k=5$)' if m == 'Top-5' else m} & " + " & ".join(cell(c, r[c]) for c in cols)
            + " \\\\" for m, r in res.items()]
    if group == "updaters":  # shaded rows in main.tex
        rows[0], rows[2] = "\\rowcolor{gray!15}" + rows[0], "\\rowcolor{gray!15}" + rows[2]
    rows.insert(6, "\\midrule")
    (OUT_DIR / f"{group}_table2.tex").write_text("\n".join(rows) + "\n")


def ptex(m, p):
    out = []
    if "tau_softmax" in p:
        out.append(f"$\\tau_v{{=}}{p['tau_softmax']:.2f}$")
    if "epsilon_switch" in p:
        out.append(f"$\\varepsilon_s{{=}}{1 - p['epsilon_switch']:.2f}$")
    if "delta" in p:
        rule = m.split("-")[-1]
        d = f"{p['delta']:.2f}" if rule == "BR" else f"{round(p['delta'], 2):g}"
        out.append(f"$\\delta_{{\\mathrm{{{rule}}}}}{{=}}{d.replace('-', '{-}')}$")
    return ", ".join(out) or "none"


def write_params():
    """Table S8: Bayesian params, non-updaters vs updaters."""
    nu, u = (json.load(open(FIT_DIR / g / "bayes-models.json")) for g in ("non-updaters", "updaters"))
    md, tex = ["| Model | Non-updaters | Updaters | Reduces to |", "|---|---|---|---|"], []
    for m, red in REDUCES_TO.items():
        md.append(f"| {m} | {pstr(nu[m]['params'])} | {pstr(u[m]['params'])} | {red} |")
        tex.append(f"{m} & {ptex(m, nu[m]['params'])} & {ptex(m, u[m]['params'])} & {red} \\\\")
    (OUT_DIR / "nonupdater-params.md").write_text("\n".join(md) + "\n")
    (OUT_DIR / "nonupdater-params.tex").write_text("\n".join(tex) + "\n")


def write_nonupd_as_upd():
    """Table S10: non-updaters on the updaters' belief chain; best agg-LL per block in bold."""
    md, tex = [], []
    for name, title in (("updater-params", "Updaters' parameters, no refit"), ("refit", "Refit on non-updaters")):
        res = json.load(open(FIT_DIR / "nonupd-as-updaters" / f"{name}.json"))
        best = max(r["agg_ll"] for r in res.values())
        md += [f"**{title}**", "", "| Model | Parameters | combo-r | marg-r | agg-LL | mean-LL |",
               "|---|---|--:|--:|--:|--:|"]
        tex += ["\\midrule"] * bool(tex) + [f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for m, r in res.items():
            b, x = r["agg_ll"] == best, f"{r['agg_ll']:.4f}"
            md.append(f"| {m} | {pstr(r['params'])} | {r['combo_r']:.3f} | {r['marg_r']:.3f} | "
                      f"{f'**{x}**' if b else x} | {r['mean_ll']:.4f} |")
            cells = [f"{r['combo_r']:.3f}", f"{r['marg_r']:.3f}", x, f"{r['mean_ll']:.4f}"]
            cells = [c.replace("-", "$-$") for c in cells]
            if b:
                cells[2] = f"$\\mathbf{{{x}}}$"
            tex.append(f"{m} & {ptex(m, r['params'])} & " + " & ".join(cells) + " \\\\")
        md.append("")
    (OUT_DIR / "nonupd-as-upd.md").write_text("\n".join(md))
    (OUT_DIR / "nonupd-as-upd.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()

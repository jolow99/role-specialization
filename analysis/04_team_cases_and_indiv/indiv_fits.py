"""Per-participant model posteriors from the saved response fits (03_response_fitting).

fig5: updaters, and non-updaters scored with the updaters' beliefs and parameters
(2026-12-27 fig5.py), both without Bayesian-Threshold-BR, which reduces to Bayesian-BR.
indiv_fits_appendix (SI Fig. S6): non-updaters on their fixed FTM belief, all models.
Prior Sampling = Bayesian-PS on the FTM belief. Summary also counts non-updaters' best models
with the Bayesian models refit to them on the updaters' beliefs (2026-11-12 nonupd_as_updaters.py).
Per participant: softmax of their log-likelihoods over the panel's models (uniform prior). A model
whose per-participant log-likelihoods match another's to < 1e-3 is dropped, keeping the baseline
when a Bayesian model collapses onto one. Plot code from 2026-11-02 indiv_fits.py.

Run from the repository root:
    uv run python analysis/04_team_cases_and_indiv/indiv_fits.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIT_DIR = Path(__file__).resolve().parents[1] / "03_response_fitting" / "outputs"

BAYES = ["Bayesian-Walk-BR", "Bayesian-Walk-PS", "Bayesian-PS", "Bayesian-BR",
         "Bayesian-Threshold-BR", "Bayesian-Threshold-PS"]
BASE = ["Random Walk", "Top-5", "Random-to-Optimal", "Optimal", "Copy Others",
        "Contradict Others", "Prior Sampling", "Random"]
ORDER = BAYES + BASE  # sort and stacking order
PALETTE = {
    "Bayesian-Walk-BR": "#08519c", "Bayesian-Walk-PS": "#9ecae1", "Bayesian-PS": "#41ab5d",
    "Bayesian-BR": "#1c9099", "Bayesian-Threshold-BR": "#6a51a3",
    "Bayesian-Threshold-PS": "#bcbddc", "Random Walk": "#e6550d", "Top-5": "#c51b7d",
    "Random-to-Optimal": "#8c510a", "Optimal": "#b2182b", "Copy Others": "#fff7bc",
    "Contradict Others": "#fb9a29", "Prior Sampling": "#a6d96a", "Random": "#969696",
}

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6})


def load_lls(*names):
    """{model: {participant: LL}} from the given fit files."""
    lls = {}
    for name in names:
        res = json.load(open(FIT_DIR / f"{name}.json"))
        lls.update({m: r["participant_ll"] for m, r in res.items()})
    return lls


def drop_collapsed(lls):
    keep = []
    for m in [m for m in BASE + BAYES if m in lls]:
        if not any(all(abs(lls[m][p] - lls[k][p]) < 1e-3 for p in lls[m]) for k in keep):
            keep.append(m)
    return [m for m in ORDER if m in keep]


def posteriors(lls, models):
    out = {}
    for p in lls[models[0]]:
        v = np.array([lls[m][p] for m in models])
        e = np.exp(v - v.max())
        out[p] = dict(zip(models, e / e.sum()))
    return out


def draw(ax, post, models, title):
    dom = {p: max(models, key=lambda m: v[m]) for p, v in post.items()}
    pids = sorted(post, key=lambda p: (models.index(dom[p]), -post[p][dom[p]]))
    x, bottoms = np.arange(len(pids)), np.zeros(len(pids))
    for m in models:
        vals = np.array([post[p][m] for p in pids])
        ax.bar(x, vals, bottom=bottoms, width=1.0, color=PALETTE[m],
               edgecolor="white", linewidth=0.3)
        bottoms += vals
    ax.set_xlim(-0.5, len(pids) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("P(model | choices)")
    ax.spines[["top", "right"]].set_visible(False)
    counts = Counter(dom.values())
    n_bayes = sum(c for m, c in counts.items() if m in BAYES)
    ax.set_title(title.format(n=len(post), k=n_bayes), fontsize=6.5, pad=3)
    return {"n": len(post), "bayesian_best": n_bayes, "counts": dict(counts.most_common()),
            "leading_post_gt_0.5": int(sum(post[p][dom[p]] > 0.5 for p in post))}


def legends(fig, used, y):
    proxy = lambda m: mpatches.Patch(facecolor=PALETTE[m], edgecolor="white", linewidth=0.3)
    kw = dict(loc="upper center", ncols=2, fontsize=5, title_fontsize=5.5, frameon=False,
              handlelength=1.2, handleheight=1.1, columnspacing=0.5, labelspacing=0.35,
              borderpad=0.2)
    for x, title, group in ((0.27, "Bayesian models", BAYES), (0.77, "Non-Bayesian baselines", BASE)):
        ms = [m for m in group if m in used]
        if ms:
            leg = fig.legend([proxy(m) for m in ms], ms, title=title, bbox_to_anchor=(x, y), **kw)
            leg._legend_box.align = "left"


def panel(ax, lls, title, summary, key):
    models = drop_collapsed(lls)
    summary[key] = draw(ax, posteriors(lls, models), models, title)
    summary[key]["dropped"] = [m for m in lls if m not in models]
    return models


def savefig(fig, name):
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    up = load_lls("updaters/bayes-models", "updaters/non-bayes-models")
    nu = load_lls("non-updaters/bayes-models", "non-updaters/non-bayes-models")
    nu["Prior Sampling"] = nu["Bayesian-PS"]
    nu_as_up = {**nu, **load_lls("nonupd-as-updaters/updater-params")}
    nu_refit = {**nu, **load_lls("nonupd-as-updaters/refit")}
    summary, used = {}, []

    fig, axes = plt.subplots(2, 1, figsize=(3.42, 3.9), gridspec_kw={"hspace": 0.35})
    for ax, lls, title, key in (
            (axes[0], up, "Updaters (n = {n})", "updaters"),
            (axes[1], nu_as_up, "Non-updaters (n = {n}), updater beliefs and parameters", "non_updaters")):
        lls = {m: v for m, v in lls.items() if m != "Bayesian-Threshold-BR"}
        used += panel(ax, lls, title, summary, key)
    axes[1].set_xlabel("Participants (sorted by best-fitting model)")
    legends(fig, used, 0.04)
    savefig(fig, "fig5")

    fig, ax = plt.subplots(figsize=(3.42, 1.9))
    used = panel(ax, nu, "Non-updaters (n = {n}), all models: Bayesian model best for {k}/{n}",
                 summary, "non_updaters_all_models")
    ax.set_xlabel("Participants (sorted by best-fitting model)")
    legends(fig, used, -0.02)
    savefig(fig, "indiv_fits_appendix")

    models = drop_collapsed(nu_refit)
    dom = Counter(max(models, key=lambda m: v[m]) for v in posteriors(nu_refit, models).values())
    summary["refit_on_nonupdaters"] = {
        "n": sum(dom.values()), "bayesian_best": sum(c for m, c in dom.items() if m in BAYES),
        "counts": dict(dom.most_common())}

    with open(OUT_DIR / "indiv_fits_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Parameter search for the Bayesian models (2026-11-02 fit.py; Threshold-BR search from 2026-12-27)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from lib.predict import br, thresh_br, thresh_ps, walk
from lib.scoring import metrics

DMIN, DMAX = -70.0, 70.0  # Threshold-BR δ range


def fit_1d(f, grid, lo, hi):
    cache = {}
    def at(x):
        x = round(float(x), 6)
        if x not in cache:
            cache[x] = f(x)
        return cache[x]
    for x in grid:
        at(x)
    xs = sorted(cache)
    i = max(range(len(xs)), key=lambda j: cache[xs[j]])
    a, b = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    if b > a:
        minimize_scalar(lambda x: -at(x), bounds=(max(lo, a), min(hi, b)),
                        method="bounded", options={"xatol": 1e-4})
    return max(cache, key=cache.get)


def fit_bayes(ob, mask, PM, EV, objective="agg_ll"):
    """Fitted params of the six Bayesian models (2026-10-30 fit_helpers.fit_models)."""
    score = lambda M: metrics(M, ob, mask)[objective]
    P = {"Bayesian-PS": {}}
    P["Bayesian-BR"] = {"tau_softmax": fit_1d(lambda t: score(br(ob, EV, t)),
                                              np.geomspace(0.5, 50, 20), 0.01, 50)}
    cache = {}
    def wbr(v):
        k = (round(float(v[0]), 6), round(float(v[1]), 6))
        if k not in cache:
            cache[k] = score(br(ob, EV, *k))
        return cache[k]
    for t in np.geomspace(0.5, 50, 15):
        for e in np.linspace(0, 1, 21):
            wbr((t, e))
    minimize(lambda v: -wbr(v), x0=list(max(cache, key=cache.get)), method="L-BFGS-B",
             bounds=[(0.01, 50), (0, 1)], options={"eps": 1e-4})
    t, e = max(cache, key=cache.get)
    P["Bayesian-Walk-BR"] = {"tau_softmax": t, "epsilon_switch": e}
    P["Bayesian-Walk-PS"] = {"epsilon_switch": fit_1d(lambda e: score(walk(ob, PM, e)),
                                                      np.linspace(0, 1, 21), 0, 1)}

    # Threshold-PS: piecewise constant in δ; lower end of the best plateau
    cache = {}
    def tps_at(d):
        d = round(float(d), 4)
        if d not in cache:
            cache[d] = score(thresh_ps(ob, PM, d))
        return cache[d]
    grid = np.round(np.linspace(-1, 1, 201), 4)
    for d in grid:
        tps_at(d)
    best = max(cache.values())
    tops = [d for d in grid if cache[d] >= best - 1e-9]
    for d in np.round(np.arange(max(-1, min(tops) - 0.01), min(1, max(tops) + 0.01) + 1e-9, 0.0005), 4):
        tps_at(d)
    best = max(cache.values())
    P["Bayesian-Threshold-PS"] = {"delta": min(d for d, v in cache.items() if v >= best - 1e-9)}

    # Threshold-BR: τ optimised at every δ on the full grid (2026-12-27)
    rows = []
    for d in np.arange(DMIN, DMAX + 1e-9, 0.25):
        r = minimize_scalar(lambda t: -score(thresh_br(ob, EV, t, d)), bounds=(0.01, 50),
                            method="bounded", options={"xatol": 1e-3})
        rows.append((float(d), float(r.x), -float(r.fun)))
    best = max(r[2] for r in rows)
    d, t, _ = sorted(r for r in rows if r[2] >= best - 1e-6)[0]
    P["Bayesian-Threshold-BR"] = {"tau_softmax": t, "delta": d}
    return P

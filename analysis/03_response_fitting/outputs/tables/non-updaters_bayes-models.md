# non-updaters — bayes-models

Fit on 52 non-updaters by per-player agg-LL (λ = 0.01 lapse); higher is better. Bold = best in column. *combo-r is team-level: all 204 team-rounds, scored with the non-updaters fit, each player on their own type's belief.

| Model | Fitted params | combo-r* | marg-r | agg-LL | mean-LL |
|---|---|--:|--:|--:|--:|
| Bayesian-BR | τ_v = 14.41 | 0.428 | 0.077 | -1.049 | -1.058 |
| Bayesian-Walk-BR | τ_v = 14.29, ε_s = 0.40 | **0.483** | 0.220 | **-1.031** | **-0.998** |
| Bayesian-Threshold-BR | τ_v = 14.45, δ = -43.000 | 0.427 | 0.080 | -1.049 | -1.058 |
| Bayesian-PS | — | 0.394 | 0.393 | -1.105 | -1.103 |
| Bayesian-Walk-PS | ε_s = 0.58 | 0.443 | **0.426** | -1.041 | -1.058 |
| Bayesian-Threshold-PS | δ = -1.000 | 0.394 | 0.393 | -1.105 | -1.103 |

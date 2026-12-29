# updaters — bayes-models

Fit on 50 updaters by per-player agg-LL (λ = 0.01 lapse); higher is better. Bold = best in column. *combo-r is team-level: all 204 team-rounds, scored with the updaters fit, each player on their own type's belief.

| Model | Fitted params | combo-r* | marg-r | agg-LL | mean-LL |
|---|---|--:|--:|--:|--:|
| Bayesian-BR | τ_v = 8.86 | 0.428 | 0.180 | -0.978 | -1.001 |
| Bayesian-Walk-BR | τ_v = 8.93, ε_s = 0.57 | **0.478** | **0.572** | **-0.925** | **-0.883** |
| Bayesian-Threshold-BR | τ_v = 8.86, δ = -47.500 | 0.428 | 0.180 | -0.978 | -1.001 |
| Bayesian-PS | — | 0.394 | 0.377 | -0.985 | -0.945 |
| Bayesian-Walk-PS | ε_s = 0.59 | 0.442 | 0.564 | -0.943 | -0.920 |
| Bayesian-Threshold-PS | δ = -0.356 | 0.458 | 0.293 | -0.955 | -0.941 |

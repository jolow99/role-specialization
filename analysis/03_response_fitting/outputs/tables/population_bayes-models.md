# population — bayes-models

Fit on 102 population by per-player agg-LL (λ = 0.01 lapse); higher is better. Bold = best in column. *combo-r is team-level: all 204 team-rounds, scored with the population fit, each player on their own type's belief.

| Model | Fitted params | combo-r* | marg-r | agg-LL | mean-LL |
|---|---|--:|--:|--:|--:|
| Bayesian-BR | τ_v = 10.05 | 0.431 | 0.280 | -1.007 | -1.035 |
| Bayesian-Walk-BR | τ_v = 9.69, ε_s = 0.47 | **0.488** | 0.387 | **-0.985** | **-0.946** |
| Bayesian-Threshold-BR | τ_v = 10.05, δ = -47.500 | 0.431 | 0.280 | -1.007 | -1.035 |
| Bayesian-PS | — | 0.394 | 0.437 | -1.038 | -1.026 |
| Bayesian-Walk-PS | ε_s = 0.60 | 0.439 | **0.441** | -0.999 | -0.994 |
| Bayesian-Threshold-PS | δ = -0.345 | 0.457 | 0.404 | -1.016 | -1.031 |

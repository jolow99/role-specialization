# population — non-bayes-models

Fit on 102 population by per-player agg-LL (λ = 0.01 lapse); higher is better. Bold = best in column. *combo-r is team-level: all 204 team-rounds, scored with the population fit, each player on their own type's belief.

| Model | Fitted params | combo-r* | marg-r | agg-LL | mean-LL |
|---|---|--:|--:|--:|--:|
| Optimal | — | 0.253 | 0.493 | -2.329 | -2.368 |
| Top-5 | k = 5 (fixed) | 0.355 | **0.509** | -1.208 | -1.254 |
| Random-to-Optimal | — | 0.207 | 0.368 | -1.296 | -1.411 |
| Copy Others | — | -0.004 | 0.265 | -1.316 | -2.704 |
| Contradict Others | — | 0.293 | -0.215 | -1.097 | -1.307 |
| Random Walk | ε = 0.203 | **0.381** | 0.265 | **-1.021** | **-1.031** |
| Random | — | 0.243 | -0.000 | -1.099 | -1.099 |

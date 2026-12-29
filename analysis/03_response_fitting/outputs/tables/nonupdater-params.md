| Model | Non-updaters | Updaters | Reduces to |
|---|---|---|---|
| Bayesian-PS | — | — | Prior Sampling |
| Bayesian-Walk-PS | ε_s = 0.58 | ε_s = 0.59 | Random walk over the prior |
| Bayesian-Threshold-PS | δ = -1.000 | δ = -0.356 | Prior Sampling |
| Bayesian-BR | τ_v = 14.41 | τ_v = 8.86 | Near-flat softmax |
| Bayesian-Walk-BR | τ_v = 14.29, ε_s = 0.40 | τ_v = 8.93, ε_s = 0.57 | Random walk over a near-flat softmax |
| Bayesian-Threshold-BR | τ_v = 14.45, δ = -43.000 | τ_v = 8.86, δ = -47.500 | Bayesian-BR |

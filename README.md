# Role Specialization as a Boundedly Rational Process — data and code

Data, experiment code and model-fitting code for

> Low, J., Sajja, B., & Tan Zhi-Xuan. *Role Specialization as a Boundedly
> Rational Process.* (under review)

Three-player teams of Prolific participants played a cooperative battle
game in which each player privately chooses a role (Fighter, Tank or
Medic) and teammates' roles can only be inferred from their actions. We
model players as Bayesian agents that infer teammates' roles and then
choose their own, and compare six such models against seven non-Bayesian
baselines.

## Layout

```
data/
  exports/        De-identified Empirica exports, one folder per batch (5 batches, 50 games)
  environments/   The 15 all-human round environments: config, value matrix, attack sequence
experiment/       The Empirica web app participants played (client + server)
environments/     Value iteration over the game MDP, used to compute the value matrices
analysis/
  shared/         Data loading, Bayesian inference engine, evaluation helpers
  pipeline.py     Data filtering, posterior computation, metrics
  models.py       The six Bayesian role-selection models
  fit_inference.py   Stage 1: fit the inference engine to participants' role guesses
  fit_models.py      Stage 2: fit each Bayesian model under three objectives
  compare_models.py  Bayesian models + baselines, aggregate and per-participant fits
  results/        Outputs of the three scripts above
scripts/
  anonymize_exports.py   How data/exports was produced from the raw exports
```

## Reproducing the results

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python analysis/fit_inference.py    # Stage 1
uv run python analysis/fit_models.py       # Stage 2
uv run python analysis/compare_models.py   # model comparison
```

¹ The published Fig. 5 omits Mixture-PS (see the naming note below) and
renormalizes each participant's posterior over the remaining 13 models.
This does not change any participant's best-fitting model.

Run them in order (about one minute each); each step reads the previous step's output from
`analysis/results/`. The outputs of a full run are already included.

| Script | Output (in `analysis/results/`) | Paper |
|---|---|---|
| `fit_inference.py` | `stage1/best_inference_params.json` | Methods, "Inference fitting" ($\tau_p$, $\varepsilon$, $\beta$) |
| `fit_models.py` | `stage2/comparison_table.md`, `stage2/results.json` | *SI Appendix*, Table S3 (all models × all fitting objectives) |
| `compare_models.py` | `model_comparison/aggregate_table.md` | Table 2 (aggregate model comparison) |
| `compare_models.py` | `model_comparison/results.json` (`individual`), `model_comparison/figures/individual_fitting.png` | Fig. 5 (per-participant model fits)¹ |

Naming note: the code uses older model names. Code → paper:
`Bayesian-Belief` → Bayesian-PS, `Bayesian Walk-PS` → Bayesian-Walk-PS,
`Bayesian Thresh-PS` → Bayesian-Threshold-PS, `Bayesian-Value` →
Bayesian-BR, `Bayesian Walk` → Bayesian-Walk-BR, `Bayesian Threshold` →
Bayesian-Threshold-BR. `Mixture-PS` is an additional model that is not
reported in the paper (its fitted weight collapses it onto
Bayesian-Walk-PS).

## Data

`data/exports/` holds the five Empirica exports (one per treatment batch).
Each folder contains the standard Empirica tables: `player.csv`,
`game.csv`, `round.csv`, `stage.csv`, `playerRound.csv`,
`playerStage.csv`, `playerGame.csv`, `batch.csv`, `global.csv`. The
most useful field is `player.gameSummary`, a JSON record of every round
the player took part in: stat profiles, chosen roles and actions per
stage, role guesses about teammates, and outcomes. `analysis/shared/data_loading.py`
parses it.

**De-identification.** Prolific IDs, Prolific study and session IDs,
absolute timestamps on player records, and Empirica bookkeeping
timestamps were removed. In the exit survey, free-text answers,
nationality and education were removed and age was binned
(21–29, 30–39, 40–49, 50+); gender and the 1–7 coordination-quality rating
are kept. Empirica's random player and game IDs are kept so the tables
can be joined. See `scripts/anonymize_exports.py`.

**Exclusions.** 16 of the 50 games contained at least one participant who
dropped out and was replaced by an automated player; the analysis
excludes these games entirely, leaving 204 human team-rounds from 34
games (102 participants).

**Environments.** `data/environments/<profile>__<optimal combo>/`
contains, for each all-human round environment, `config.py` (stats, HP,
boss damage, attack probability), `values.npy` (expected team value of
each of the 27 role assignments in every state, shape
`(27, 2, team_hp+1, enemy_hp+1)`) and `lds.txt` (the boss's
attack-intent sequence). The full set of round configurations used by the
live experiment, including the 15 bot-round environments, is
`experiment/server/src/roundConfigPools.json`.

## Experiment

`experiment/` is the [Empirica](https://empirica.ly) app participants
played, including the tutorial, comprehension check, lobby, dropout
handling and bot rounds. See `experiment/README.md` to run it locally.
Copy `experiment/client/.env.example` to `.env` and set your own Prolific
completion code before deploying.

## Value matrices

`environments/` computes the value matrices by exact value iteration
with [memo](https://github.com/kach/memo) (install with
`uv sync --extra environments`). `config.py` sets the environment;
`V.py` writes `values.npy`; `search.py` sweeps a grid of candidate
environments.

## Ethics

The study was reviewed by the School of Computing Departmental Ethics
Review Committee, National University of Singapore (DERC-001052). All
participants gave informed consent.

## License

Code is released under the MIT License (`LICENSE`). Data in `data/` are
released under CC BY 4.0 (`data/LICENSE`).

## Citation

If you use this code or data, please cite the paper (citation to be added
on publication). Software citation metadata is in `CITATION.cff`.

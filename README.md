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
  run_all.py      Runs every stage below in order
  shared/         Data loading and the Bayesian inference engine
  lib/            Beliefs, response models, fitting and scoring
  01_inference/             Inference fit, updater / non-updater split, report accuracy
  02_ranking/               Value ranking of role combinations
  03_response_fitting/      Bayesian models and baselines, per group
  04_team_cases_and_indiv/  Team case studies and per-participant fits
  05_bot_rounds/            Play with bot teammates
  06_si_robustness/         Robustness checks
scripts/
  anonymize_exports.py   How data/exports was produced from the raw exports
```

## Reproducing the results

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python analysis/run_all.py          # every stage
uv run python analysis/run_all.py 03 04    # or selected stages
```

Later stages read the fits saved by 01 and 03. Each stage writes to its own
`outputs/` folder, and the outputs of a full run are already included.

| Paper item | Script (in `analysis/`) | Output (in the stage's `outputs/`) |
|---|---|---|
| Inference parameters, updater split, Table S5 | `01_inference/fit_inference.py` | `params.json`, `participant_types.csv`, `table_s5.*` |
| Report accuracy by type | `01_inference/report_accuracy.py` | `inf-acc.json` |
| Figs. 2, S5 | `01_inference/plot_calibration.py` | `calibration_updater.*`, `calibration_2x2.*` |
| Figs. 3, S7 | `02_ranking/topk_analysis.py` | `R2_topk_curves.*`, `SI_topk_by_condition.*`, `summary.md` |
| Fits behind Tables 2, S6-S8, S10 | `03_response_fitting/fit_models.py` | `<group>/*.json` |
| Tables 2, S6, S7, S8, S10 | `03_response_fitting/make_tables.py` | `tables/` |
| Figs. 5, S6, best-model counts | `04_team_cases_and_indiv/indiv_fits.py` | `fig5.*`, `indiv_fits_appendix.*`, `indiv_fits_summary.json` |
| Figs. 4, S1-S4 | `04_team_cases_and_indiv/team_cases.py` | `R3_team_case*`, `chosen_probs.md` |
| Fig. 6 | `05_bot_rounds/bot_adaptation.py` | `adaptation_by_stage_updaters.*` |
| Accuracy on bots' roles | `05_bot_rounds/bot_inference.py` | `bot_inference.json` |
| Rounds reaching stage 5 | `05_bot_rounds/within_round.py` | `within_round.json` |
| Time-aware V(t) tables | `06_si_robustness/value_by_turns.py` | `value_by_turns.npz` |
| Table S9 | `06_si_robustness/time_sensitive.py` | `time_sensitive.*` |
| Table S4 | `06_si_robustness/objective_fits.py` | `objective_fits.*` |
| Softmax flatness, Bayesian models vs Random Walk | `06_si_robustness/nonupdater_diagnostics.py` | `nonupdater_diagnostics.*` |

Not covered: Fig. 1 and Tables S1-S3, which describe the game and its environments.

Dates mentioned in script docstrings refer to folders in the authors' working
repository and are not needed to run anything here.

The value matrices in `data/environments/` are conditional on the boss's attack
intent. Players choose roles without seeing it, so the analysis averages over
intent with the displayed attack probability (`analysis/lib/values.py`).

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
released under CC BY 4.0 (`data/LICENSE`). The icons in
`analysis/04_team_cases_and_indiv/assets/` are from
[Twemoji](https://github.com/jdecked/twemoji), © Twitter, Inc. and other
contributors, licensed CC BY 4.0.

## Citation

If you use this code or data, please cite the paper (citation to be added
on publication). Software citation metadata is in `CITATION.cff`.

# Big Pilot Human Environments with Value Matrices

Each subfolder is named by stat profile and optimal role combo: `PROFILE__ROLE`.
For example, `411_222_222__FTM` is stat profile `411_222_222` with optimal role combo `FTM`.

## Contents per folder

| File | Description |
|------|-------------|
| `config.py` | Environment configuration: player stats, boss damage, team/enemy HP, enemy attack probability, horizon |
| `values.npy` | Precomputed optimal value matrix, shape `(27, 2, team_hp+1, enemy_hp+1)`, dtype `float32`. Axes: `[role_combo_index, intent, team_hp, enemy_hp]`. The 27 role combos are the lexicographic product of `{F, T, M}^3` (FFF=0, FFT=1, ..., MMM=26). |
| `lds.txt` | Low-discrepancy sequence of boss attack intents (0=no attack, 1=attack) used for simulation, one string of 10 digits. |

## Environment summary

| Folder | Profile | Role | Env ID | Seed | Uniquely optimal in | Source | LDS |
|--------|---------|------|--------|------|---------------------|--------|-----|
| `114_222_222__FFF` | `114_222_222` | FFF | 471 | 1 | 25/27 states | `output_7501` | 1000000011 |
| `114_222_222__MFT` | `114_222_222` | MFT | 3435 | 2 | 27/27 states | `output_7501` | 1000110011 |
| `114_222_222__MMM` | `114_222_222` | MMM | 4915 | 3 | 16/27 states | `human_envs_value_matrices` | 1011001100 |
| `141_222_222__MFF` | `141_222_222` | MFF | 5398 | 1 | 25/27 states | `output_7501` | 1110110111 |
| `141_222_222__TFF` | `141_222_222` | TFF | 855 | 1 | 27/27 states | `human_envs_value_matrices` | 1100100011 |
| `141_222_222__TFM` | `141_222_222` | TFM | 3337 | 3 | 27/27 states | `output_7501` | 1011001111 |
| `222_222_222__FFF` | `222_222_222` | FFF | 82 | 1 | 27/27 states | `human_envs_value_matrices` | 1100000011 |
| `222_222_222__FFT` | `222_222_222` | FFT | 54 | 3 | 27/27 states | `output_7501` | 1011001000 |
| `222_222_222__FTM` | `222_222_222` | FTM | 1049 | 1 | 27/27 states | `output_7501` | 1110110111 |
| `411_141_114__FFM` | `411_141_114` | FFM | 5189 | 1 | 14/27 states | `human_envs_value_matrices` | 1110110111 |
| `411_141_114__FTF` | `411_141_114` | FTF | 157 | 1 | 17/27 states | `human_envs_value_matrices` | 1100110011 |
| `411_141_114__FTM` | `411_141_114` | FTM | 139 | 1 | 27/27 states | `human_envs_value_matrices` | 1110110111 |
| `411_222_222__FFT` | `411_222_222` | FFT | 5271 | 7 | 19/27 states | `output_7501` | 1010000000 |
| `411_222_222__FMM` | `411_222_222` | FMM | 2712 | 2 | 16/27 states | `human_envs_value_matrices` | 1000010000 |
| `411_222_222__FTM` | `411_222_222` | FTM | 2743 | 7 | 27/27 states | `output_7501` | 1010000100 |

## Config parameters

- `PLAYER_STATS`: 3x3 matrix; rows are players, columns are [attack, defend, heal] stat values
- `BOSS_DAMAGE`: damage dealt by the boss per attack turn
- `TEAM_MAX_HP` / `ENEMY_MAX_HP`: max hit points for team and enemy
- `ENEMY_ATTACK_PROB`: probability the boss attacks on any given turn
- `HORIZON`: number of turns in the game

## Value matrix indexing

```python
import numpy as np

values = np.load("411_222_222__FTM/values.npy")

# Role combo index: F=0, T=1, M=2
# combo_index = r0 * 9 + r1 * 3 + r2
# e.g. FTM = 0*9 + 1*3 + 2 = 5

ftm_value_at_state = values[5, intent, team_hp, enemy_hp]
```

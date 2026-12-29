"""The only place value tables are loaded. V is averaged over the current turn's intent with the
displayed attack probability, since players choose roles without seeing the intent."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from shared import HUMAN_ENVS_DIR
from shared.env_loading import average_over_intent, load_env_config, read_attack_prob

VALUE_BY_TURNS = Path(__file__).resolve().parents[1] / "06_si_robustness" / "outputs" / "value_by_turns.npz"


def load_env(name):
    """Env config for `<stat_profile>__<optimal_roles>`, with intent-averaged V."""
    env = load_env_config(HUMAN_ENVS_DIR / name)
    env["values"] = average_over_intent(env["values"], read_attack_prob(HUMAN_ENVS_DIR / name))
    return env


def load_values_by_turns():
    """{env name: intent-averaged V(t), t = 0..10}, from 06_si_robustness/value_by_turns.py."""
    vt = np.load(VALUE_BY_TURNS)
    return {name: average_over_intent(vt[name], read_attack_prob(HUMAN_ENVS_DIR / name)) for name in vt.files}

import jax
import jax.numpy as jnp
from itertools import product

ATTACKER, DEFENDER, HEALER = 0, 1, 2
ATTACK, DEFEND, HEAL = 0, 1, 2
ENEMY_NO_ATTACK_INTENT, ENEMY_ATTACK_INTENT = 0, 1

ROLES = [ATTACKER, DEFENDER, HEALER]
ACTIONS = [ATTACK, DEFEND, HEAL]
ROLE_COMBOS = jnp.array(list(product(ROLES, repeat=3)))
ROLE_INDICES = jnp.array(list(range(27)))

TEAM_MAX_HP = 10
ENEMY_MAX_HP = 25

PLAYER_STATS = jnp.array([[1, 4, 1], [2, 2, 2], [2, 2, 2]])
ATTACK_STATS = PLAYER_STATS[:, ATTACK]
DEFEND_STATS = PLAYER_STATS[:, DEFEND]
HEAL_STATS = PLAYER_STATS[:, HEAL]

BOSS_DAMAGE = 7
ENEMY_ATTACK_PROB = 0.66

EPSILON, HORIZON = 1e-10, 10
H, W = TEAM_MAX_HP + 1, ENEMY_MAX_HP + 1
S = jnp.arange(2 * H * W)
ACTION_PROFILES = jnp.array(list(product(ACTIONS, repeat=3)))
A = jnp.arange(len(ACTION_PROFILES))

@jax.jit
def get_intent_and_hps_from_state(s):
    i = s // (H * W)
    rem = s % (H * W)
    return i, rem // W, rem % W

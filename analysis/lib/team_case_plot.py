"""Drawing code for the stage-by-stage team cases (Fig. 4, SI Figs. S1-S4).

Copied from the paper figure's renderer chain, only the parts it uses:
  icons       2026-06-17-pnas-figure-revisions/icons.py
  records     2026-06-16-pnas-figure-revisions/common_human.py
  diagram     2026-06-17 team_case.py, 2026-09-16-pnas-figure-revisions/team_case_model.py
  layout      2026-10-15-fig4-legend-options/{legend_options,grouped_variants,final6pt}.py (D5)
Importing this module scales all Axes.text / Axes.scatter sizes by K (from legend_options.py).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.collections
import matplotlib.pyplot as plt
import matplotlib.text
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from svgpath2mpl import parse_path

from shared.constants import SYMMETRIC_PROFILES
from shared.inference import softmax_role_dist

ASSETS = Path(__file__).resolve().parents[1] / "04_team_cases_and_indiv" / "assets"

# Logical name -> committed SVG file.
ROLE_SVG = {0: "role_fighter.svg", 1: "role_tank.svg", 2: "role_medic.svg"}
ACTION_SVG = {"A": "action_attack.svg", "B": "action_block.svg",
              "H": "action_heal.svg"}
BOSS_SVG = "boss_attack.svg"

ROLE_COLORS = {0: "#e74c3c", 1: "#3498db", 2: "#2ecc71"}   # F / T / M
TEAM_HP_COLOR = "#3498db"
ENEMY_HP_COLOR = "#e74c3c"
CARET_OK_COLOR = "#27ae60"     # green caret: observer correctly infers the role
CARET_BAD_COLOR = "#e74c3c"    # red caret: observer wrongly infers the role
OUTLINE_COLOR = "#222222"
SUBHEAD_COLOR = "#666"
BW_PANEL = "#ffffff"           # backdrop behind the model chart inside the role card
ACTION_NAME_TO_LETTER = {"ATTACK": "A", "BLOCK": "B", "HEAL": "H"}
BEL_TEXT = "Model beliefs & player inferences"

# geometry (data units), layout D5
COL_W = 1.25
TURN_W = COL_W / 2
CELL_PAD = 0.05
TRACK_H = 0.72
STRIP_Y0, STRIP_H = 0.04, 0.34   # model-chart strip inside the card (offset from card bottom, height)
BELIEF_H = 0.34
SUB_GAP, TOP_GAP, GROUP_GAP = 0.02, 0.03, 0.15
HP_H, HEAD_OFF, HDR_LINE = 0.22, 0.155, 0.31
BOSS_DY, BOSS_S = 0.185, 0.115
SH_TOP, BASE_OFF, LABEL_DY = 0.01, 0.10, 0.09

FIG_W = 7.0
OLD_IN_PER_UNIT = 0.658
TARGET = 6.05               # minimum printed text size (pt)
MIN_NOMINAL = 4.0           # smallest hard-coded diagram font

# set per figure in render6: text/marker magnification, data units per pt,
# Start column width, nominal size of the smallest text
K, UPP, START_W, SUB_FS = 1.0, None, 1.30, None

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
})

_orig_text = Axes.text
_orig_scatter = Axes.scatter


def _viewbox(root):
    vb = root.get("viewBox")
    if vb:
        x0, y0, w, h = (float(v) for v in re.split(r"[ ,]+", vb.strip()))
        return x0, y0, w, h
    return 0.0, 0.0, float(root.get("width", 36)), float(root.get("height", 36))


@lru_cache(maxsize=32)
def _load_subpaths(svg_name: str):
    """[(Path_in_unit_box, fill_color)] for one Twemoji SVG, pre-transformed
    into a centered [0,1]x[0,1] box with y flipped (upright)."""
    tree = ET.parse(ASSETS / svg_name)
    root = tree.getroot()
    _x0, _y0, w, h = _viewbox(root)
    scale = 1.0 / max(w, h)
    norm = (mtransforms.Affine2D()
            .translate(-_x0, -_y0)
            .scale(scale, -scale)
            .translate((1 - w * scale) / 2, (1 + h * scale) / 2))
    out = []
    for el in root.iter():
        if not el.tag.endswith("path"):
            continue
        d = el.get("d")
        if not d:
            continue
        fill = el.get("fill", "#000000")
        if fill.lower() == "none":
            continue
        out.append((parse_path(d).transformed(norm), fill))
    return out


def draw_svg(ax, svg_name: str, cx: float, cy: float, size: float,
             zorder: float = 6, alpha: float = 1.0):
    """Draw a committed Twemoji SVG centered at (cx, cy), spanning `size`
    data units, on an equal-aspect `ax`. Returns the PathPatches added."""
    place = (mtransforms.Affine2D()
             .translate(-0.5, -0.5).scale(size).translate(cx, cy)
             + ax.transData)
    patches = []
    for mpath, fill in _load_subpaths(svg_name):
        pp = PathPatch(mpath, transform=place, facecolor=fill, edgecolor="none",
                       linewidth=0, zorder=zorder, alpha=alpha, antialiased=True)
        ax.add_patch(pp)
        patches.append(pp)
    return patches


def draw_role_icon(ax, role_idx, cx, cy, size, zorder=6, alpha=1.0):
    return draw_svg(ax, ROLE_SVG[role_idx], cx, cy, size, zorder, alpha)


def draw_action_icon(ax, action_letter, cx, cy, size, zorder=6, alpha=1.0):
    return draw_svg(ax, ACTION_SVG[action_letter], cx, cy, size, zorder, alpha)


def human_round_record(key, team_prs, env_config):
    """Normalize one clean human team-round into a flat dict.

    Everything is in IN-GAME POSITION order (player_id), the same order the
    value matrices and inferred_roles keys use.
    """
    export_name, game_id, round_number = key
    rnd = team_prs[0].round
    cfg = rnd.config
    parts = rnd.stat_profile_id.split("_")
    player_stats = np.array([[int(c) for c in p] for p in parts], dtype=float)

    by_pid = {pr.player_id: pr for pr in team_prs}
    n_stages = max(len(pr.round.stages) for pr in team_prs)

    # per-player role per stage (position order)
    roles = {pid: [int(s.role_idx) for s in pr.round.stages]
             for pid, pr in by_pid.items()}
    role_seq = []
    for s in range(n_stages):
        rr = [0, 0, 0]
        for pid, rs in roles.items():
            if s < len(rs):
                rr[pid] = rs[s]
        role_seq.append(rr)

    # logged turns: list per stage of dicts (action, teamHealth, enemyHealth).
    # All three players log the same team/enemy HP; actions differ. Use the
    # per-player action from each player's own stage.turns.
    stage_turns = []
    for s in range(n_stages):
        turns_s = []
        ref_pr = next(pr for pr in team_prs if s < len(pr.round.stages))
        n_turns = len(ref_pr.round.stages[s].turns)
        for ti in range(n_turns):
            thp = float(ref_pr.round.stages[s].turns[ti]["teamHealth"])
            ehp = float(ref_pr.round.stages[s].turns[ti]["enemyHealth"])
            actions = {}
            for pid, pr in by_pid.items():
                if s < len(pr.round.stages) and ti < len(pr.round.stages[s].turns):
                    actions[pid] = pr.round.stages[s].turns[ti]["action"]
            turns_s.append({"team_hp": thp, "enemy_hp": ehp, "actions": actions})
        stage_turns.append(turns_s)

    n_turns_total = sum(len(t) for t in stage_turns)
    turn_intent = [int(c) for c in rnd.enemy_intent_sequence[:n_turns_total]]

    # reports made AT stage s (about stage s-1), keyed by observer pid:
    # {observer_pid: {target_pid: guessed_role}}
    inferred = {}
    for pid, pr in by_pid.items():
        for si, stage in enumerate(pr.round.stages):
            if si == 0 or not stage.inferred_roles:
                continue
            inferred.setdefault(si, {})[pid] = dict(stage.inferred_roles)

    return {
        "export_name": export_name,
        "game_id": game_id,
        "round_number": int(round_number),
        "outcome": rnd.outcome,
        "stat_profile_id": rnd.stat_profile_id,
        "symmetry": SYMMETRIC_PROFILES.get(rnd.stat_profile_id),
        "player_stats": player_stats,
        "roles": roles,                 # {pid: [role per stage]}
        "role_seq": role_seq,           # [ [r0,r1,r2] per stage ]
        "stage_turns": stage_turns,
        "turn_intent": turn_intent,
        "inferred": inferred,
        "team_max_hp": int(cfg.get("maxTeamHealth", 15)),
        "enemy_max_hp": int(cfg.get("maxEnemyHealth", 30)),
        "boss_damage": float(cfg.get("bossDamage", 2)),
        "eis": rnd.enemy_intent_sequence,
        "env_config": env_config,
        "n_stages": n_stages,
    }


def stage_start_hp(rec):
    """(team_hp, enemy_hp) at the START of each stage, from LOGGED turns."""
    out = [(float(rec["team_max_hp"]), float(rec["enemy_max_hp"]))]
    for s in range(rec["n_stages"]):
        turns = rec["stage_turns"][s]
        if turns:
            out.append((turns[-1]["team_hp"], turns[-1]["enemy_hp"]))
        else:
            out.append(out[-1])
    return out[:rec["n_stages"]]


def value_vector_27(rec, thp_f, ehp_f):
    """Expected utility of all 27 position-ordered combos (V is intent-averaged, so either slice)."""
    values = rec["env_config"]["values"]
    thp = int(np.clip(int(thp_f), 0, values.shape[2] - 1))
    ehp = int(np.clip(int(ehp_f), 0, values.shape[3] - 1))
    return values[:, 0, thp, ehp]


def _combo_index(role_by_pos):
    return role_by_pos[0] * 9 + role_by_pos[1] * 3 + role_by_pos[2]


def col_x(s):
    """Left edge of stage `s` (stages sit to the right of the Start column)."""
    return START_W + s * COL_W


def turn_x(s, j):
    return START_W + s * COL_W + (j + 0.5) * TURN_W


def start_cx():
    """Centre of the leading Start column."""
    return START_W / 2


def conditional_role_belief(joint, target, obs, obs_val):
    """Observer `obs`'s belief about `target`'s role from the observer model's
    joint posterior: P(role_target | role_obs = obs_val), marginalizing the
    third player. Conditioning on the observer's own (known) role is what makes
    the two teammates' beliefs about a given player differ (the joint is
    correlated via the memory drift-to-prior step)."""
    third = [a for a in range(3) if a not in (target, obs)][0]
    idx = [slice(None)] * 3
    idx[obs] = obs_val
    sub = joint[tuple(idx)]                       # 2-D over the two non-obs axes
    rem = [a for a in range(3) if a != obs]       # axis order within `sub`
    m = sub.sum(axis=rem.index(third))            # marginalize the third player
    t = m.sum()
    return m / t if t > 0 else np.ones(3) / 3.0


def flatten_turns(rec):
    """Per-turn dicts: global turn idx, intent, logged team/enemy HP, and
    each player's logged action letter."""
    out = []
    t = 0
    for s in range(rec["n_stages"]):
        for j, turn in enumerate(rec["stage_turns"][s]):
            out.append({
                "s": s, "j": j, "t": t,
                "intent": rec["turn_intent"][t] if t < len(rec["turn_intent"]) else 0,
                "thp": float(turn["team_hp"]),
                "ehp": float(turn["enemy_hp"]),
                "actions": {pid: ACTION_NAME_TO_LETTER.get(a, "?")
                            for pid, a in turn["actions"].items()},
            })
            t += 1
    return out


def trim_to_live(rec):
    """Drop trailing stages logged after the boss/team is already dead."""
    n_live = rec["n_stages"]
    for s in range(rec["n_stages"]):
        turns = rec["stage_turns"][s]
        if turns and (turns[-1]["enemy_hp"] <= 0 or turns[-1]["team_hp"] <= 0):
            n_live = s + 1
            break
    if n_live == rec["n_stages"]:
        return rec
    rec = dict(rec)
    rec["n_stages"] = n_live
    rec["role_seq"] = rec["role_seq"][:n_live]
    rec["stage_turns"] = rec["stage_turns"][:n_live]
    rec["roles"] = {pid: rs[:n_live] for pid, rs in rec["roles"].items()}
    n_turns = sum(len(t) for t in rec["stage_turns"])
    rec["turn_intent"] = rec["turn_intent"][:n_turns]
    rec["inferred"] = {si: m for si, m in rec["inferred"].items() if si < n_live}
    return rec


def _draw_stage_headers(ax, n_stages, y_top, y_bottom):
    # interior column separators only (Start|Stage1, then each stage boundary);
    # the outer left/right edges are left open to keep the figure uncluttered
    for x in [col_x(s) for s in range(n_stages)]:
        ax.plot([x, x], [y_bottom, y_top + 0.22], color="#ddd",
                linewidth=0.6, zorder=0)


def walk_predictions(traj, values, params):
    """Per stage: {'pred': [3 x (3,)], 'switch': [3 x (3,)], 'prior', 'combo'}.
    pred = Bayesian-Walk-BR per-player role distribution; switch = the
    value-softmax component alone (no stickiness)."""
    tau, eps = params["tau_softmax"], params["epsilon_switch"]
    out = []
    for stage in traj:
        switch = [np.asarray(softmax_role_dist(i, stage["intent"], stage["thp"],
                                               stage["ehp"], stage["prior"],
                                               values, tau), dtype=float)
                  for i in range(3)]
        pred = []
        for i in range(3):
            if stage["prev_roles"] is None:
                pred.append(switch[i])
            else:
                stick = np.zeros(3)
                stick[stage["prev_roles"][i]] = 1.0
                pred.append((1.0 - eps) * stick + eps * switch[i])
        out.append({"pred": pred, "switch": switch, "prior": stage["prior"],
                    "combo": stage["human_combo"], "thp": stage["thp"],
                    "ehp": stage["ehp"], "intent": stage["intent"]})
    return out


def stage_values(rec):
    """Per stage: (V of the played combo, best V over all 27 combos) at the
    stage-start HP -- the paper's expected return on a 0-100 scale."""
    out = []
    for s, (thp, ehp) in enumerate(stage_start_hp(rec)):
        V = value_vector_27(rec, thp, ehp)
        out.append((float(V[_combo_index(rec["role_seq"][s])]), float(V.max())))
    return out


def _fmt_p(p):
    s = f"{p:.2f}"
    return s[1:] if s.startswith("0") else s


def _text(self, x, y, s, *a, **kw):
    kw["fontsize"] = kw.get("fontsize", 7) * K
    return _orig_text(self, x, y, s, *a, **kw)


def _scatter(self, *a, **kw):
    if "s" in kw:
        kw["s"] = kw["s"] * K * K
    return _orig_scatter(self, *a, **kw)


Axes.text = _text
Axes.scatter = _scatter

_scratch = plt.figure(figsize=(2, 2), dpi=72)
_rend = _scratch.canvas.get_renderer()


def tw_pt(s, fs, weight="normal"):
    t = _orig_text(_scratch.gca(), 0, 0, s, fontsize=fs, fontweight=weight)
    w = t.get_window_extent(_rend).width       # px at 72 dpi == pt
    t.remove()
    return w


def _caret(ax, x, y, ok):
    """Caret under/over a bar. ok=True/False -> green (correct) / red (wrong):
    the human's reported guess over a belief chart."""
    color = CARET_OK_COLOR if ok else CARET_BAD_COLOR
    ax.scatter([x], [y], marker="^", s=12, facecolor=color,
               edgecolor="none", zorder=6)


def _center_line(ax, y, parts, fs):
    cx = start_cx()
    ws = [tw_pt(t, fs * K, "bold" if b else "normal") * UPP for t, b in parts]
    gap = 0.45 * fs * K * UPP
    tot = sum(ws) + gap * (len(parts) - 1)
    x = cx - tot / 2
    for (t, b), w in zip(parts, ws):
        ax.text(x, y, t, ha="left", va="center", fontsize=fs, color=SUBHEAD_COLOR if b else "#444",
                fontweight="bold" if b else "normal")
        x += w + gap


def _draw_player_group(ax, rec, turns, posteriors, preds, role_y, bel_y, pid):
    """P{pid}'s role track; beneath it ONE model sub-row holding, per stage,
    the two teammates' (model-inferred) beliefs about P{pid} entering the
    stage -- with the teammate's OWN reported guess as a green/red caret --
    and the Bayesian-Walk prediction of P{pid}'s role, with P{pid}'s actual
    choice outlined in black and its predicted probability printed."""
    n_stages = rec["n_stages"]

    # ---- Start column, card row: player id at the LEFT, compact STR/DEF/SUP
    # panel to its right (both on the card's icon line); below them, at the
    # height of the cards' white strips, the "Prediction" subheader and the
    # row's single π(Px | Model) label (not repeated per card). ----
    icon_cy = role_y + TRACK_H - 0.19          # same line as the role icons
    ax.text(0.16, icon_cy, f"P{pid + 1}", ha="center", va="center",
            fontsize=7, color="#222", fontweight="bold")
    st = [int(v) for v in rec["player_stats"][pid]]
    lab_x, bar_x0, bar_x1, stat_dy = 0.40, 0.66, 0.98, 0.105
    for k, name in enumerate(("STR", "DEF", "SUP")):
        row_cy = icon_cy + (1 - k) * stat_dy
        ax.text(lab_x, row_cy, name, ha="left", va="center", fontsize=4.2,
                color=ROLE_COLORS[k], fontweight="bold")
        ax.add_patch(Rectangle((bar_x0, row_cy - 0.022), bar_x1 - bar_x0, 0.044,
                               facecolor="#e6e6e6", edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((bar_x0, row_cy - 0.022),
                               (bar_x1 - bar_x0) * st[k] / 6.0, 0.044,
                               facecolor=ROLE_COLORS[k], edgecolor="none",
                               alpha=0.9, zorder=4))
        ax.text(bar_x1 + 0.04, row_cy, f"{st[k]}", ha="left", va="center",
                fontsize=4.4, color="#444", fontweight="bold")
    strip_mid = role_y + STRIP_Y0 + STRIP_H / 2
    _center_line(ax, strip_mid, [("Model prediction", True), (f"π(P{pid + 1} | Model)", False)], SUB_FS)

    # ---- role track: the 06-17 card (light role tint + border, role icon,
    # per-turn action icons) with the Bayesian-Walk prediction chart INSIDE
    # the card on its right-hand side, on a white panel. Bars = BW's predicted
    # distribution over P{pid}'s role at this stage (computed from the belief
    # charts in the column to the LEFT + P{pid}'s previous role). ----
    for s in range(n_stages):
        role = rec["role_seq"][s][pid]
        acts = [t["actions"].get(pid, "?") for t in turns if t["s"] == s]
        _draw_role_card_with_pred(ax, s, role_y, role, acts,
                                  preds[s]["pred"][pid], pid)

    # ---- belief sub-row: two mini charts per stage column, Pr(P{pid} | Py)
    # for each teammate Py = the model's Bayesian inference of what Py
    # believes about P{pid}'s role at the END of stage s (posteriors[s + 1],
    # conditioned on Py's role during stage s) -- the 06-17 timing. The Start
    # column carries the prior (posteriors[0]). The caret over a chart is Py's
    # OWN reported guess about P{pid} (logged at stage s + 1, about stage s),
    # The Pr(Px|Py) labels appear ONCE per row, under the Start column's prior
    # charts (leftmost instance of each small-multiple row); stage columns are
    # unlabelled.
    # placed over the guessed role: green if the guess equals P{pid}'s stage-s
    # role, red if not. The prior and the last stage carry no caret (no report
    # exists). ----
    observers = [o for o in range(3) if o != pid]
    reports_by_stage = {}   # {stage logged (0-based): {reporter: guess of pid}}
    for si, obs_map in rec["inferred"].items():
        for reporter, guesses in obs_map.items():
            if pid in guesses:
                reports_by_stage.setdefault(si, {})[reporter] = guesses[pid]

    base_y = bel_y + BASE_OFF
    slot_cx = [0.30 * COL_W, 0.70 * COL_W]
    # Start column: subheader above the two labelled prior charts
    _center_line(ax, bel_y + BELIEF_H - SH_TOP - 0.05, [(BEL_TEXT, True)], SUB_FS)
    start_slots = [start_cx() - 0.28, start_cx() + 0.28]

    for oi, obs in enumerate(observers):            # Start column: the prior
        belief = conditional_role_belief(posteriors[0], pid, obs,
                                         rec["role_seq"][0][obs])
        _mini_bars(ax, start_slots[oi], base_y, belief,
                   f"Pr(P{pid + 1} | P{obs + 1})", fs=4.0, label_dy=LABEL_DY)
    for s in range(n_stages):
        truth = rec["role_seq"][s][pid]
        reports = reports_by_stage.get(s + 1, {})       # reports ABOUT stage s
        for oi, obs in enumerate(observers):
            belief = conditional_role_belief(posteriors[s + 1], pid, obs,
                                             rec["role_seq"][s][obs])
            bar_cx = _mini_bars(ax, col_x(s) + slot_cx[oi], base_y, belief,
                                "")                 # labelled once, at Start
            guess = reports.get(obs)
            if guess is not None:
                _caret(ax, bar_cx[guess], base_y - 0.05, ok=(guess == truth))


def _mini_bars(ax, hc, base_y, dist, label, number=None, max_h=0.13,
               mbw=0.06, mgap=0.02, label_dy=0.10, fs=4.2, number_y=None,
               outline=None, number_fs=4.2):
    """A 3-bar role distribution centred at `hc` on baseline `base_y`, with a
    label beneath. number=role prints that bar's value above it; number="all"
    prints every bar's value (all in the same plain style) -- directly above
    each bar, or on the fixed line `number_y` when given. outline=role draws a
    bold dark outline round that bar. Returns {role: bar centre x}."""
    ax.plot([hc - 0.13, hc + 0.13], [base_y, base_y], color="#ccc",
            linewidth=0.5, zorder=3)
    bar_cx = {}
    for role in range(3):
        bx = hc + (role - 1) * (mbw + mgap) - mbw / 2
        bar_cx[role] = bx + mbw / 2
        h = max(float(dist[role]) * max_h, 0.010)
        ax.add_patch(Rectangle((bx, base_y), mbw, h,
                               facecolor=ROLE_COLORS[role],
                               edgecolor="none", alpha=0.80, zorder=4))
        if outline is not None and role == outline:
            ax.add_patch(Rectangle((bx, base_y), mbw, h, facecolor="none",
                                   edgecolor=OUTLINE_COLOR, linewidth=0.9,
                                   joinstyle="miter", zorder=5))
        if number is not None and (number == "all" or role == number):
            ny = base_y + h + 0.012 if number_y is None else number_y
            ax.text(bx + mbw / 2, ny, _fmt_p(dist[role]),
                    ha="center", va="bottom", fontsize=number_fs, color="#222",
                    zorder=6)
    if label:
        ax.text(hc, base_y - label_dy, label, ha="center", va="top",
                fontsize=fs, color="#444", zorder=6)
    return bar_cx


def _draw_role_card_with_pred(ax, s, ty, role, actions_this_stage, pred, pid):
    """06-17 role card (light tint + border), taller: ONE icon line on top --
    the role icon centred with the per-turn action icons on the same line,
    aligned under the HP strip's turn columns -- and the model's prediction
    chart on a white strip below. 09-16: every bar carries its probability and
    the role Px actually chose is marked by a bold outline round its bar."""
    x0 = col_x(s) + CELL_PAD
    w = COL_W - 2 * CELL_PAD
    bs = "round,pad=0,rounding_size=0.05"
    ax.add_patch(FancyBboxPatch((x0, ty), w, TRACK_H, boxstyle=bs,
                                facecolor=ROLE_COLORS[role], edgecolor="none",
                                alpha=0.15, zorder=2))
    ax.add_patch(FancyBboxPatch((x0, ty), w, TRACK_H, boxstyle=bs,
                                facecolor="none", edgecolor=ROLE_COLORS[role],
                                linewidth=1.1, alpha=0.85, zorder=3))
    # icon line: role icon centred, action icons under their turn columns
    icon_y = ty + TRACK_H - 0.19
    draw_role_icon(ax, role, col_x(s) + COL_W / 2, icon_y, size=0.30, zorder=5)
    for j, a in enumerate(actions_this_stage):
        if a in ("A", "B", "H"):
            draw_action_icon(ax, a, turn_x(s, j), icon_y, size=0.125, zorder=6)
    # bottom strip: white panel with the model's prediction chart (unlabelled
    # here -- the Start column carries the row's π(Px | Model) label)
    strip_y, strip_h = ty + STRIP_Y0, STRIP_H
    ax.add_patch(FancyBboxPatch((x0 + 0.04, strip_y), w - 0.08, strip_h,
                                boxstyle="round,pad=0,rounding_size=0.03",
                                facecolor=BW_PANEL, edgecolor="none",
                                alpha=0.9, zorder=3))
    base, max_h = strip_y + 0.075, 0.145
    hc = x0 + w / 2
    _mini_bars(ax, hc, base, pred, "", number="all", max_h=max_h,
               mbw=0.09, mgap=0.065, number_fs=4.0, outline=role)


def _draw_hp_strip(ax, rec, turns, hp_y):
    """Team/boss HP mini-bars per turn (06-17), but with the per-turn
    "turn 1 / turn 2" labels and the boss-attack marker moved ABOVE the bars,
    as a header row -- so each turn column is titled once
    at the top and nothing sits in the gap above P1's cards."""
    max_thp, max_ehp = rec["team_max_hp"], rec["enemy_max_hp"]
    bw = 0.15
    last_turn_of_stage = {tu["s"]: tu["t"] for tu in turns}
    head_y = hp_y + HP_H + HEAD_OFF          # baseline of the turn-header row

    # Start column: initial (full) HP
    for k, (val, mx, color) in enumerate(
            [(max_thp, max_thp, TEAM_HP_COLOR),
             (max_ehp, max_ehp, ENEMY_HP_COLOR)]):
        bx = start_cx() - bw - 0.015 if k == 0 else start_cx() + 0.015
        ax.add_patch(Rectangle((bx, hp_y), bw, HP_H, facecolor="#f2f2f2",
                               edgecolor="none"))
        ax.add_patch(Rectangle((bx, hp_y), bw, val / mx * HP_H, facecolor=color,
                               edgecolor="none", alpha=0.9))
        ax.text(bx + bw / 2, hp_y + HP_H + 0.03, f"{val:.0f}", ha="center",
                va="bottom", fontsize=5, color=color)
    ax.text(start_cx(), head_y, "initial", ha="center", va="bottom",
            fontsize=5, color="#999")

    for tu in turns:
        x = turn_x(tu["s"], tu["j"])
        label_turn = (tu["j"] == 0 or tu["t"] == last_turn_of_stage[tu["s"]])
        for k, (val, mx, color) in enumerate(
                [(tu["thp"], max_thp, TEAM_HP_COLOR),
                 (tu["ehp"], max_ehp, ENEMY_HP_COLOR)]):
            bx = x - bw - 0.015 if k == 0 else x + 0.015
            h = max(val / mx * HP_H, 0.004)
            ax.add_patch(Rectangle((bx, hp_y), bw, HP_H, facecolor="#f2f2f2",
                                   edgecolor="none"))
            ax.add_patch(Rectangle((bx, hp_y), bw, h, facecolor=color,
                                   edgecolor="none", alpha=0.9))
            if label_turn:
                ax.text(bx + bw / 2, hp_y + HP_H + 0.03, f"{val:.0f}",
                        ha="center", va="bottom", fontsize=5, color=color)
        # header row: "turn j" with the boss-attack marker beside it
        ax.text(x, head_y, f"turn {tu['j'] + 1}", ha="center", va="bottom",
                fontsize=5, color="#999")
        if tu["intent"] == 1:      # centred on the turn column, above its label
            draw_svg(ax, BOSS_SVG, x, head_y + BOSS_DY, size=BOSS_S, zorder=5)
    ax.plot([0.0, col_x(turns[-1]["s"]) + COL_W], [hp_y, hp_y],
            color="#bbb", linewidth=0.6)


class Legend:
    """Widgets are (width, height, draw(x_left, y_center)) in data units."""

    def __init__(self, ax, upp, fs):
        self.ax, self.upp, self.fs = ax, upp, fs
        self.LH = fs * 1.22 * upp          # line height

    def P(self, pt):
        return pt * self.upp

    def tw(self, s, fs=None):
        return self.P(tw_pt(s, fs or self.fs))

    def T(self, x, y, s, **kw):
        kw.setdefault("color", "#333")
        kw.setdefault("ha", "left")
        kw.setdefault("va", "center")
        return _orig_text(self.ax, x, y, s, fontsize=self.fs, **kw)

    def lines(self, x, yc, lines):
        n = len(lines)
        for k, ln in enumerate(lines):
            self.T(x, yc + ((n - 1) / 2 - k) * self.LH, ln)

    def icon_label(self, icon, label):
        P = self.P
        w = P(9) + self.tw(label)

        def draw(x, yc):
            icon(x + P(3.6), yc)
            self.T(x + P(8.6), yc, label)
        return w, P(8), draw

    def role_icon(self, r):
        P, ax = self.P, self.ax

        def icon(cx, cy):
            s = P(7.4)
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s,
                                   facecolor=ROLE_COLORS[r],
                                   edgecolor=ROLE_COLORS[r], linewidth=0.6,
                                   alpha=0.20, zorder=3))
            draw_role_icon(ax, r, cx, cy, size=P(7.4), zorder=5)
        return icon

    def action_icon(self, a):
        return lambda cx, cy: draw_action_icon(self.ax, a, cx, cy,
                                                  size=self.P(7.4), zorder=5)

    def hp_icon(self, cx, cy):
        P, ax = self.P, self.ax
        hbw, hh = P(2.8), P(7.2)
        ax.add_patch(Rectangle((cx - P(3.2), cy - hh / 2), hbw, hh,
                               facecolor=TEAM_HP_COLOR, edgecolor="none",
                               alpha=0.9, zorder=5))
        ax.add_patch(Rectangle((cx + P(0.3), cy - hh / 2), hbw, hh * 0.6,
                               facecolor=ENEMY_HP_COLOR, edgecolor="none",
                               alpha=0.9, zorder=5))

    def boss_icon(self, cx, cy):
        draw_svg(self.ax, BOSS_SVG, cx, cy, size=self.P(7.8), zorder=5)

    def value_key(self, lines_after):
        P = self.P
        head = "value (best)"
        hw = self.P(tw_pt(head, self.fs * 1.1))
        tail_w = max(self.tw(l) for l in lines_after)
        w = hw + P(3) + tail_w
        n = len(lines_after)

        def draw(x, yc):
            _orig_text(self.ax, x, yc, head, fontsize=self.fs * 1.1,
                       color="#666", ha="left", va="center")
            self.lines(x + hw + P(3), yc, lines_after)
        return w, max(P(8), n * self.LH), draw

    def bars_key(self, demo, lines, *, bw, gap, hmax, number=False,
                 panel=False, chosen=None, caret=None):
        P = self.P
        cw = 3 * bw + 2 * gap
        pad = P(2.2) if panel else 0.0
        text_w = max(self.tw(l) for l in lines)
        w = cw + 2 * pad + P(3.5) + text_w
        h = max(hmax + P(8) + (P(5) if caret else 0), len(lines) * self.LH)

        def draw(x, yc):
            ax = self.ax
            base = yc - hmax / 2 - P(1.5)
            bx0 = x + pad
            if panel:
                ax.add_patch(Rectangle((x, base - P(2.6)), cw + 2 * pad,
                                       hmax + P(9.6), facecolor="white",
                                       edgecolor="#ddd", linewidth=0.5,
                                       zorder=4))
            ax.plot([bx0 - P(0.5), bx0 + cw + P(0.5)], [base, base],
                    color="#ccc", linewidth=0.5, zorder=4)
            for r in range(3):
                hh = max(demo[r] * hmax, 0.010)
                bx = bx0 + r * (bw + gap)
                ax.add_patch(Rectangle((bx, base), bw, hh,
                                       facecolor=ROLE_COLORS[r],
                                       edgecolor="none", alpha=0.8, zorder=5))
                if chosen == r:
                    ax.add_patch(Rectangle((bx, base), bw, hh, facecolor="none",
                                           edgecolor=OUTLINE_COLOR,
                                           linewidth=0.9, joinstyle="miter",
                                           zorder=6))
                if number:
                    _orig_text(ax, bx + bw / 2, base + hh + P(0.7),
                               _fmt_p(demo[r]), fontsize=SUB_FS * K,
                               ha="center", va="bottom", color="#222",
                               zorder=6)
            if caret is not None:
                r, ok = caret
                _caret(ax, bx0 + r * (bw + gap) + bw / 2, base - P(3.2), ok)
            self.lines(x + cw + 2 * pad + P(3.5), yc, lines)
        return w, h, draw

    def outline_key(self, lines):
        P = self.P
        w = P(9) + max(self.tw(l) for l in lines)

        def draw(x, yc):
            ax = self.ax
            bw_, bh = P(3.4), P(7.2)
            ax.add_patch(Rectangle((x + P(1), yc - bh / 2), bw_, bh,
                                   facecolor=ROLE_COLORS[1], edgecolor="none",
                                   alpha=0.8, zorder=5))
            ax.add_patch(Rectangle((x + P(1), yc - bh / 2), bw_, bh,
                                   facecolor="none", edgecolor=OUTLINE_COLOR,
                                   linewidth=0.9, joinstyle="miter", zorder=6))
            self.lines(x + P(7.6), yc, lines)
        return w, max(P(8), len(lines) * self.LH), draw

    def caret_key(self, oks, lines):
        """one or two carets (ok flags) followed by text"""
        P = self.P
        cw = P(5.0) * len(oks)
        w = cw + P(2) + max(self.tw(l) for l in lines)

        def draw(x, yc):
            for i, ok in enumerate(oks):
                _caret(self.ax, x + P(2.4) + i * P(5.0), yc, ok)
            self.lines(x + cw + P(2), yc, lines)
        return w, max(P(7), len(lines) * self.LH), draw

    def row_height(self, widgets):
        return max(h for _, h, _ in widgets)


def keys(L):
    """Build all key widgets."""
    k = {}
    k["fighter"] = L.icon_label(L.role_icon(0), "fighter")
    k["tank"] = L.icon_label(L.role_icon(1), "tank")
    k["medic"] = L.icon_label(L.role_icon(2), "medic")
    k["attack"] = L.icon_label(L.action_icon("A"), "attack")
    k["block"] = L.icon_label(L.action_icon("B"), "block")
    k["heal"] = L.icon_label(L.action_icon("H"), "heal")
    k["hp"] = L.icon_label(L.hp_icon, "team / boss HP")
    k["boss"] = L.icon_label(L.boss_icon, "boss attacks")
    k["value"] = L.value_key(["expected return of chosen", "roles (best possible)"])
    k["pi"] = L.bars_key([0.20, 0.62, 0.18], ["π(Px | Model): predicted role of Px"],
                         number=True, panel=True, chosen=1, bw=0.09, gap=0.065, hmax=0.145)
    k["chose"] = L.outline_key(["role Px chose"])
    k["pr"] = L.bars_key([0.55, 0.30, 0.15], ["Pr(Px | Py): Py's belief about Px's role"],
                         bw=0.04, gap=0.02, hmax=0.12, caret=(0, True))
    k["carets"] = L.caret_key([True, False], ["Py correctly / wrongly infers Px's role"])
    return k


def legend_grouped(ax, upp, fs, ext, intra_pt=6.0, inter_pt=26.0):
    L = Legend(ax, upp, fs)
    k = keys(L)
    P = L.P
    G1 = [k["fighter"], k["tank"], k["medic"]]
    G2 = [k["attack"], k["block"], k["heal"]]
    G3 = [k["hp"], k["boss"]]
    GV = [k["value"]]
    G4 = [k["pi"], k["chose"]]
    G5 = [k["pr"], k["carets"]]
    intra = P(intra_pt)
    gw = lambda g: sum(w for w, _, _ in g) + intra * (len(g) - 1)
    x0, x1 = ext["x0"], ext["x1"]
    row1 = [G1, G2, G3, GV]
    row2 = [G4, G5]
    # one shared gap between groups, wide enough that row 1 reaches the right edge
    inter = max(P(inter_pt), (x1 - x0 - sum(gw(g) for g in row1)) / (len(row1) - 1))
    h1 = max(L.row_height(g) for g in row1)
    h2 = max(L.row_height(g) for g in row2)
    y = ext["y0"] - P(7)
    ax.plot([x0, x1], [y + P(2.5), y + P(2.5)], color="#ccc", linewidth=0.5)
    y1 = y - P(2) - h1 / 2
    y2 = y1 - h1 / 2 - P(5) - h2 / 2

    def draw_row(groups, yc, gap):
        x = x0
        for g in groups:
            for w, _, draw in g:
                draw(x, yc)
                x += w + intra
            x += gap - intra
    draw_row(row1, y1, inter)
    draw_row(row2, y2, inter)


def tight_data_bbox(fig, ax):
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    xs, ys = [], []
    for a in list(ax.texts) + list(ax.patches) + list(ax.lines) + list(ax.collections):
        try:
            bb = a.get_window_extent(r)
        except Exception:
            continue
        if bb is None or not np.isfinite(bb.get_points()).all():
            continue
        if isinstance(a, matplotlib.text.Text) and not a.get_text():
            continue
        p = inv.transform(bb.get_points())
        if isinstance(a, matplotlib.collections.PathCollection):
            o = np.asarray(a.get_offsets())
            xs += list(o[:, 0] - 0.09) + list(o[:, 0] + 0.09)
            ys += list(o[:, 1] - 0.09) + list(o[:, 1] + 0.09)
            continue
        xs += [p[0][0], p[1][0]]
        ys += [p[0][1], p[1][1]]
    return min(xs), min(ys), max(xs), max(ys)


def new_fig(xr, yc, xc):
    fig = plt.figure(figsize=(FIG_W, FIG_W), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.set_xlim(xc - xr / 2, xc + xr / 2)
    ax.set_ylim(yc - xr / 2, yc + xr / 2)
    ax.axis("off")
    return fig, ax


def header_plan(texts, p, W, gap_pt=4.0):
    """one line if 'Stage j' (>= p+1.5 pt, <=10 pt) + value (p pt) fits, else two lines."""
    for sp in (10.0, 9.5, 9.0, 8.5, 8.0):
        if sp < p + 1.0:
            break
        wid = max((tw_pt(a, sp, "bold") + gap_pt + tw_pt(b, p)) * UPP for a, b in texts)
        if wid <= W:
            return ("one", sp, wid / W)
    return ("two", 9.0, None)


def draw_header(ax, vals, n, plan, p):
    texts = [(f"Stage {s + 1}", f"value {vals[s][0]:.0f} (best {vals[s][1]:.0f})") for s in range(n)]
    mode, sp, _ = plan
    gap = 4.0 * UPP
    for s, (a, b) in enumerate(texts):
        cx = col_x(s) + COL_W / 2
        if mode == "one":
            wa = tw_pt(a, sp, "bold") * UPP
            wb = tw_pt(b, p) * UPP
            x = cx - (wa + gap + wb) / 2
            ax.text(x, 0.0, a, ha="left", va="baseline", fontsize=sp / K, fontweight="bold", color="#333")
            ax.text(x + wa + gap, 0.0, b, ha="left", va="baseline", fontsize=p / K, color="#666")
        else:
            ax.text(cx, 0.0, b, ha="center", va="baseline", fontsize=p / K, color="#666")
            ax.text(cx, 0.17, a, ha="center", va="baseline", fontsize=sp / K, fontweight="bold", color="#333")
    ax.text(start_cx(), 0.17 if mode == "two" else 0.0, "Start", ha="center", va="baseline",
            fontsize=sp / K, fontweight="bold", color="#777")


def draw_diagram3(ax, rec, post, preds, plan, p):
    n = rec["n_stages"]
    turns = flatten_turns(rec)
    vals = stage_values(rec)
    extra = 0.17 if plan[0] == "two" else 0.0
    hp_y = -HP_H - (HEAD_OFF + HDR_LINE)
    role_ys, bel_ys = [], []
    yy = hp_y - 0.08
    for _ in range(3):
        yy -= TOP_GAP
        ry = yy - TRACK_H
        by = ry - SUB_GAP - BELIEF_H
        role_ys.append(ry); bel_ys.append(by)
        yy = by - GROUP_GAP
    _draw_stage_headers(ax, n, y_top=-0.02 + extra, y_bottom=bel_ys[-1] + 0.02)
    draw_header(ax, vals, n, plan, p)
    _draw_hp_strip(ax, rec, turns, hp_y)
    for pid in range(3):
        _draw_player_group(ax, rec, turns, post, preds, role_ys[pid], bel_ys[pid], pid)
    x1 = col_x(n - 1) + COL_W
    for i in range(2):
        y_sep = (bel_ys[i] + role_ys[i + 1] + TRACK_H) / 2
        ax.plot([0.0, x1], [y_sep, y_sep], color="#bbb", linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)


def render6(path, rec, post, preds, s_print):
    """Draw one case to <path>.{png,pdf}; all text >= 6 pt at printed scale s_print."""
    global K, UPP, START_W, SUB_FS
    p = TARGET / s_print                  # minimum text size in native page pt
    xr = 9.0
    PAD_IN = 0.03
    for it in range(12):
        nat = (FIG_W / xr) / OLD_IN_PER_UNIT
        K = max(nat, p / MIN_NOMINAL)
        UPP = xr / (FIG_W * 72)
        # Start column wide enough for the one-line subheaders at p pt
        need = max(tw_pt(BEL_TEXT, p, "bold"),
                   tw_pt("Model prediction", p, "bold") + tw_pt("π(P1 | Model)", p) + 0.45 * p) * UPP
        START_W = max(1.30, need / 0.95)
        SUB_FS = p / K
        texts = [(f"Stage {s + 1}", "value 88 (best 88)") for s in range(rec["n_stages"])]
        plan = header_plan(texts, p, COL_W * 0.95)
        fig, ax = new_fig(xr, -2, 3.3)
        draw_diagram3(ax, rec, post, preds, plan, p)
        ext = dict(zip(("x0", "y0", "x1", "y1"), tight_data_bbox(fig, ax)))
        legend_grouped(ax, UPP, p, ext)
        bx0, by0, bx1, by1 = tight_data_bbox(fig, ax)
        pad = PAD_IN * xr / FIG_W
        xr_new = (bx1 - bx0) + 2 * pad
        if abs(xr_new - xr) < 0.004 or it == 11:
            ax.set_xlim(bx0 - pad, bx1 + pad); ax.set_ylim(by0 - pad, by1 + pad)
            h = FIG_W * (by1 - by0 + 2 * pad) / (bx1 - bx0 + 2 * pad)
            fig.set_size_inches(FIG_W, h)
            fig.savefig(f"{path}.png", dpi=300, facecolor="white")
            fig.savefig(f"{path}.pdf", facecolor="white")
            plt.close(fig)
            return
        plt.close(fig)
        xr = xr_new

"""Top-K / Bottom-K curves of played role combinations: main-text Fig. 3 (R2_topk_curves)
and SI Fig. S7 (SI_topk_by_condition), plus the ranking statistics quoted in the paper (summary.md).

Copied from 2026-12-23_topk-by-condition/topk_by_condition.py (S7),
2026-06-07-instrumental-rationality/instrumental_rationality.py (Fig. 3) and
2026-06-05-paper-figures-v2/common.py (ranking). Only V differs: averaged over intent with the
displayed attack probability (lib/values.py) instead of the round's realized attack frequency.

Run from the repository root:
    uv run python analysis/02_ranking/topk_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.data import load_records  # noqa: E402
from shared.constants import ROLE_CHAR_TO_IDX, TURNS_PER_STAGE  # noqa: E402
from shared.inference import game_step, preferred_action  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"

N_BOOT = 10_000
SEED = 0

# Table S1 order: 5 rows (stat profiles) x 3 columns (environments)
TABLE_S1_GRID = [
    ("114,222,222", [(1, "114_222_222_FFF", "FFF"), (2, "114_222_222_MFT", "MFT"), (3, "114_222_222_MMM", "MMM")]),
    ("141,222,222", [(4, "141_222_222_MFF", "MFF"), (5, "141_222_222_TFF", "TFF"), (6, "141_222_222_TFM", "TFM")]),
    ("222,222,222", [(7, "222_222_222_FFF", "FFF"), (8, "222_222_222_FFT", "FFT"), (9, "222_222_222_FTM", "FTM")]),
    ("411,141,114", [(10, "411_141_114_FFM", "FFM"), (11, "411_141_114_FTF", "FTF"), (12, "411_141_114_FTM", "FTM")]),
    ("411,222,222", [(13, "411_222_222_FFT", "FFT"), (14, "411_222_222_FMM", "FMM"), (15, "411_222_222_FTM", "FTM")]),
]

# PNAS single column
FIG_W = 3.42
FIG_H = 2.45

HUMAN_COLOR = "#000000"
ACCENT_COLOR = "#8e44ad"
REF_COLOR = "#999999"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})


def replay_state_per_stage(record):
    """Yield (stage_idx, team_hp, enemy_hp) at the START of each stage."""
    env = record["env_config"]
    player_stats = env["player_stats"]
    boss_damage = env["boss_damage"]
    team_max_hp = env["team_max_hp"]

    team_hp = float(team_max_hp)
    enemy_hp = float(env["enemy_max_hp"])
    lds = record["lds"]
    turn_idx = 0
    for s, combo in enumerate(record["stage_roles"]):
        if team_hp <= 0 or enemy_hp <= 0 or turn_idx >= len(lds):
            return
        yield s, team_hp, enemy_hp
        roles = [ROLE_CHAR_TO_IDX[c] for c in combo]
        for _ in range(TURNS_PER_STAGE):
            if turn_idx >= len(lds) or team_hp <= 0 or enemy_hp <= 0:
                break
            intent = int(lds[turn_idx])
            actions = [preferred_action(roles[i], intent, team_hp, team_max_hp)
                       for i in range(3)]
            team_hp, enemy_hp = game_step(intent, team_hp, enemy_hp, actions,
                                          player_stats, boss_damage,
                                          team_max_hp)
            turn_idx += 1


def stage_value_vector(record, thp_f, ehp_f):
    """Intent-averaged value of all 27 combos at a stage-start state."""
    env = record["env_config"]
    values = env["values"]
    thp = min(int(thp_f), values.shape[2] - 1)
    ehp = min(int(ehp_f), values.shape[3] - 1)
    if thp < 0 or ehp < 0:
        return None
    return values[:, 0, thp, ehp]  # both intent slices are identical


def combo_to_idx(combo: str) -> int:
    return (ROLE_CHAR_TO_IDX[combo[0]] * 9 + ROLE_CHAR_TO_IDX[combo[1]] * 3
            + ROLE_CHAR_TO_IDX[combo[2]])


def compute_rank_rows(records):
    """One row per team-stage: rank of the played combo among all 27."""
    rows = []
    for ri, rec in enumerate(records):
        for s, thp_f, ehp_f in replay_state_per_stage(rec):
            vals = stage_value_vector(rec, thp_f, ehp_f)
            if vals is None:
                continue
            chosen = rec["stage_roles"][s]
            order = np.argsort(-vals)
            rank = int(np.where(order == combo_to_idx(chosen))[0][0]) + 1
            rows.append({
                "record_idx": ri,
                "game_id": rec["game_id"],
                "round_number": int(rec["round_number"]),
                "stage": int(s),
                "rank": rank,
                "chosen_combo": chosen,
                "env_id": rec["env_id"],
                "stat_profile": rec["stat_profile"],
            })
    return rows


def curves_from_ranks(ranks: np.ndarray):
    """Top-K / Bottom-K cumulative curves (length 27) from 1-indexed ranks."""
    n = len(ranks)
    c = np.cumsum(np.bincount(ranks, minlength=28)[1:28]) / n
    top = c
    bot = np.empty(27)
    bot[:-1] = 1.0 - c[:26][::-1]
    bot[-1] = 1.0
    return top, bot


def boot_curves(cluster: np.ndarray, ranks: np.ndarray,
                n_boot: int = N_BOOT, seed: int = SEED):
    """95% percentile cluster-bootstrap CI bands over team-rounds."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(cluster, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    members = [np.flatnonzero(inv == c) for c in range(n_clusters)]
    top_b = np.empty((n_boot, 27))
    bot_b = np.empty((n_boot, 27))
    for b in range(n_boot):
        picked = rng.integers(0, n_clusters, n_clusters)
        idx = np.concatenate([members[c] for c in picked])
        top_b[b], bot_b[b] = curves_from_ranks(ranks[idx])
    return (np.percentile(top_b, [2.5, 97.5], axis=0),
            np.percentile(bot_b, [2.5, 97.5], axis=0))


def savefig(fig, name: str):
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        path = OUT_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kw)
        print(f"[topk] wrote {path}")


def fig_topk_curves(rows, ranks, top, bot):
    cluster = np.array([r["record_idx"] for r in rows])
    top_ci, bot_ci = boot_curves(cluster, ranks, seed=SEED + 200)

    ks = np.arange(1, 28)
    uniform = ks / 27.0

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(ks, uniform, "--", color=REF_COLOR, linewidth=0.8, zorder=1,
            label="uniform random (K/27)")

    ax.fill_between(ks, bot_ci[0], bot_ci[1], color=ACCENT_COLOR, alpha=0.18,
                    linewidth=0, zorder=2)
    ax.plot(ks, bot, "s-", color=ACCENT_COLOR, markersize=1.8, linewidth=1.0,
            zorder=3, label="Bottom-K")

    ax.fill_between(ks, top_ci[0], top_ci[1], color=HUMAN_COLOR, alpha=0.15,
                    linewidth=0, zorder=2)
    ax.plot(ks, top, "o-", color=HUMAN_COLOR, markersize=1.8, linewidth=1.0,
            zorder=4, label="Top-K")

    ax.annotate(f"Top-1: {top[0]:.0%}", xy=(1, top[0]),
                xytext=(1.0, 0.42), fontsize=6, color=HUMAN_COLOR,
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=HUMAN_COLOR,
                                linewidth=0.5, shrinkA=1, shrinkB=2))
    ax.annotate(f"Top-5: {top[4]:.0%}", xy=(5, top[4]),
                xytext=(4.4, 0.68), fontsize=6, color=HUMAN_COLOR,
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=HUMAN_COLOR,
                                linewidth=0.5, shrinkA=1, shrinkB=2))

    ax.set_xlabel("K (number of best / worst combos)")
    ax.set_ylabel("Fraction of team-stages")
    ax.set_xlim(0.5, 27.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 27])
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(lbl) for lbl in
             ("Top-K", "Bottom-K", "uniform random (K/27)")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", frameon=False, handlelength=1.6,
              borderpad=0.2, labelspacing=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=0.3)
    savefig(fig, "R2_topk_curves")
    plt.close(fig)
    return top_ci, bot_ci


def main():
    records = load_records()
    rows = compute_rank_rows(records)
    all_ranks = np.array([r["rank"] for r in rows])
    all_top, all_bot = curves_from_ranks(all_ranks)
    all_top_ci, all_bot_ci = fig_topk_curves(rows, all_ranks, all_top, all_bot)

    plt.rcParams.update({"legend.fontsize": 6.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2})

    ks = np.arange(1, 28)
    uniform = ks / 27.0

    # PNAS two-column full-page grid: 7.0 in wide x 8.0 in tall
    fig, axes = plt.subplots(
        5, 3, figsize=(7.0, 8.0), sharex=True, sharey=True
    )

    summary_rows = []

    for r_idx, (profile_lbl, envs) in enumerate(TABLE_S1_GRID):
        for c_idx, (env_num, env_id, opt_lbl) in enumerate(envs):
            ax = axes[r_idx, c_idx]
            sub = [row for row in rows if row["env_id"] == env_id]

            ranks = np.array([row["rank"] for row in sub])
            cluster = np.array([row["record_idx"] for row in sub])
            n_rounds = len(np.unique(cluster))
            n_stages = len(ranks)

            top, bot = curves_from_ranks(ranks)
            top_ci, bot_ci = boot_curves(
                cluster, ranks, n_boot=N_BOOT, seed=SEED + 100 + env_num
            )

            # Plot uniform reference, Bottom-K, Top-K (matching Fig. 3)
            ax.plot(ks, uniform, "--", color=REF_COLOR, linewidth=0.75,
                    zorder=1, label="Uniform random (K/27)")

            ax.fill_between(ks, bot_ci[0], bot_ci[1], color=ACCENT_COLOR,
                            alpha=0.18, linewidth=0, zorder=2)
            ax.plot(ks, bot, "s-", color=ACCENT_COLOR, markersize=1.4,
                    linewidth=0.9, zorder=3, label="Bottom-K")

            ax.fill_between(ks, top_ci[0], top_ci[1], color=HUMAN_COLOR,
                            alpha=0.15, linewidth=0, zorder=2)
            ax.plot(ks, top, "o-", color=HUMAN_COLOR, markersize=1.4,
                    linewidth=0.9, zorder=4, label="Top-K")

            # Clean panel title & compact Top-1 / Top-5 stats
            ax.set_title(
                f"#{env_num}: {opt_lbl}  (n = {n_rounds} rounds, {n_stages} stages)",
                fontsize=6.5, fontweight="bold", pad=3.5,
            )
            ax.text(
                0.04, 0.94,
                f"Top-1: {top[0]:.0%}\nTop-5: {top[4]:.0%}",
                transform=ax.transAxes, fontsize=5.8, color="#333333",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.75),
                zorder=5,
            )

            ax.set_xlim(0.5, 27.5)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 27])
            ax.set_ylim(0, 1.03)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.spines[["top", "right"]].set_visible(False)

            if c_idx == 0:
                ax.set_ylabel(
                    f"{profile_lbl}\nFraction of stages",
                    fontsize=6.5, labelpad=4,
                )
            if r_idx == 4:
                ax.set_xlabel("K (number of best / worst combos)", fontsize=6.5)

            summary_rows.append({
                "env_num": env_num,
                "profile": profile_lbl,
                "env_id": env_id,
                "opt": opt_lbl,
                "n_rounds": n_rounds,
                "n_stages": n_stages,
                "mean_rank": float(ranks.mean()),
                "top1": float(top[0]),
                "top1_ci": (float(top_ci[0, 0]), float(top_ci[1, 0])),
                "top5": float(top[4]),
                "top5_ci": (float(top_ci[0, 4]), float(top_ci[1, 4])),
                "bot5": float(bot[4]),
                "bot5_ci": (float(bot_ci[0, 4]), float(bot_ci[1, 4])),
            })

    # Shared legend centered above the grid
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(lbl) for lbl in
             ("Top-K", "Bottom-K", "Uniform random (K/27)")]
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=False, handlelength=1.8, columnspacing=1.5,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968), h_pad=0.9, w_pad=0.7)

    savefig(fig, "SI_topk_by_condition")
    plt.close(fig)

    # Write summary.md
    lines = [
        "# Top-K / Bottom-K Role-Combination Curves by Game Condition",
        "",
        f"All environments (Fig. 3): {len(records)} team-rounds, {len(rows)} stages, mean rank **{all_ranks.mean():.2f}**",
        "",
        "| K | Top-K | 95% CI | Bottom-K | 95% CI | Uniform |",
        "|--:|--:|---|--:|---|--:|",
        *(f"| {i + 1} | {all_top[i]:.1%} | [{all_top_ci[0][i]:.1%}, {all_top_ci[1][i]:.1%}] | {all_bot[i]:.1%} "
          f"| [{all_bot_ci[0][i]:.1%}, {all_bot_ci[1][i]:.1%}] | {(i + 1) / 27:.1%} |" for i in (0, 4)),
        "",
        "Matches main-text Fig. 3 (`R2_topk_curves.pdf`) broken down across the 15 all-human environments (Table S1 order).",
        "CIs are 95% cluster bootstraps over team-rounds within each environment (10,000 resamples).",
        "",
        "Chance baselines: Top-1 = 3.7%, Top-5 = 18.5%, Bottom-5 = 18.5%, Mean rank = 14.0.",
        "",
        "| # | Profile | Opt | Rounds | Stages | Mean rank | Top-1 (95% CI) | Top-5 (95% CI) | Bottom-5 (95% CI) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        lines.append(
            f"| {s['env_num']} | `{s['profile']}` | {s['opt']} "
            f"| {s['n_rounds']} | {s['n_stages']} | {s['mean_rank']:.2f} "
            f"| {s['top1']:.1%} ({s['top1_ci'][0]:.1%}–{s['top1_ci'][1]:.1%}) "
            f"| {s['top5']:.1%} ({s['top5_ci'][0]:.1%}–{s['top5_ci'][1]:.1%}) "
            f"| {s['bot5']:.1%} ({s['bot5_ci'][0]:.1%}–{s['bot5_ci'][1]:.1%}) |"
        )

    n_top5_above = sum(1 for s in summary_rows if s["top5"] > 5 / 27)
    n_top5_ci_above = sum(1 for s in summary_rows if s["top5_ci"][0] > 5 / 27)
    n_rank_below = sum(1 for s in summary_rows if s["mean_rank"] < 14.0)
    n_bot5_below = sum(1 for s in summary_rows if s["bot5"] < 5 / 27)
    lines += [
        "",
        "## Quick checks",
        f"- Environments with mean rank better than chance (< 14.0): **{n_rank_below} / 15**",
        f"- Environments with Top-5 above chance (> 18.5%): **{n_top5_above} / 15** (95% CI strictly above chance: **{n_top5_ci_above} / 15**)",
        f"- Environments with Bottom-5 below chance (< 18.5%): **{n_bot5_below} / 15**",
    ]
    md_path = OUT_DIR / "summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"[topk] wrote {md_path}")


if __name__ == "__main__":
    main()

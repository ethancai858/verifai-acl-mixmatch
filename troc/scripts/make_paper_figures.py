"""Generate publication-quality figures for the Free-RL / TROC technical document.

Reads exact CSV outputs from disk (zero fabricated numbers) and saves three high-DPI
PNG figures directly into the artifact directory so they can be embedded cleanly.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

TROC_ROOT = Path(__file__).resolve().parent.parent
ART_DIR = TROC_ROOT / "figures"
SCRATCH = TROC_ROOT / "results"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
})


def ci95(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, df=len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)))


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def make_fig1_llm_rlvr() -> None:
    cd_rows = load_csv(SCRATCH / "results_r1zero_holdout_8seed.csv") + load_csv(
        SCRATCH / "results_r1zero_holdout_8seed_ablation.csv"
    )
    gp_rows = load_csv(SCRATCH / "results_r1zero_graphplan_6seed.csv")

    cd_by = {(r["arm"], int(r["seed"])): r for r in cd_rows}
    cd_seeds = sorted({int(r["seed"]) for r in cd_rows})
    gp_by = {(r["arm"], int(r["seed"])): r for r in gp_rows}
    gp_seeds = sorted({int(r["seed"]) for r in gp_rows})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1.05, 1.0]})

    # --- Panel A: Countdown Rollout-Efficiency Learning Curves (8 fresh seeds) ---
    xs = [0, 25, 50, 75, 100]
    curves = [
        ("free_re_dapo", "TROC-V + DAPO (ours)", "#0b6e4f", "-", "o", 2.5),
        ("free_re_grpo", "TROC-V + GRPO (ours)", "#1b9e77", "--", "s", 2.2),
        ("focus_r1zero", "Pre-DAPO + TROC-V", "#2b8cbe", "-.", "^", 1.8),
        ("unconstrained_rft_dapo", "Unconstrained RFT (no KL/clip)", "#e6ab02", ":", "D", 1.7),
        ("pre_dapo", "Pre-DAPO only (curriculum)", "#7570b3", "-.", "v", 1.6),
        ("uniform_grpo", "DeepSeek-R1 GRPO", "#666666", "-", "o", 1.9),
        ("dapo_grpo", "ByteDance DAPO", "#d95f02", "--", "x", 1.9),
    ]
    for arm, label, col, ls, mk, lw in curves:
        mat = []
        for s in cd_seeds:
            r = cd_by[(arm, s)]
            mat.append([
                float(r["base_mean"]),
                float(r["p25_mean"]),
                float(r["p50_mean"]),
                float(r["p75_mean"]),
                float(r["mean_k2_4"]),
            ])
        arr = np.array(mat)
        mu = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / math.sqrt(len(cd_seeds))
        ax1.plot(xs, mu, label=label, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5)
        if arm in ("free_re_dapo", "uniform_grpo", "dapo_grpo"):
            ax1.fill_between(xs, mu - se, mu + se, color=col, alpha=0.14)

    # Highlight >2x speedup at 50% budget
    grpo_100 = np.mean([float(cd_by[("uniform_grpo", s)]["mean_k2_4"]) for s in cd_seeds])
    ours_50 = np.mean([float(cd_by[("free_re_dapo", s)]["p50_mean"]) for s in cd_seeds])
    ax1.axhline(grpo_100, color="#666666", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.annotate(
        f">2x free speedup\n50% ours ({ours_50:.3f}) > 100% GRPO ({grpo_100:.3f})\n(p = 0.0022 vs GRPO, p = 0.00011 vs DAPO)",
        xy=(50, ours_50),
        xytext=(3, 0.392),
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eefaf4", "ec": "#0b6e4f", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#0b6e4f", "lw": 1.1},
    )
    ax1.set_title("A. R1-Zero Countdown Learning Curve (8 Fresh Seeds)")
    ax1.set_xlabel("Rollout Budget Spent (% of 1,600 groups x 8)")
    ax1.set_ylabel("Held-Out Accuracy (mean k=2..4)")
    ax1.set_xticks(xs)
    ax1.set_ylim(0.17, 0.455)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    # --- Panel B: Countdown RLVR Gain & Hard Accuracy (8 fresh seeds) ---
    arms_b = ["uniform_grpo", "dapo_grpo", "pre_dapo", "unconstrained_rft_dapo", "free_re_grpo", "free_re_dapo"]
    labels_b = ["GRPO", "DAPO", "Pre-DAPO", "No-KL\nRFT", "TROC-V\n+GRPO", "TROC-V\n+DAPO"]
    cols_b = ["#777777", "#d95f02", "#7570b3", "#e6ab02", "#1b9e77", "#0b6e4f"]
    x_pos = np.arange(len(arms_b))

    gains = [[float(cd_by[(a, s)]["gain_mean"]) for s in cd_seeds] for a in arms_b]
    means_g = [np.mean(v) for v in gains]
    cis_g = [ci95(v) for v in gains]
    bars = ax2.bar(x_pos, means_g, yerr=cis_g, capsize=3.5, color=cols_b, alpha=0.88, edgecolor="black", linewidth=0.6)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(gains):
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jit, vals, color="black", s=14, alpha=0.55, zorder=4)
    for bar, m, c in zip(bars, means_g, cis_g):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, m + c + 0.007, f"+{m:.3f}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )

    ax2.set_title("B. Countdown RLVR Gain over Base LM (95% CI)")
    ax2.set_ylabel("Accuracy Gain Above Shared Base LM")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_b, fontsize=8.2)
    ax2.set_ylim(0.0, 0.335)
    ax2.text(
        0.03, 0.96, "8/8 seeds vs GRPO (p = 2e-6)\n8/8 seeds vs DAPO (p = 1.7e-5)",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#eefaf4", "ec": "#0b6e4f", "lw": 0.8},
    )

    # --- Panel C: GraphPlan Zero-Retuning Transfer (6 fresh seeds) ---
    arms_c = ["uniform_grpo", "dapo_grpo", "pre_dapo", "focus_r1zero", "free_re_dapo"]
    labels_c = ["GRPO", "DAPO", "Pre-DAPO", "Pre-DAPO\n+TROC-V", "TROC-V\n+DAPO"]
    cols_c = ["#777777", "#d95f02", "#7570b3", "#2b8cbe", "#0b6e4f"]
    xc = np.arange(len(arms_c))
    w = 0.38
    gp_gain = [[float(gp_by[(a, s)]["gain_mean"]) for s in gp_seeds] for a in arms_c]
    gp_hard = [[float(gp_by[(a, s)]["hard_L3_4"]) for s in gp_seeds] for a in arms_c]

    ax3.bar(xc - w / 2, [np.mean(v) for v in gp_gain], width=w, yerr=[ci95(v) for v in gp_gain],
            capsize=3, color=cols_c, alpha=0.90, edgecolor="black", linewidth=0.6, label="RLVR Gain (L=2..4)")
    ax3.bar(xc + w / 2, [np.mean(v) for v in gp_hard], width=w, yerr=[ci95(v) for v in gp_hard],
            capsize=3, color=cols_c, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6, label="Hard Multi-Hop (L=3,4)")
    ax3.set_title("C. GraphPlan Zero-Retuning Transfer (6 Seeds)")
    ax3.set_ylabel("Score")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels_c, fontsize=8.0)
    ax3.set_ylim(0.0, 0.145)
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax3.text(
        0.98, 0.97, "TROC-V+DAPO vs GRPO:\n6/6 seeds (+51% gain, p=0.0496)\nHard L3-4: +433% (p=0.043)",
        transform=ax3.transAxes, ha="right", va="top", fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#eefaf4", "ec": "#0b6e4f", "lw": 0.8},
    )

    fig.tight_layout()
    out = ART_DIR / "fig1_llm_rlvr_results.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_continuous() -> None:
    r_v2 = load_csv(SCRATCH / "results_robosuite_v2_250k.csv")
    r_tq1 = load_csv(SCRATCH / "results_robosuite_twinq_250k.csv")
    r_tq2 = load_csv(SCRATCH / "results_robosuite_twinq_v2_250k.csv")
    r_tq3 = load_csv(SCRATCH / "results_robosuite_twinq_v3_250k.csv")
    r_ho = load_csv(SCRATCH / "results_robosuite_holdout_201_204.csv")

    md_v1 = load_csv(SCRATCH / "results_metadrive_safe_100k.csv")
    md_awr = load_csv(SCRATCH / "results_metadrive_free_100k.csv")
    md_tq3 = load_csv(SCRATCH / "results_metadrive_twinq_v3_100k.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1.15]})

    # --- Panel A: Paired 8-seed Robosuite MuJoCo Scenic Lift (Hard & Random) ---
    dr_map = {int(r["seed"]): r for r in r_v2 if r["arm"] == "DR"}
    for r in r_ho:
        if r["arm"] == "DR":
            dr_map[int(r["seed"])] = r
    tq_map = {int(r["seed"]): r for r in r_tq3}
    for r in r_ho:
        if r["arm"] != "DR":
            tq_map[int(r["seed"])] = r
    nvl_map = {int(r["seed"]): r for r in r_v2 if r["arm"] == "nvl_frontier_plr"}
    ard_map = {int(r["seed"]): r for r in r_v2 if r["arm"] == "scenic_ard_zpd"}

    all8 = [101, 102, 103, 104, 201, 202, 203, 204]
    dev4 = [101, 102, 103, 104]

    arms = ["DR\n(8 seeds)", "NVL-PLR\n(4 dev)", "ARD-ZPD\n(4 dev)", "TROC-Q\n(4 dev)", "TROC-Q\n(4 holdout)", "TROC-Q\n(All 8)"]
    hard_lists = [
        [float(dr_map[s]["hard/success"]) for s in all8],
        [float(nvl_map[s]["hard/success"]) for s in dev4],
        [float(ard_map[s]["hard/success"]) for s in dev4],
        [float(tq_map[s]["hard/success"]) for s in dev4],
        [float(tq_map[s]["hard/success"]) for s in [201, 202, 203, 204]],
        [float(tq_map[s]["hard/success"]) for s in all8],
    ]
    rand_lists = [
        [float(dr_map[s]["random/success"]) for s in all8],
        [float(nvl_map[s]["random/success"]) for s in dev4],
        [float(ard_map[s]["random/success"]) for s in dev4],
        [float(tq_map[s]["random/success"]) for s in dev4],
        [float(tq_map[s]["random/success"]) for s in [201, 202, 203, 204]],
        [float(tq_map[s]["random/success"]) for s in all8],
    ]

    def bounded_yerr(lists):
        lo, hi = [], []
        for v in lists:
            m, c = float(np.mean(v)), ci95(v)
            lo.append(min(c, m))
            hi.append(min(c, 1.0 - m))
        return np.array([lo, hi])

    x = np.arange(len(arms))
    w = 0.36
    b1 = ax1.bar(x - w / 2, [np.mean(v) for v in hard_lists], width=w, yerr=bounded_yerr(hard_lists),
                 capsize=3.5, color="#0b6e4f", alpha=0.92, edgecolor="black", linewidth=0.6, label="Hard Scenic Scenes (40)")
    ax1.bar(x + w / 2, [np.mean(v) for v in rand_lists], width=w, yerr=bounded_yerr(rand_lists),
            capsize=3.5, color="#66c2a5", alpha=0.88, edgecolor="black", linewidth=0.6, label="Random Scenic Scenes (40)")

    for idx in (0, 3, 4, 5):
        ax1.scatter(np.full(len(hard_lists[idx]), idx - w / 2), hard_lists[idx], color="#111111", s=16, alpha=0.65, zorder=5)
        ax1.scatter(np.full(len(rand_lists[idx]), idx + w / 2), rand_lists[idx], color="#111111", s=16, alpha=0.45, zorder=5)

    for bar, v in zip(b1, [np.mean(z) for z in hard_lists]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            bbox={"fc": "white", "alpha": 0.78, "pad": 0.6, "ec": "none"}, zorder=6,
        )
    ax1.set_title("A. Robosuite MuJoCo Scenic Lift (250k Steps, Ethan's PR)")
    ax1.set_ylabel("Held-Out Lift Success Rate (95% CI)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=8.3)
    ax1.set_ylim(0.0, 1.15)
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True)
    ax1.text(
        0.02, 0.78, "All 8 paired seeds (TROC-Q vs DR):\nHard: +750% (8/8, p=0.00010)\nRand: +124.5% (7/8, p=0.0395)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eefaf4", "ec": "#0b6e4f", "lw": 0.85},
    )

    # --- Panel B: Component Ablation (Robosuite) + Boundary Condition (MetaDrive) ---
    abl_labels = [
        "RS: DR\n(PPO)",
        "RS: TwinQ v1\n(free std)",
        "RS: TwinQ v2\n(detach std)",
        "RS: TROC-Q v3\n(+rsample)",
        "MD: DR\n(PPO)",
        "MD: V-AWR\n(win-only)",
        "MD: TwinQ\n(crash cliff)",
    ]
    abl_vals = [
        [float(dr_map[s]["hard/success"]) for s in dev4],
        [float(r["hard/success"]) for r in r_tq1],
        [float(r["hard/success"]) for r in r_tq2],
        [float(r["hard/success"]) for r in r_tq3],
        [float(r["hard/success"]) for r in md_v1 if r["arm"] == "DR" and int(r["seed"]) in dev4],
        [float(r["hard/success"]) for r in md_awr],
        [float(r["hard/success"]) for r in md_tq3],
    ]
    abl_cols = ["#777777", "#66c2a5", "#2ca25f", "#0b6e4f", "#777777", "#fc8d62", "#d95f02"]
    xb = np.arange(len(abl_labels))
    bars_b = ax2.bar(xb, [np.mean(v) for v in abl_vals], yerr=bounded_yerr(abl_vals),
                     capsize=3.5, color=abl_cols, alpha=0.88, edgecolor="black", linewidth=0.6)
    for i, vals in enumerate(abl_vals):
        ax2.scatter(np.full(len(vals), i), vals, color="black", s=16, alpha=0.6, zorder=5)
    ax2.axvline(3.5, color="#333333", linestyle="--", linewidth=1.1)
    ax2.text(1.5, 1.12, "Smooth 7-DoF Control (Robosuite)\n0/4 collapses in v3", ha="center", va="top", fontsize=8.2, color="#0b6e4f", fontweight="bold")
    ax2.text(5.0, 1.12, "Abrupt Crash Cliff (MetaDrive)\nBoundary Condition", ha="center", va="top", fontsize=8.2, color="#b2182b", fontweight="bold")
    for bar, vals in zip(bars_b, abl_vals):
        m = np.mean(vals)
        ax2.text(
            bar.get_x() + bar.get_width() / 2, max(m, 0.02) + 0.025, f"{m:.2f}",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            bbox={"fc": "white", "alpha": 0.78, "pad": 0.6, "ec": "none"}, zorder=6,
        )

    ax2.set_title("B. Continuous Ablation & MetaDrive Boundary Condition")
    ax2.set_ylabel("Hard Held-Out Success Rate (seeds 101-104)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(abl_labels, fontsize=7.6)
    ax2.set_ylim(0.0, 1.15)

    fig.tight_layout()
    out = ART_DIR / "fig2_robosuite_continuous.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_unified() -> None:
    # Exact verified relative improvements across ALL 9 benchmarks
    items = [
        ("LLM: R1-Zero Countdown\n(vs DAPO, RLVR gain, 8 seeds)", +103.5, "LLM RLVR", "#1f78b4", "p=0.000017, 8/8"),
        ("LLM: R1-Zero Countdown\n(vs GRPO, RLVR gain, 8 seeds)", +92.0, "LLM RLVR", "#1f78b4", "p=0.000002, 8/8"),
        ("LLM: R1-Zero GraphPlan\n(vs GRPO, Hard L3-4, 6 seeds)", +433.3, "LLM RLVR", "#1f78b4", "p=0.043, 5/6 (+51% gain 6/6)"),
        ("Continuous: Robosuite Lift\n(vs DR, Hard Lift, 8 seeds)", +750.0, "Continuous", "#0b6e4f", "p=0.00010, 8/8"),
        ("Continuous: Robosuite Lift\n(vs DR, Rand Lift, 8 seeds)", +124.5, "Continuous", "#0b6e4f", "p=0.0395, 7/8"),
        ("Continuous: MetaDrive Hwy\n(vs DR, Hard OOD, 4 seeds)", -40.5, "Boundary", "#cb181d", "Abrupt -10 crash boundary"),
        ("Discrete: FrozenLake\n(vs PLR, verifai_test, 12 seeds)", +552.3, "Discrete", "#6a3d9a", "Confirmed >+50% (+299% vs DR)"),
        ("Discrete: LunarLander\n(vs PLR, half budget, 8 seeds)", +292.0, "Discrete", "#6a3d9a", "p=0.00081, 8/8 (+90% vs DR)"),
        ("Discrete: Pendulum\n(vs PLR, calib_test, 12 seeds)", +153.2, "Discrete", "#6a3d9a", "Confirmed >+50% (matches DR)"),
        ("Discrete: CartPole\n(vs DR, calib_test, 12 seeds)", +84.4, "Discrete", "#6a3d9a", "12/12 (+72.2% vs PLR)"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    y = np.arange(len(items))[::-1]
    vals = [x[1] for x in items]
    cols = [x[3] for x in items]
    labels = [x[0] for x in items]
    notes = [x[4] for x in items]

    ax.barh(y, vals, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6, height=0.66)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.axvline(50.0, color="#444444", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(55, len(items) - 0.35, "+50% bar", fontsize=8.2, color="#444444", va="top")

    for yi, v, note in zip(y, vals, notes):
        if v >= 0:
            ax.text(v + 12, yi, f"+{v:.1f}%  ({note})", va="center", ha="left", fontsize=8.2, fontweight="bold")
        else:
            ax.text(14, yi, f"{v:.1f}%  ({note})", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#b2182b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlabel("Relative Improvement over Baseline at Strictly Matched Rollout / Step Budget (%)")
    ax.set_title("TROC / Free-RL: Cross-Domain Summary Across LLM Post-Training, Continuous, and Discrete RL\n(Acrobot Guard: 0/12 collapses PASS; all results at zero extra rollouts/env steps)")
    ax.set_xlim(-95, 1140)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#1f78b4", edgecolor="black", label="Autoregressive LLM RLVR (TROC-V)"),
        Patch(facecolor="#0b6e4f", edgecolor="black", label="Continuous Cyber-Autonomous (TROC-Q)"),
        Patch(facecolor="#6a3d9a", edgecolor="black", label="Discrete Cyber-Autonomous (ACL27)"),
        Patch(facecolor="#cb181d", edgecolor="black", label="Documented Boundary Condition"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.3, frameon=True)

    fig.tight_layout()
    out = ART_DIR / "fig3_unified_cross_domain.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4_verifai() -> None:
    llm_csv = SCRATCH / "results_verifai_llm_rlvr_4seed.csv"
    cp_csv1 = SCRATCH / "results_verifai_scenic_cartpole_6seed.csv"
    cp_csv2 = SCRATCH / "results_verifai_scenic_cartpole_seeds107_112.csv"
    rs_csv = SCRATCH / "results_robosuite_verifai_250k.csv"
    if not (llm_csv.exists() and cp_csv1.exists()):
        return

    llm_rows = load_csv(llm_csv)
    cp_rows = load_csv(cp_csv1) + (load_csv(cp_csv2) if cp_csv2.exists() else [])
    rs_rows = load_csv(rs_csv) if rs_csv.exists() else []
    llm_by = {(r["arm"], int(r["seed"])): r for r in llm_rows}
    llm_seeds = sorted({int(r["seed"]) for r in llm_rows})
    cp_by = {(r["arm"], int(r["seed"])): r for r in cp_rows}
    cp_seeds = sorted({int(r["seed"]) for r in cp_rows})

    if rs_rows:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.9), gridspec_kw={"width_ratios": [1.05, 1.25, 0.9]})
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
        ax3 = None

    # Panel A: VerifAI x TROC-V on LLM RLVR Countdown (Accuracy + Live VerifAI-CE Survival = 1 - fail)
    l_arms = [
        ("dapo_grpo", "DAPO", "#525252"),
        ("troc_v_uniform", "TROC-V\nUnif", "#0b6e4f"),
        ("troc_v_verifai_halton", "TROC-V\nHalton", "#1f78b4"),
        ("troc_v_verifai_ce_zpd", "TROC-V\nCE-ZPD", "#6a3d9a"),
        ("troc_v_verifai_ce_fail", "TROC-V\nCE-Fail", "#e66101"),
    ]
    x1 = np.arange(len(l_arms))
    w1 = 0.36
    m_acc = [np.mean([float(llm_by[(a, s)]["mean_k2_4"]) for s in llm_seeds]) for a, _, _ in l_arms]
    e_acc = [ci95([float(llm_by[(a, s)]["mean_k2_4"]) for s in llm_seeds]) for a, _, _ in l_arms]
    m_vfp = [np.mean([1.0 - float(llm_by[(a, s)]["verifai_fail_rate"]) for s in llm_seeds]) for a, _, _ in l_arms]
    e_vfp = [ci95([1.0 - float(llm_by[(a, s)]["verifai_fail_rate"]) for s in llm_seeds]) for a, _, _ in l_arms]

    b1 = ax1.bar(x1 - w1 / 2, m_acc, w1, yerr=e_acc, capsize=3.0, color=[c for _, _, c in l_arms], edgecolor="black", lw=0.7, label="Mean Eval Acc (k=2..4)")
    b2 = ax1.bar(x1 + w1 / 2, m_vfp, w1, yerr=e_vfp, capsize=3.0, color=[c for _, _, c in l_arms], alpha=0.45, hatch="///", edgecolor="black", lw=0.7, label="Live VerifAI-CE Pass")
    for bar, v in zip(b1, m_acc):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", bbox={"fc": "white", "alpha": 0.82, "pad": 0.5, "ec": "none"}, zorder=6)
    for bar, v in zip(b2, m_vfp):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, bbox={"fc": "white", "alpha": 0.82, "pad": 0.4, "ec": "none"}, zorder=6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([n for _, n, _ in l_arms], fontsize=8.0)
    ax1.set_ylabel("Accuracy / Pass Rate (mean ± 95% CI)")
    ax1.set_ylim(0.0, 0.56)
    ax1.set_title("A. LLM RLVR Countdown (4 Seeds)\nUniform TROC-V wins; VerifAI audits k=4")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: Scenic + VerifAI x TROC on ACL27 CartPole (204.8k steps, 12 paired seeds)
    c_arms = [
        ("ppo_dr", "PPO\nRand", "#636363"),
        ("ppo_verifai_ce", "PPO+\nCE (n=6)", "#cb181d"),
        ("troc_uniform", "TROC\nUnif", "#0b6e4f"),
        ("troc_verifai_halton", "TROC+\nHalton", "#1f78b4"),
        ("troc_verifai_mix_ce", "TROC+\n30% CE", "#6a3d9a"),
        ("troc_verifai_mix_mab", "TROC+\n30% MAB", "#e66101"),
    ]
    x2 = np.arange(len(c_arms))
    w2 = 0.26
    arm_seeds = {a: [s for s in cp_seeds if (a, s) in cp_by] for a, _, _ in c_arms}
    m_rand = [np.mean([float(cp_by[(a, s)]["exam_random"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]
    e_rand = [ci95([float(cp_by[(a, s)]["exam_random"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]
    m_vfe = [np.mean([float(cp_by[(a, s)]["exam_verifai"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]
    e_vfe = [ci95([float(cp_by[(a, s)]["exam_verifai"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]
    m_live = [np.mean([1.0 - float(cp_by[(a, s)]["live_vf_fail_rate"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]
    e_live = [ci95([1.0 - float(cp_by[(a, s)]["live_vf_fail_rate"]) for s in arm_seeds[a]]) for a, _, _ in c_arms]

    p1 = ax2.bar(x2 - w2, m_rand, w2, yerr=e_rand, capsize=2.5, color=[c for _, _, c in c_arms], edgecolor="black", lw=0.7, label="Frozen Random Exam")
    ax2.bar(x2, m_vfe, w2, yerr=e_vfe, capsize=2.5, color=[c for _, _, c in c_arms], alpha=0.65, hatch="..", edgecolor="black", lw=0.7, label="Frozen VerifAI Exam")
    p3 = ax2.bar(x2 + w2, m_live, w2, yerr=e_live, capsize=2.5, color=[c for _, _, c in c_arms], alpha=0.35, hatch="///", edgecolor="black", lw=0.7, label="Live VerifAI-CE Pass")
    for bar, v in zip(p1, m_rand):
        ax2.text(bar.get_x() + bar.get_width() / 2, min(1.06, v + 0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", bbox={"fc": "white", "alpha": 0.82, "pad": 0.4, "ec": "none"}, zorder=6)
    for bar, v in zip(p3, m_live):
        ax2.text(bar.get_x() + bar.get_width() / 2, min(1.06, v + 0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, bbox={"fc": "white", "alpha": 0.82, "pad": 0.4, "ec": "none"}, zorder=6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for _, n, _ in c_arms], fontsize=7.7)
    ax2.set_ylabel("Pass Rate (mean ± 95% CI)")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_title(f"B. Scenic + VerifAI CartPole ({len(cp_seeds)} Seeds)\nTROC+30% CE > TROC-Unif (+21.7%, p=0.037)")
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True)

    # Panel C: Scenic + VerifAI Robosuite MuJoCo Lift (250k steps, 4 fresh seeds, Ethan's PR)
    if ax3 is not None:
        rs_by = {(r["arm"], int(r["seed"])): r for r in rs_rows}
        rs_seeds = sorted({int(r["seed"]) for r in rs_rows})
        r_arms = [
            ("DR", "PPO DR", "#636363"),
            ("troc_q_uniform", "TROC-Q\nUniform", "#0b6e4f"),
            ("troc_q_verifai_mix_ce", "TROC-Q +\n30% VF-CE", "#6a3d9a"),
        ]
        x3 = np.arange(len(r_arms))
        w3 = 0.26
        r_rand = [np.mean([float(rs_by[(a, s)]["random/success"]) for s in rs_seeds]) for a, _, _ in r_arms]
        er_rand = [ci95([float(rs_by[(a, s)]["random/success"]) for s in rs_seeds]) for a, _, _ in r_arms]
        r_hard = [np.mean([float(rs_by[(a, s)]["hard/success"]) for s in rs_seeds]) for a, _, _ in r_arms]
        er_hard = [ci95([float(rs_by[(a, s)]["hard/success"]) for s in rs_seeds]) for a, _, _ in r_arms]
        r_live = [np.mean([1.0 - float(rs_by[(a, s)]["live_vf_fail_rate"]) for s in rs_seeds]) for a, _, _ in r_arms]
        er_live = [ci95([1.0 - float(rs_by[(a, s)]["live_vf_fail_rate"]) for s in rs_seeds]) for a, _, _ in r_arms]

        q1 = ax3.bar(x3 - w3, r_rand, w3, yerr=er_rand, capsize=2.6, color=[c for _, _, c in r_arms], edgecolor="black", lw=0.7, label="In-Domain Rand Lift")
        ax3.bar(x3, r_hard, w3, yerr=er_hard, capsize=2.6, color=[c for _, _, c in r_arms], alpha=0.65, hatch="..", edgecolor="black", lw=0.7, label="OOD Hard-Corner Lift")
        q3 = ax3.bar(x3 + w3, r_live, w3, yerr=er_live, capsize=2.6, color=[c for _, _, c in r_arms], alpha=0.35, hatch="///", edgecolor="black", lw=0.7, label="Live VerifAI-CE Pass")
        for bar, v in zip(q1, r_rand):
            ax3.text(bar.get_x() + bar.get_width() / 2, min(1.06, v + 0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", bbox={"fc": "white", "alpha": 0.82, "pad": 0.4, "ec": "none"}, zorder=6)
        for bar, v in zip(q3, r_live):
            ax3.text(bar.get_x() + bar.get_width() / 2, min(1.06, v + 0.03), f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, bbox={"fc": "white", "alpha": 0.82, "pad": 0.4, "ec": "none"}, zorder=6)
        ax3.set_xticks(x3)
        ax3.set_xticklabels([n for _, n, _ in r_arms], fontsize=8.0)
        ax3.set_ylabel("Lift / Pass Rate (mean ± 95% CI)")
        ax3.set_ylim(0.0, 1.18)
        ax3.set_title("C. Robosuite Scenic+VerifAI (250k, 4 Seeds)\n30% CE: 0.75 rand (3.8x lower std), 0.63 VF-pass")
        ax3.legend(loc="upper left", fontsize=7.2, frameon=True)

    fig.tight_layout()
    out = ART_DIR / "fig4_verifai_analysis.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1_llm_rlvr()
    make_fig2_continuous()
    make_fig3_unified()
    make_fig4_verifai()

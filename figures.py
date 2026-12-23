"""Publication figures.

Each figure carries one message:
    fig1  the six targets barely share compounds -- except PI3Kalpha/mTOR --
          and the split protocol decides how novel the test chemistry is
    fig2  reported accuracy is governed by the split protocol, not the learner
    fig3  conformal intervals are valid inside the applicability domain and
          lose validity outside it
    fig4  removing the domain constraint buys predicted potency with
          uncertainty rather than with real, defensible gain; panels c-d show
          mean +/- sd over five independent optimizer seeds
    fig5  known clinical dual inhibitors, never seen in training, are
          recovered at the top of the predicted dual-activity ranking
    figS1 accuracy-parsimony Pareto front of descriptor subsets
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAB = Path("results/tables")
PROC = Path("data/processed")
FIG = Path("results/figures")
SPLIT_ORDER = ["random", "scaffold", "cluster", "temporal"]
SPLIT_LABEL = {"random": "random", "scaffold": "scaffold",
               "cluster": "cluster", "temporal": "temporal"}
GENES = ["CDK4", "ERBB2", "ESR1", "MTOR", "PARP1", "PIK3CA"]


# Publication rcParams, written out explicitly so the repository reproduces the
# figures without any session-specific helper being present.
RC = {
    "font.size": 8.0, "axes.labelsize": 8.0, "axes.titlesize": 8.0,
    "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "legend.fontsize": 7.0,
    "axes.titlelocation": "left", "axes.linewidth": 0.6, "patch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.2, "xtick.major.size": 3.0, "xtick.major.width": 0.6,
    "ytick.major.size": 3.0, "ytick.major.width": 0.6,
    "figure.dpi": 200.0, "savefig.dpi": 300.0, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed fonts as TrueType for journals
}


def _style():
    """Apply the figure style. Self-contained: no external helper required."""
    mpl.rcParams.update(RC)


def _split_colors():
    cmap = plt.get_cmap("viridis")
    return {s: cmap(v) for s, v in zip(SPLIT_ORDER, [0.85, 0.60, 0.35, 0.05])}


# --------------------------------------------------------------------------
def fig1_data(outfile: Path) -> plt.Figure:
    attr = pd.read_csv(PROC / "attrition_log.csv")
    ovl = pd.read_csv(PROC / "target_overlap.csv", index_col=0)
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    cols = _split_colors()

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.32)

    # (a) curation attrition
    ax = fig.add_subplot(gs[0, 0])
    keep = attr[attr["n_records"] > 0].reset_index(drop=True)
    y = np.arange(len(keep))[::-1]
    ax.barh(y, keep["n_records"], color="#4C72B0", height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace(" records", "").replace("compound-target ", "")
                        for s in keep["stage"]], fontsize=5.6)
    ax.set_xlabel("surviving records")
    ax.set_title("a  36,276 raw records $\\rightarrow$ 20,319 compound-target pairs",
                 loc="left")
    ax.annotate(f"{keep['n_records'].iloc[0]:,}", (keep["n_records"].iloc[0], y[0]),
                xytext=(3, 0), textcoords="offset points", va="center", fontsize=6)
    ax.annotate(f"{keep['n_records'].iloc[-1]:,}", (keep["n_records"].iloc[-1], y[-1]),
                xytext=(3, 0), textcoords="offset points", va="center", fontsize=6)
    ax.margins(x=0.18)

    # (b) co-measurement matrix
    ax = fig.add_subplot(gs[0, 1])
    M = ovl.loc[GENES, GENES].values.astype(float)
    off = M.copy()
    np.fill_diagonal(off, np.nan)
    im = ax.imshow(off, cmap="magma_r", vmin=0, vmax=np.nanmax(off))
    ax.set_xticks(range(6)); ax.set_xticklabels(GENES, rotation=45, ha="right")
    ax.set_yticks(range(6)); ax.set_yticklabels(GENES)
    for i in range(6):
        for j in range(6):
            if i == j:
                ax.text(j, i, f"{int(M[i, i]):,}", ha="center", va="center",
                        fontsize=5.4, color="#555555")
            else:
                v = int(M[i, j])
                ax.text(j, i, f"{v:,}" if v else "0", ha="center", va="center",
                        fontsize=5.4,
                        color="white" if v > np.nanmax(off) * 0.55 else "#222222")
    ax.set_title("b  compounds measured on both targets\n(diagonal: total per target)",
                 loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("shared compounds", fontsize=6)

    # (c) similarity of test compounds to training set
    ax = fig.add_subplot(gs[1, 0])
    for s in SPLIT_ORDER:
        v = sp.loc[sp[f"split_{s}"] == "test", f"sim_to_train_{s}"].dropna()
        ax.hist(v, bins=40, histtype="step", lw=1.4, density=True,
                color=cols[s], label=f"{SPLIT_LABEL[s]} (median {v.median():.2f})")
    ax.set_xlabel("Tanimoto similarity of test compound to nearest training compound")
    ax.set_ylabel("density")
    ax.set_title("c  split protocol sets test-set novelty", loc="left")
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")
    ax.margins(0.04)

    # (d) activity distributions
    ax = fig.add_subplot(gs[1, 1])
    data = [mat[g].dropna().values for g in GENES]
    parts = ax.violinplot(data, showextrema=False, widths=0.85)
    for b in parts["bodies"]:
        b.set_facecolor("#4C72B0"); b.set_alpha(0.55); b.set_edgecolor("#2A4A7B")
    for i, d in enumerate(data, start=1):
        ax.plot([i - 0.22, i + 0.22], [np.median(d)] * 2, color="#B03A2E", lw=1.4)
        ax.annotate(f"n={len(d):,}", (i, np.max(d)), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=5.4)
    ax.set_xticks(range(1, 7)); ax.set_xticklabels(GENES, rotation=45, ha="right")
    ax.set_ylabel("pIC$_{50}$")
    ax.set_title("d  curated activity distributions", loc="left")
    ax.margins(y=0.10)

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def fig2_optimism(outfile: Path) -> plt.Figure:
    perf = pd.read_csv(TAB / "performance.csv")
    te = perf[perf["partition"] == "test"]
    cols = _split_colors()
    learners = ["lightgbm", "xgboost", "multitask", "mt_no_trunk"]
    lname = {"lightgbm": "LightGBM\n(single-task)", "xgboost": "XGBoost\n(single-task)",
             "multitask": "multi-task net\n(shared trunk)",
             "mt_no_trunk": "multi-task net\n(no shared trunk)"}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                             gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})

    # (a) per-target R2 by split, primary learner
    ax = axes[0]
    x = np.arange(len(GENES))
    w = 0.2
    for k, s in enumerate(SPLIT_ORDER):
        m = (te["split"] == s) & (te["learner"] == "lightgbm")
        v = [te.loc[m & (te["target"] == g), "r2"].mean() for g in GENES]
        ax.bar(x + (k - 1.5) * w, v, width=w, color=cols[s], label=SPLIT_LABEL[s],
               edgecolor="none")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(GENES, rotation=45, ha="right")
    ax.set_ylabel("test $R^2$")
    ax.set_title("a  LightGBM accuracy by split protocol", loc="left")
    ax.legend(frameon=False, fontsize=6, ncols=2, loc="upper left")
    ax.margins(y=0.12)
    ax.text(0.985, 0.03, "higher = better", transform=ax.transAxes, ha="right",
            fontsize=5.6, color="#666666")

    # (b) mean R2 across targets, all learners
    ax = axes[1]
    for lr in learners:
        v = [te.loc[(te["split"] == s) & (te["learner"] == lr), "r2"].mean()
             for s in SPLIT_ORDER]
        lw = 2.0 if lr == "lightgbm" else 1.1
        alpha = 1.0 if lr in ("lightgbm", "multitask") else 0.65
        colr = {"lightgbm": "#B03A2E", "xgboost": "#7F7F7F",
                "multitask": "#2A6FB0", "mt_no_trunk": "#9AA5B1"}[lr]
        ax.plot(range(4), v, marker="o", ms=3.6, lw=lw, color=colr, alpha=alpha,
                label=lname[lr].replace("\n", " "))
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER], rotation=20, ha="right")
    ax.set_ylabel("mean test $R^2$ over six targets")
    ax.set_title("b  the protocol, not the learner, decides", loc="left")
    ax.legend(frameon=False, fontsize=5.8, loc="lower left")
    ax.margins(0.06)

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def fig3_uncertainty(outfile: Path) -> plt.Figure:
    conf = pd.read_csv(TAB / "conformal.csv")
    c = conf[conf["learner"] == "lightgbm"].copy()
    cols = _split_colors()

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.34})

    LEVELS = sorted(c["alpha"].unique(), reverse=True)   # 0.2 then 0.1
    OFF = {a: (k - (len(LEVELS) - 1) / 2) * 0.22 for k, a in enumerate(LEVELS)}
    MK = {0.2: "o", 0.1: "^"}

    # (a) empirical coverage vs nominal, at each nominal level
    ax = axes[0]
    for s in SPLIT_ORDER:
        for a in LEVELS:
            v = c[(c["split"] == s) & (c["alpha"] == a)]
            x = SPLIT_ORDER.index(s) + OFF[a]
            ax.scatter([x] * len(v), v["coverage"], s=14, color=cols[s], zorder=3,
                       marker=MK[a], edgecolor="white", lw=0.4)
            ax.plot([x - 0.09, x + 0.09], [v["coverage"].median()] * 2,
                    color="#333333", lw=1.2, zorder=4)
    for a, style in ((0.2, "--"), (0.1, ":")):
        ax.axhline(1 - a, color="#B03A2E", ls=style, lw=1.0)
        ax.annotate(f"nominal {1 - a:.0%}", (3.42, 1 - a), xytext=(0, 3),
                    textcoords="offset points", ha="right", color="#B03A2E", fontsize=5.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER], rotation=20, ha="right")
    ax.set_ylabel("empirical coverage")
    ax.set_title("a  validity holds under\nexchangeability, decays without it", loc="left")
    handles = [plt.Line2D([], [], marker=MK[a], ls="", ms=4, color="#555555",
                          label=f"{1 - a:.0%} intervals") for a in LEVELS]
    ax.legend(handles=handles, frameon=False, fontsize=5.4, loc="lower left")
    ax.margins(0.06)

    # (b) interval width at each nominal level
    ax = axes[1]
    for s in SPLIT_ORDER:
        for a in LEVELS:
            v = c[(c["split"] == s) & (c["alpha"] == a)]
            x = SPLIT_ORDER.index(s) + OFF[a]
            ax.scatter([x] * len(v), v["median_width"], s=14, color=cols[s], zorder=3,
                       marker=MK[a], edgecolor="white", lw=0.4)
            ax.plot([x - 0.09, x + 0.09], [v["median_width"].median()] * 2,
                    color="#333333", lw=1.2, zorder=4)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER], rotation=20, ha="right")
    ax.set_ylabel("median interval width (log units)")
    ax.set_title("b  intervals widen as the\ntest chemistry gets more novel", loc="left")
    ax.legend(handles=handles, frameon=False, fontsize=5.4, loc="upper left")
    ax.margins(0.06)

    # (c) error inside vs outside the AD (RMSE does not depend on the level)
    ax = axes[2]
    sub = c[c["split"].isin(["scaffold", "cluster"]) & (c["alpha"] == 0.2)]
    ax.scatter(sub["rmse_in_ad"], sub["rmse_out_ad"], s=20, zorder=3,
               c=[cols[s] for s in sub["split"]], edgecolor="white", lw=0.4)
    lim = [0.4, 1.35]
    ax.plot(lim, lim, color="#666666", lw=0.9, ls=":")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("RMSE inside domain")
    ax.set_ylabel("RMSE outside domain")
    ax.annotate("all points above the diagonal:\nerror is larger outside the domain",
                (0.46, 1.28), fontsize=5.8, color="#333333", va="top")
    ax.set_title("c  the domain criterion separates\nreliable from unreliable predictions",
                 loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=cols[s],
                          label=SPLIT_LABEL[s]) for s in ("scaffold", "cluster")]
    ax.legend(handles=handles, frameon=False, fontsize=5.8, loc="lower right")

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def fig4_design(outfile: Path) -> plt.Figure:
    fair = pd.read_csv(TAB / "design_run_comparison_fair.csv")
    des = pd.read_csv(TAB / "designed_molecules.csv")
    conv = pd.read_csv(TAB / "design_convergence.csv")
    C = {"constrained": "#2A6FB0", "unconstrained": "#B03A2E"}
    LBL = {"constrained": "domain-constrained", "unconstrained": "unconstrained"}
    runs = ["constrained", "unconstrained"]
    fair = fair.set_index("run")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2),
                             gridspec_kw={"wspace": 0.32, "hspace": 0.52})

    # (a) search progress
    ax = axes[0, 0]
    for run, g in conv.groupby("run"):
        ax.plot(g["generation"], g["hypervolume"], color=C[run], lw=1.7, label=LBL[run])
    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume of the feasible set")
    ax.set_title("a  search progress", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.margins(0.05)

    # (b) predicted activity plane, domain membership encoded
    ax = axes[0, 1]
    for run in runs:
        g = des[des["run"] == run]
        inside = g["in_ad"].astype(bool)
        ax.scatter(g.loc[inside, "pred_PIK3CA"], g.loc[inside, "pred_MTOR"], s=15,
                   color=C[run], alpha=0.85, edgecolor="white", lw=0.3, label=LBL[run])
        ax.scatter(g.loc[~inside, "pred_PIK3CA"], g.loc[~inside, "pred_MTOR"], s=17,
                   facecolor="none", edgecolor=C[run], lw=0.7)
    ax.set_xlabel("predicted pIC$_{50}$ (PI3K$\\alpha$)")
    ax.set_ylabel("predicted pIC$_{50}$ (mTOR)")
    ax.set_title("b  final populations", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.annotate("filled = inside domain\nopen = outside domain", (0.03, 0.72),
                xycoords="axes fraction", fontsize=5.6, color="#444444")
    ax.margins(0.06)

    # (c) the controlled comparison, across five independent seeds
    ax = axes[1, 0]
    rep = pd.read_csv(TAB / "design_seed_replicates.csv")
    groups = ["hv_all_designs", "hv_in_domain_only"]
    glabels = ["all designs\ncounted", "only designs inside\nthe domain counted"]
    x = np.arange(2)
    w = 0.34
    for k, run in enumerate(runs):
        sub = rep[rep["run"] == run]
        means = [sub[g].mean() for g in groups]
        sds = [sub[g].std() for g in groups]
        xs = x + (k - 0.5) * w
        ax.bar(xs, means, width=w, color=C[run], edgecolor="none", label=LBL[run],
               yerr=sds, capsize=2.5, error_kw={"lw": 0.8, "ecolor": "#333333"})
        for xi, g in zip(xs, groups):        # per-seed points, so n is visible
            ax.scatter(np.full(len(sub), xi), sub[g], s=5, color="#222222",
                       zorder=4, alpha=0.85, linewidths=0)
    ax.set_xticks(x); ax.set_xticklabels(glabels)
    ax.set_ylabel("hypervolume")
    ax.set_ylim(0, rep[groups].max().max() * 1.24)
    ax.set_title("c  the unconstrained advantage does not\nsurvive discounting uncertified designs", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.annotate("mean $\\pm$ sd over 5 seeds; dots are individual runs\n"
                f"in-domain fraction {rep[rep['run'] == 'unconstrained']['frac_in_domain'].mean():.2f} "
                f"vs {rep[rep['run'] == 'constrained']['frac_in_domain'].mean():.2f}",
                (0.02, 0.05), xycoords="axes fraction", fontsize=5.5, color="#333333")

    # (d) predicted activity and its conformal lower bound
    ax = axes[1, 1]
    x = np.arange(2)
    for k, kind in enumerate(["pred", "lower"]):
        means = [rep.loc[rep["run"] == r, f"mean_dual_{kind}"].mean() for r in runs]
        sds = [rep.loc[rep["run"] == r, f"mean_dual_{kind}"].std() for r in runs]
        ax.bar(x + (k - 0.5) * w, means, width=w, edgecolor="none", yerr=sds, capsize=2.5,
               error_kw={"lw": 0.8, "ecolor": "#333333"},
               color=["#8FB8DE", "#E09B92"] if kind == "pred" else ["#2A6FB0", "#B03A2E"],
               label="point prediction" if kind == "pred" else "conformal lower bound")
        for xi, v in zip(x + (k - 0.5) * w, means):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([LBL[r].replace(" ", "\n") for r in runs])
    ax.set_ylabel("dual activity (min over the two targets)")
    ax.set_title("d  constrained designs are also more potent\n(5/5 seeds)", loc="left")
    ax.set_ylim(0, rep["mean_dual_pred"].max() * 1.45)
    ax.legend(frameon=False, fontsize=6, loc="upper center", ncols=2,
              bbox_to_anchor=(0.5, 1.0))
    ax.text(0.985, 0.03, "higher = better", transform=ax.transAxes, ha="right",
            fontsize=5.6, color="#666666")

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def fig5_external(outfile: Path) -> plt.Figure:
    ev = pd.read_csv(TAB / "external_validation.csv")
    des = pd.read_csv(TAB / "designed_molecules.csv")
    ev = ev.sort_values("pred_dual_min", ascending=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.55})

    # (a) predicted vs measured, with conformal intervals
    ax = axes[0]
    for t, col, mk in (("PIK3CA", "#2A6FB0", "o"), ("MTOR", "#D68910", "s")):
        m = ev[f"true_{t}"].notna()
        ax.errorbar(ev.loc[m, f"true_{t}"], ev.loc[m, f"pred_{t}"],
                    yerr=ev.loc[m, f"width_{t}"] / 2, fmt=mk, ms=4, lw=0.8,
                    color=col, capsize=1.6,
                    label="PI3K$\\alpha$" if t == "PIK3CA" else "mTOR")
    lim = [6.0, 10.0]
    ax.plot(lim, lim, ls=":", color="#666666", lw=0.9)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("measured pIC$_{50}$")
    ax.set_ylabel("predicted pIC$_{50}$")
    ax.set_title("a  clinical dual inhibitors,\nnever seen in training", loc="left")
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")

    # (b) ranking percentile
    ax = axes[1]
    y = np.arange(len(ev))[::-1]
    ax.barh(y, ev["percentile_vs_test"], color="#4C72B0", height=0.68)
    ax.set_yticks(y); ax.set_yticklabels(ev["query"], fontsize=6)
    ax.axvline(90, color="#B03A2E", ls="--", lw=1.0)
    ax.annotate("top 10%", (90, y[0]), xytext=(-2, 6), textcoords="offset points",
                ha="right", color="#B03A2E", fontsize=5.8)
    ax.set_xlabel("percentile among\nheld-out test compounds")
    ax.set_title("b  recovered near the top", loc="left")
    ax.set_xlim(0, 103)

    # (c) designed molecules against the reference compounds
    ax = axes[2]
    sub = des[des["run"] == "constrained"]
    ax.scatter(sub["sa"], sub[["pred_PIK3CA", "pred_MTOR"]].min(axis=1), s=13,
               color="#2A6FB0", alpha=0.7, edgecolor="white", lw=0.3,
               label="domain-constrained designs")
    ax.scatter(ev["sa"], ev["pred_dual_min"], s=34, marker="*", color="#B03A2E",
               edgecolor="white", lw=0.4, label="clinical dual inhibitors", zorder=4)
    ax.set_xlabel("synthetic accessibility score (lower = easier)")
    ax.set_ylabel("predicted dual activity")
    ax.set_title("c  designs versus clinical reference", loc="left")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax.margins(0.06)

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def figS1_feature_selection(outfile: Path) -> plt.Figure:
    front = pd.read_csv(TAB / "fs_pareto_front.csv")
    base = pd.read_csv(TAB / "fs_baselines.csv")
    conv = pd.read_csv(TAB / "fs_convergence.csv")
    targets = list(front["target"].unique())
    palette = {t: c for t, c in zip(targets, ["#2A6FB0", "#B03A2E", "#D68910"])}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.30})

    ax = axes[0]
    for t in targets:
        g = front[front["target"] == t].sort_values("n_features")
        ax.plot(g["n_features"], g["rmse_val"], marker="o", ms=3.2, lw=1.3,
                color=palette[t], label=t)
        b = base[base["target"] == t]
        if len(b):
            ax.axhline(float(b["rmse_all_features"].iloc[0]), color=palette[t],
                       ls="--", lw=0.9, alpha=0.7)
    ax.set_xlabel("number of selected descriptors")
    ax.set_ylabel("inner-validation RMSE (log units)")
    ax.set_title("a  accuracy-parsimony front\n(dashed: all 2410 descriptors)", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.margins(0.05)

    ax = axes[1]
    for t in targets:
        g = conv[conv["target"] == t]
        ax.plot(g["generation"], g["hypervolume"], color=palette[t], lw=1.4, label=t)
    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume")
    ax.set_title("b  NSGA-II convergence", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.margins(0.05)

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def fig6_docking(outfile: Path) -> plt.Figure:
    dk = pd.read_csv(TAB / "docking_scores.csv")
    dk = dk[dk["status"] == "ok"]
    ctrl = pd.read_csv(TAB / "docking_off_target_control.csv")
    ctrl = ctrl[ctrl["status"] == "ok"]
    val = pd.read_csv(TAB / "docking_validity.csv")
    offval = pd.read_csv(TAB / "docking_off_target_validity.csv")
    dcmp = pd.read_csv(TAB / "docking_design_comparison.csv")
    setup = json.loads((TAB / "docking_setup.json").read_text())
    targets = ["PIK3CA", "MTOR"]
    TL = {"PIK3CA": "PI3K$\\alpha$", "MTOR": "mTOR"}

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4),
                             gridspec_kw={"wspace": 0.34, "hspace": 0.56})

    # (a) redocking control: does the setup reproduce the crystal pose?
    ax = axes[0, 0]
    rmsd = [setup[t]["redock_rmsd_A"] for t in targets]
    bars = ax.bar(np.arange(2), rmsd, width=0.5, color=["#2A6FB0", "#5B9BD5"],
                  edgecolor="none")
    ax.axhline(2.0, color="#B03A2E", ls="--", lw=1.0)
    ax.annotate("2 $\\AA$ success threshold", (1.42, 2.0), xytext=(0, 3),
                textcoords="offset points", ha="right", color="#B03A2E", fontsize=6)
    for b, v in zip(bars, rmsd):
        ax.annotate(f"{v:.2f} $\\AA$", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels([f"{TL[t]}\n{setup[t]['pdb']}" for t in targets])
    ax.set_ylabel("RMSD of redocked PI-103\nto its crystal pose ($\\AA$)")
    ax.set_ylim(0, 2.5)
    ax.set_title("a  the docking setup is validated", loc="left")

    # (b) does the score discriminate? within class and against another class
    ax = axes[0, 1]
    groups = [("known_potent", "potent", "#2A6FB0"),
              ("known_weak", "weak", "#8FB8DE"),
              ("off_target_class", "other\nclass", "#B0B0B0")]
    for gi, t in enumerate(targets):
        for k, (key, _, col) in enumerate(groups):
            src = ctrl if key == "off_target_class" else dk
            v = src.loc[(src["target"] == t) & (src["set"] == key), "score"].dropna()
            x = gi * 3.6 + k
            ax.scatter(np.full(len(v), x) + np.random.default_rng(k).normal(0, 0.07, len(v)),
                       v, s=5, color=col, alpha=0.75, linewidths=0, zorder=3)
            ax.plot([x - 0.28, x + 0.28], [v.median()] * 2, color="#222222", lw=1.3, zorder=4)
        a_in = val.loc[(val["target"] == t) & (val["metric"] == "score"),
                       "auc_potent_vs_weak"].iloc[0]
        a_off = offval.loc[offval["target"] == t, "auc_on_vs_off_target"].iloc[0]
        ax.annotate(f"{TL[t]}: AUC {a_in:.2f} (potent/weak)\n"
                    f"{' ' * len(TL[t])}  AUC {a_off:.2f} (on/off class)",
                    (0.02, 0.16 - 0.14 * gi), xycoords="axes fraction",
                    fontsize=5.4, color="#333333")
    ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6])
    ax.set_xticklabels([g[1] for g in groups] * 2, fontsize=5.6)
    ax.set_ylabel("Vina score (kcal mol$^{-1}$)")
    ax.set_title("b  resolution is target-dependent", loc="left")
    ax.annotate("PI3K$\\alpha$", (1.0, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, -7), textcoords="offset points", ha="center", fontsize=6.5)
    ax.annotate("mTOR", (4.6, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, -7), textcoords="offset points", ha="center", fontsize=6.5)
    ax.margins(y=0.30)

    # (c) designs against the clinical reference and the known actives
    ax = axes[1, 0]
    sets = [("clinical_dual", "clinical", "#B03A2E"),
            ("known_potent", "potent", "#2A6FB0"),
            ("design_constrained", "constr.", "#2E8B57"),
            ("design_unconstrained", "unconstr.", "#9ACD32")]
    for gi, t in enumerate(targets):
        for k, (key, _, col) in enumerate(sets):
            v = dk.loc[(dk["target"] == t) & (dk["set"] == key), "score"].dropna()
            x = gi * 4.8 + k
            ax.scatter(np.full(len(v), x) + np.random.default_rng(k).normal(0, 0.07, len(v)),
                       v, s=5, color=col, alpha=0.75, linewidths=0, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [v.median()] * 2, color="#222222", lw=1.3, zorder=4)
        ax.annotate(TL[t], (gi * 4.8 + 1.5, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -7), textcoords="offset points", ha="center",
                    fontsize=6.5, color="#333333")
    ax.set_xticks([0, 1, 2, 3, 4.8, 5.8, 6.8, 7.8])
    ax.set_xticklabels([s[1] for s in sets] * 2, fontsize=5.6, rotation=30, ha="right")
    ax.set_ylabel("Vina score (kcal mol$^{-1}$)")
    ax.set_title("c  designs occupy the pocket like the\nclinical duals do", loc="left")
    ax.margins(y=0.14)

    # (d) do the surrogate and the force field agree on the designs?
    ax = axes[1, 1]
    cols = {"PIK3CA": "#2A6FB0", "MTOR": "#B03A2E"}
    for t in targets:
        d = dk[(dk["target"] == t) & dk["set"].str.startswith("design_")]
        rho = dcmp.loc[(dcmp["target"] == t) & (dcmp["metric"] == "score"),
                       "spearman_pred_vs_negscore"].iloc[0]
        pv = dcmp.loc[(dcmp["target"] == t) & (dcmp["metric"] == "score"),
                      "spearman_p"].iloc[0]
        ax.scatter(d["pred_pIC50"], d["score"], s=7, color=cols[t], alpha=0.7,
                   linewidths=0, label=f"{TL[t]}  $\\rho$={rho:+.2f}, p={pv:.3f}")
    ax.set_xlabel("surrogate predicted pIC$_{50}$")
    ax.set_ylabel("Vina score (kcal mol$^{-1}$)")
    ax.set_title("d  independent agreement only where\ndocking has resolution", loc="left")
    ax.legend(frameon=False, fontsize=5.6, loc="lower left")
    ax.margins(0.06)

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
def main(which: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "S1")) -> None:
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    jobs = {"1": (fig1_data, "fig1_data_foundation.png"),
            "2": (fig2_optimism, "fig2_split_optimism.png"),
            "3": (fig3_uncertainty, "fig3_conformal_domain.png"),
            "4": (fig4_design, "fig4_design_comparison.png"),
            "5": (fig5_external, "fig5_external_validation.png"),
            "6": (fig6_docking, "fig6_docking.png"),
            "S1": (figS1_feature_selection, "figS1_feature_selection.png")}
    for k in which:
        fn, name = jobs[k]
        fig = fn(FIG / name)
        print(f"wrote {name}", flush=True)
        plt.close(fig)


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("1", "2", "3", "4", "5", "6", "S1"))

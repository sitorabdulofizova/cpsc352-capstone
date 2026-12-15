"""Report figures (300 dpi PNG). One color per system, used consistently in every figure."""
from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_A = "#5B7DB1"   # System A (reflex RAG)
COLOR_B = "#D9822B"   # System B (ReAct + CSP)
GRAY = "#8C8C8C"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "legend.frameon": False, "figure.dpi": 150})


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def main_metrics(ci_A: Dict[str, dict], ci_B: Dict[str, dict], out_dir: str) -> str:
    metrics = [m for m in ["task_success", "ndcg10", "faithfulness", "citation_validity"] if m in ci_A]
    labels = {"task_success": "Task success", "ndcg10": "NDCG@10", "faithfulness": "Faithfulness",
              "citation_validity": "Citation validity"}
    x = np.arange(len(metrics)); w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for off, ci, col, lab in [(-w / 2, ci_A, COLOR_A, "A: reflex RAG (budget-matched)"),
                              (w / 2, ci_B, COLOR_B, "B: ReAct + CSP")]:
        m = [ci[k]["mean"] for k in metrics]
        err = [[ci[k]["mean"] - ci[k]["lo"] for k in metrics], [ci[k]["hi"] - ci[k]["mean"] for k in metrics]]
        ax.bar(x + off, m, w, color=col, label=lab, yerr=err, capsize=3, error_kw={"lw": 0.8})
    ax.set_xticks(x); ax.set_xticklabels([labels[k] for k in metrics])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Mean (95% bootstrap CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    return _save(fig, out_dir, "fig_main_metrics.png")


def k_sweep(sweep: List[dict], b_ci: dict, matched: dict, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ks = [s["k"] for s in sweep]
    ax.plot(ks, [s["mean"] for s in sweep], "o-", color=COLOR_A, label="A: reflex RAG, fixed k")
    ax.fill_between(ks, [s["lo"] for s in sweep], [s["hi"] for s in sweep], color=COLOR_A, alpha=0.15, lw=0)
    ax.axhline(b_ci["mean"], color=COLOR_B, lw=1.5, label="B: ReAct + CSP")
    ax.axhspan(b_ci["lo"], b_ci["hi"], color=COLOR_B, alpha=0.12, lw=0)
    ax.plot([matched["mean_k"]], [matched["mean"]], "s", color=COLOR_A, mfc="white",
            label=f"A: budget-matched (mean k = {matched['mean_k']:.1f})")
    ax.set_xlabel("Documents in context (k)"); ax.set_ylabel("Task success (95% CI)")
    ax.set_ylim(0, 1.05); ax.set_xticks(ks); ax.legend(loc="lower right")
    return _save(fig, out_dir, "fig_k_sweep.png")


def risk_coverage(rc_A: List[dict], rc_B: List[dict], out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for rc, col, lab in [(rc_A, COLOR_A, "A: reflex RAG"), (rc_B, COLOR_B, "B: ReAct + CSP")]:
        pts = [(r["coverage"], r["risk"]) for r in rc if not np.isnan(r["risk"])]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "o-", ms=3, color=col, label=lab)
    ax.set_xlabel("Coverage (share of all 27 queries answered)"); ax.set_ylabel("Risk (error rate when answering)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.legend(loc="upper left")
    return _save(fig, out_dir, "fig_risk_coverage.png")


def csp_repair(rates: Dict[str, Dict[str, float]], out_dir: str) -> str:
    cons = ["C1", "C2", "C3", "C4", "C5", "C6", "any"]
    x = np.arange(len(cons)); w = 0.27
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    series = [("A (no repair)", rates["A"], COLOR_A), ("B before repair", rates["B_initial"], "#F0B27A"),
              ("B after repair", rates["B_final"], COLOR_B)]
    for i, (lab, r, col) in enumerate(series):
        ax.bar(x + (i - 1) * w, [r.get(c, 0) for c in cons], w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(cons); ax.set_ylabel("Share of queries violating")
    ax.set_ylim(0, 1.0); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    return _save(fig, out_dir, "fig_csp_repair.png")


def strata(per_stratum: Dict[str, Dict[str, float]], out_dir: str) -> str:
    names = list(per_stratum)
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.bar(x - w / 2, [per_stratum[s]["A"] for s in names], w, color=COLOR_A, label="A: reflex RAG (matched)")
    ax.bar(x + w / 2, [per_stratum[s]["B"] for s in names], w, color=COLOR_B, label="B: ReAct + CSP")
    ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(n={per_stratum[s]['n']})" for s in names])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Task success"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2)
    return _save(fig, out_dir, "fig_strata.png")


def retrieval(ret_ci: Dict[str, dict], out_dir: str) -> str:
    names = list(ret_ci)
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    m = [ret_ci[n]["mean"] for n in names]
    err = [[ret_ci[n]["mean"] - ret_ci[n]["lo"] for n in names], [ret_ci[n]["hi"] - ret_ci[n]["mean"] for n in names]]
    cols = [COLOR_B if n.startswith("B") else (COLOR_A if "rerank" in n else GRAY) for n in names]
    ax.bar(range(len(names)), m, color=cols, yerr=err, capsize=3, error_kw={"lw": 0.8})
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=0)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Mean NDCG@10 (95% CI)")
    return _save(fig, out_dir, "fig_retrieval.png")

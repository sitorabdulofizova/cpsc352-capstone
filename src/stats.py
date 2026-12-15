"""Query-level bootstrap CIs, paired tests, effect sizes, win/loss/tie, required n, risk-coverage."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as st

N_BOOT = 10_000
SEED = 352


def bootstrap_ci(values: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05) -> Dict:
    x = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(means, 100 * alpha / 2)),
            "hi": float(np.percentile(means, 100 * (1 - alpha / 2))), "n": int(len(x))}


def paired(a: Sequence[float], b: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> Dict:
    """Paired comparison of B vs A on the same queries (pairs with a NaN are dropped)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    d = b - a
    n = len(d)
    res = {"n": int(n), "mean_A": float(a.mean()) if n else float("nan"),
           "mean_B": float(b.mean()) if n else float("nan")}
    ci = bootstrap_ci(d, n_boot, seed)
    res.update({"diff": ci["mean"], "diff_lo": ci["lo"], "diff_hi": ci["hi"]})
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    res["sd_diff"] = sd
    res["cohens_dz"] = float(d.mean() / sd) if sd and sd > 0 else float("nan")
    res["wins_B"] = int((d > 0).sum()); res["losses_B"] = int((d < 0).sum()); res["ties"] = int((d == 0).sum())
    if n > 1 and np.any(d != 0):
        t = st.ttest_rel(b, a)
        res["t_stat"], res["t_p"] = float(t.statistic), float(t.pvalue)
        try:
            w = st.wilcoxon(b, a, zero_method="wilcox")
            res["wilcoxon_W"], res["wilcoxon_p"] = float(w.statistic), float(w.pvalue)
        except ValueError:
            res["wilcoxon_W"], res["wilcoxon_p"] = float("nan"), 1.0
        nz = d[d != 0]
        res["shapiro_p"] = float(st.shapiro(d).pvalue) if n >= 3 and len(set(d)) > 2 else float("nan")
    else:
        res.update({"t_stat": 0.0, "t_p": 1.0, "wilcoxon_W": float("nan"), "wilcoxon_p": 1.0,
                    "shapiro_p": float("nan")})
    # Test chosen by normality of the paired differences (Shapiro-Wilk); binary metrics -> Wilcoxon.
    normal = not math.isnan(res["shapiro_p"]) and res["shapiro_p"] > 0.05
    res["primary_test"] = "paired t-test" if normal else "Wilcoxon signed-rank"
    res["primary_p"] = res["t_p"] if normal else res["wilcoxon_p"]
    w = abs(res["diff"]) if not math.isnan(res["diff"]) else float("nan")
    res["required_n"] = float((1.96 * sd / w) ** 2) if w and sd and not math.isnan(sd) else float("inf")
    return res


def risk_coverage(answered: Sequence[int], confidence: Sequence[float], correct: Sequence[int],
                  taus: Sequence[float] = None) -> List[Dict]:
    """System keeps an answer only if it answered AND confidence >= tau.
    coverage = kept / all queries; risk = error rate among kept answers."""
    taus = taus if taus is not None else np.round(np.linspace(0, 1, 21), 2)
    ans = np.asarray(answered, bool); conf = np.asarray(confidence, float); cor = np.asarray(correct, bool)
    out = []
    for t in taus:
        keep = ans & (conf >= t)
        cov = keep.mean()
        risk = float(1 - cor[keep].mean()) if keep.any() else float("nan")
        out.append({"tau": float(t), "coverage": float(cov), "risk": risk, "kept": int(keep.sum())})
    return out


def percentile(values: Sequence[float], q: float) -> float:
    x = np.asarray(values, float)
    return float(np.percentile(x, q)) if len(x) else float("nan")

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import stats


@dataclass
class SignificanceResult:
    paired_t_pvalue: float
    wilcoxon_pvalue: float
    dm_stat: float
    dm_pvalue: float


def _safe_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    return x[~np.isnan(x)]


def diebold_mariano_test(
    loss_diff: np.ndarray,
    h: int = 1,
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """
    Diebold-Mariano 检验（简化实现）：
    - loss_diff = L(e_model) - L(e_baseline)（例如平方误差差值）
    - h: 预测步长（本工程默认 1）
    """
    d = _safe_1d(loss_diff)
    T = d.size
    if T < 5:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan")}

    d_bar = float(np.mean(d))
    kmax = max(h - 1, 0)  # Newey-West 修正阶数
    gamma0 = float(np.var(d, ddof=1))
    if gamma0 <= 0:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan")}

    var_dbar = gamma0 / T
    if kmax > 0:
        for k in range(1, kmax + 1):
            cov = float(np.cov(d[k:], d[:-k], ddof=1)[0, 1])
            weight = 1.0 - k / (kmax + 1)
            var_dbar += (2.0 * weight * cov) / T

    if var_dbar <= 0:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan")}

    dm_stat = d_bar / np.sqrt(var_dbar)
    df = T - 1
    if alternative == "two-sided":
        p = 2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=df))
    elif alternative == "greater":
        p = 1.0 - stats.t.cdf(dm_stat, df=df)
    elif alternative == "less":
        p = stats.t.cdf(dm_stat, df=df)
    else:
        raise ValueError("alternative must be one of: two-sided/greater/less")
    return {"dm_stat": float(dm_stat), "dm_pvalue": float(p)}


def significance_tests(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_baseline: np.ndarray,
) -> SignificanceResult:
    """
    - 配对 t 检验：对绝对误差序列做 t-test
    - Wilcoxon：对绝对误差差值做非参数检验
    - DM：对平方误差差值做检验（预测对比常用）
    """
    y_true = _safe_1d(y_true)
    y_pred_model = _safe_1d(y_pred_model)
    y_pred_baseline = _safe_1d(y_pred_baseline)
    n = min(y_true.size, y_pred_model.size, y_pred_baseline.size)
    y_true = y_true[:n]
    y_pred_model = y_pred_model[:n]
    y_pred_baseline = y_pred_baseline[:n]

    abs_err_model = np.abs(y_true - y_pred_model)
    abs_err_base = np.abs(y_true - y_pred_baseline)
    d_abs = abs_err_model - abs_err_base

    try:
        paired_t_p = float(stats.ttest_rel(abs_err_model, abs_err_base, nan_policy="omit").pvalue)
    except Exception:
        paired_t_p = float("nan")

    try:
        if np.allclose(d_abs, 0):
            wilcoxon_p = 1.0
        else:
            wilcoxon_p = float(stats.wilcoxon(d_abs).pvalue)
    except Exception:
        wilcoxon_p = float("nan")

    se_model = (y_true - y_pred_model) ** 2
    se_base = (y_true - y_pred_baseline) ** 2
    dm = diebold_mariano_test(se_model - se_base, h=1, alternative="two-sided")

    return SignificanceResult(
        paired_t_pvalue=paired_t_p,
        wilcoxon_pvalue=wilcoxon_p,
        dm_stat=float(dm["dm_stat"]),
        dm_pvalue=float(dm["dm_pvalue"]),
    )



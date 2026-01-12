from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np


def _setup_matplotlib() -> None:
    # 服务器/无GUI环境下也能保存图片
    import matplotlib

    matplotlib.use("Agg")


def save_training_curves(history: Dict[str, list], out_path: str, title: str = "Training Curves") -> None:
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    tr = history.get("train_loss", [])
    va = history.get("val_loss", [])
    if not tr and not va:
        return

    plt.figure(figsize=(7.2, 4.2))
    if tr:
        plt.plot(tr, label="train_loss")
    if va:
        plt.plot(va, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss (MSE on scaled target)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_timeseries_compare(
    x: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_base: Optional[np.ndarray],
    out_path: str,
    title: str,
    xlabel: str = "time",
    ylabel: str = "value",
    max_points: int = 400,
) -> None:
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_base is not None:
        y_base = np.asarray(y_base).reshape(-1)

    n = min(len(x), len(y_true), len(y_pred))
    if y_base is not None:
        n = min(n, len(y_base))
    if n <= 1:
        return

    # 过长就下采样，避免图片太密
    step = max(1, int(np.ceil(n / max_points)))
    xs = x[:n:step]
    yt = y_true[:n:step]
    yp = y_pred[:n:step]
    yb = y_base[:n:step] if y_base is not None else None

    plt.figure(figsize=(9.2, 4.2))
    plt.plot(xs, yt, label="y_true", linewidth=1.2)
    plt.plot(xs, yp, label="y_pred(LSTM)", linewidth=1.2)
    if yb is not None:
        plt.plot(xs, yb, label="y_pred(baseline)", linewidth=1.0, alpha=0.85)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_scatter_true_pred(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str,
    title: str = "y_true vs y_pred",
) -> None:
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    n = min(len(y_true), len(y_pred))
    if n <= 1:
        return

    yt = y_true[:n]
    yp = y_pred[:n]
    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))

    plt.figure(figsize=(5.2, 5.2))
    plt.scatter(yt, yp, s=14, alpha=0.6)
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, color="gray", label="y=x")
    plt.xlabel("y_true")
    plt.ylabel("y_pred")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_error_hist(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str,
    title: str = "Prediction Error Distribution",
) -> None:
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    n = min(len(y_true), len(y_pred))
    if n <= 1:
        return

    err = (y_pred[:n] - y_true[:n]).astype(float)
    plt.figure(figsize=(6.8, 4.2))
    plt.hist(err, bins=30, alpha=0.85)
    plt.axvline(0.0, color="black", linewidth=1.0)
    plt.xlabel("error = y_pred - y_true")
    plt.ylabel("count")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()



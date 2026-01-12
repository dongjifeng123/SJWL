from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# 确保从项目根目录导入 src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import (  # noqa: E402
    get_price_data,
    feature_engineer,
    make_supervised_windows,
    naive_baseline_past_volatility,
    naive_baseline_persistence,
)
from src.metrics import mae, mape, mse, rmse, sign_accuracy  # noqa: E402
from src.models import LSTMRegressor, TransLSTMRegressor  # noqa: E402
from src.plots import (  # noqa: E402
    save_error_hist,
    save_scatter_true_pred,
    save_timeseries_compare,
    save_training_curves,
)
from src.stats_tests import significance_tests  # noqa: E402
from src.train import train_model  # noqa: E402
from src.utils import (  # noqa: E402
    count_params,
    get_device,
    now_ts,
    save_json,
    set_seed,
    set_torch_deterministic,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", type=str, default="AAPL", help="如 AAPL, 000001.SS, 600519.SS")
    p.add_argument("--start", type=str, default="2015-01-01")
    p.add_argument("--end", type=str, default="2025-01-01")
    p.add_argument("--model", type=str, default="lstm", choices=["lstm", "trans_lstm"])
    p.add_argument("--target", type=str, default="log_return", help="预测目标列（默认 log_return）")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n_heads", type=int, default=4, help="仅 trans_lstm 有效")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8, help="早停耐心值；<=0 表示关闭早停")
    p.add_argument(
        "--min_epochs",
        type=int,
        default=20,
        help="最少训练轮数（达到该轮数后才允许早停），避免过早停止导致欠拟合",
    )
    p.add_argument(
        "--loss_type",
        type=str,
        default="huber",
        choices=["huber", "mse", "wmse"],
        help="训练损失：huber 对异常值更鲁棒；mse 更敏感；wmse 对高波动样本加权（更贴合尖峰）",
    )
    p.add_argument(
        "--huber_beta",
        type=float,
        default=1.0,
        help="Huber/SmoothL1 的 beta（转折点，作用在标准化后的 y 上；越小越鲁棒）",
    )
    p.add_argument(
        "--w_alpha",
        type=float,
        default=2.0,
        help="仅 wmse 生效：高波动样本权重系数（w=1+w_alpha*relu(y_scaled)）",
    )
    p.add_argument(
        "--clip_quantile",
        type=float,
        default=0.0,
        help="对标签做截尾（winsorize）的分位数（仅用训练集估计阈值）。0 表示不截尾。",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    p.add_argument("--no_download", action="store_true", help="不允许联网下载，仅使用 data/raw 缓存")
    p.add_argument("--csv_path", type=str, default="", help="本地CSV路径（提供后完全离线，不走下载）")
    p.add_argument("--kaggle_dir", type=str, default="", help="Kaggle Huge 数据集解压后的目录（离线）")
    p.add_argument(
        "--kaggle_kind",
        type=str,
        default="auto",
        choices=["auto", "stocks", "etfs"],
        help="Kaggle Huge 数据集中子目录：Stocks/ETFs（auto 会都尝试）",
    )
    p.add_argument("--no_plots", action="store_true", help="不生成可视化图片（默认生成）")
    return p.parse_args()


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        out = model(xb).detach().cpu().numpy()
        preds.append(out)
    return np.concatenate(preds, axis=0)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    set_torch_deterministic(True)
    device = get_device(args.device)

    data_csv = os.path.join(ROOT, "data", "raw", f"{args.ticker}.csv")
    out_dir = os.path.join(ROOT, "outputs", args.ticker, now_ts())
    os.makedirs(out_dir, exist_ok=True)

    df_raw = get_price_data(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        cache_csv=data_csv,
        csv_path=(args.csv_path or None),
        kaggle_dir=(args.kaggle_dir or None),
        kaggle_kind=args.kaggle_kind,
        allow_download=(not args.no_download),
    )
    df_feat = feature_engineer(df_raw)
    wd = make_supervised_windows(
        df_feat,
        window=args.window,
        target_col=args.target,
        clip_quantile=args.clip_quantile,
    )
    # 生成每个窗口样本对应的“标签日期”（y 是下一日 target）
    # 推导：label_date = df_feat.index[i+1]，i 从 window-1 开始 => label_date 从 df_feat.index[window:] 开始
    sample_dates = df_feat.index[args.window :]
    M = len(sample_dates)
    train_end = max(int(M * 0.7), 1)
    val_end = max(int(M * (0.7 + 0.15)), train_end + 1)
    val_end = min(val_end, M - 1)
    test_dates = sample_dates[val_end:]

    # dataset / loader
    Xtr = torch.from_numpy(wd.X_train)
    ytr = torch.from_numpy(wd.y_train)
    Xva = torch.from_numpy(wd.X_val)
    yva = torch.from_numpy(wd.y_val)
    Xte = torch.from_numpy(wd.X_test)
    yte = torch.from_numpy(wd.y_test)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=args.batch_size, shuffle=False, drop_last=False)

    n_features = wd.X_train.shape[-1]
    if args.model == "lstm":
        model = LSTMRegressor(
            n_features=n_features,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    else:
        model = TransLSTMRegressor(
            n_features=n_features,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            n_heads=args.n_heads,
        )

    model, tr_result, history = train_model(
        model,
        train_loader,
        val_loader,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.max_epochs,
        patience=args.patience,
        min_epochs=args.min_epochs,
        loss_type=args.loss_type,
        huber_beta=args.huber_beta,
        w_alpha=args.w_alpha,
    )

    # 预测（scaled）→ inverse to original scale
    y_pred_scaled = predict(model, test_loader, device=device)
    y_true_scaled = wd.y_test
    y_pred = wd.y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(-1)
    y_true = wd.y_scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).reshape(-1)

    # baseline（原始尺度）
    if str(args.target).startswith("future_vol_"):
        # 无泄漏基线：past realized volatility -> future realized volatility
        horizon = 5 if args.target.endswith("_5") else 10 if args.target.endswith("_10") else 5
        y_true_base, y_pred_base = naive_baseline_past_volatility(
            df_feat,
            window=args.window,
            train_ratio=0.7,
            val_ratio=0.15,
            horizon=horizon,
            return_col="log_return",
            target_col=args.target,
        )
    else:
        y_true_base, y_pred_base = naive_baseline_persistence(
            df_feat,
            window=args.window,
            train_ratio=0.7,
            val_ratio=0.15,
            target_col=args.target,
        )
    n = min(y_true.size, y_true_base.size)
    y_true = y_true[:n]
    y_pred = y_pred[:n]
    y_pred_base = y_pred_base[:n]
    test_dates = test_dates[:n]

    # 若标签做了 winsorize，则对 baseline 做同样截尾，保证对比公平（阈值来自训练集，已避免信息泄漏）
    if np.isfinite(wd.y_clip_low) and np.isfinite(wd.y_clip_high):
        y_pred_base = np.clip(y_pred_base, wd.y_clip_low, wd.y_clip_high)

    metrics = {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE(%)": mape(y_true, y_pred),
        "DirectionAcc(sign)": sign_accuracy(y_true, y_pred),
        "Baseline_MAE": mae(y_true, y_pred_base),
        "Baseline_RMSE": rmse(y_true, y_pred_base),
        "n_test": int(n),
        "y_clip_low": None if not np.isfinite(wd.y_clip_low) else float(wd.y_clip_low),
        "y_clip_high": None if not np.isfinite(wd.y_clip_high) else float(wd.y_clip_high),
    }

    sig = significance_tests(y_true, y_pred, y_pred_base)

    pred_df = pd.DataFrame(
        {
            "date": pd.to_datetime(test_dates).astype(str),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_baseline": y_pred_base,
            "abs_err": np.abs(y_true - y_pred),
            "abs_err_baseline": np.abs(y_true - y_pred_base),
        }
    )
    pred_df.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    save_json(os.path.join(out_dir, "metrics.json"), metrics)
    save_json(os.path.join(out_dir, "significance.json"), asdict(sig))

    config = {
        "ticker": args.ticker,
        "start": args.start,
        "end": args.end,
        "model": args.model,
        "target": args.target,
        "window": args.window,
        "feature_dim": int(n_features),
        "feature_names": wd.feature_names,
        "params_trainable": int(count_params(model)),
        "train_result": asdict(tr_result),
        "history": history,
        "hyperparams": {
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "n_heads": args.n_heads,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "min_epochs": args.min_epochs,
            "loss_type": args.loss_type,
            "huber_beta": args.huber_beta,
            "w_alpha": args.w_alpha,
            "clip_quantile": args.clip_quantile,
            "seed": args.seed,
            "device": str(device),
            "no_download": bool(args.no_download),
        },
    }
    save_json(os.path.join(out_dir, "config.json"), config)

    if not args.no_plots:
        fig_dir = os.path.join(out_dir, "figures")
        save_training_curves(history, os.path.join(fig_dir, "loss_curve.png"), title=f"{args.ticker} loss curves")
        # 时间序列对比（用日期作 x 轴）
        save_timeseries_compare(
            x=np.asarray(test_dates, dtype="datetime64[ns]"),
            y_true=y_true,
            y_pred=y_pred,
            y_base=y_pred_base,
            out_path=os.path.join(fig_dir, "ts_true_pred_baseline.png"),
            title=f"{args.ticker} next-day {args.target}: true vs pred",
            xlabel="date",
            ylabel=args.target,
        )
        save_scatter_true_pred(
            y_true=y_true,
            y_pred=y_pred,
            out_path=os.path.join(fig_dir, "scatter_true_pred.png"),
            title=f"{args.ticker} scatter: y_true vs y_pred",
        )
        save_error_hist(
            y_true=y_true,
            y_pred=y_pred,
            out_path=os.path.join(fig_dir, "error_hist.png"),
            title=f"{args.ticker} error distribution (y_pred - y_true)",
        )

    print(f"[OK] outputs saved to: {out_dir}")
    print(metrics)
    print(asdict(sig))


if __name__ == "__main__":
    main()



from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import get_price_data, feature_engineer, make_supervised_windows  # noqa: E402
from src.models import LSTMRegressor, TransLSTMRegressor  # noqa: E402
from src.train import train_model  # noqa: E402
from src.utils import get_device, now_ts, save_json, set_seed, set_torch_deterministic  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", type=str, default="AAPL")
    p.add_argument("--start", type=str, default="2015-01-01")
    p.add_argument("--end", type=str, default="2025-01-01")
    p.add_argument("--model", type=str, default="lstm", choices=["lstm", "trans_lstm"])
    p.add_argument("--target", type=str, default="log_return")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--clip_quantile", type=float, default=0.0)
    p.add_argument("--loss_type", type=str, default="huber", choices=["huber", "mse", "wmse"])
    p.add_argument("--huber_beta", type=float, default=1.0)
    p.add_argument("--w_alpha", type=float, default=2.0)
    p.add_argument("--min_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=6, help="早停耐心值；<=0 表示关闭早停")
    p.add_argument("--max_trials", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no_download", action="store_true")
    p.add_argument("--csv_path", type=str, default="")
    p.add_argument("--kaggle_dir", type=str, default="")
    p.add_argument("--kaggle_kind", type=str, default="auto", choices=["auto", "stocks", "etfs"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    set_torch_deterministic(True)
    device = get_device(args.device)

    data_csv = os.path.join(ROOT, "data", "raw", f"{args.ticker}.csv")
    out_dir = os.path.join(ROOT, "outputs", args.ticker, f"tune_{now_ts()}")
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

    Xtr = torch.from_numpy(wd.X_train)
    ytr = torch.from_numpy(wd.y_train)
    Xva = torch.from_numpy(wd.X_val)
    yva = torch.from_numpy(wd.y_val)

    n_features = wd.X_train.shape[-1]

    grid = {
        "batch_size": [32, 64],
        "hidden_size": [32, 64, 128],
        "num_layers": [1, 2],
        "dropout": [0.0, 0.1],
        "lr": [5e-4, 1e-3],
        "weight_decay": [0.0, 1e-4],
        "n_heads": [2, 4],
    }

    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(combos)
    combos = combos[: args.max_trials]

    trials = []
    best = None

    for idx, values in enumerate(combos, start=1):
        hp = dict(zip(keys, values))
        train_loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=int(hp["batch_size"]),
            shuffle=True,
            drop_last=False,
        )
        val_loader = DataLoader(
            TensorDataset(Xva, yva),
            batch_size=int(hp["batch_size"]),
            shuffle=False,
            drop_last=False,
        )

        if args.model == "lstm":
            model = LSTMRegressor(
                n_features=n_features,
                hidden_size=int(hp["hidden_size"]),
                num_layers=int(hp["num_layers"]),
                dropout=float(hp["dropout"]),
            )
        else:
            model = TransLSTMRegressor(
                n_features=n_features,
                hidden_size=int(hp["hidden_size"]),
                num_layers=int(hp["num_layers"]),
                dropout=float(hp["dropout"]),
                n_heads=int(hp["n_heads"]),
            )

        _, tr_result, _ = train_model(
            model,
            train_loader,
            val_loader,
            device=device,
            lr=float(hp["lr"]),
            weight_decay=float(hp["weight_decay"]),
            max_epochs=35,
            patience=args.patience,
            min_epochs=args.min_epochs,
            loss_type=args.loss_type,
            huber_beta=args.huber_beta,
            w_alpha=args.w_alpha,
        )

        row = {
            "trial": idx,
            "hyperparams": hp,
            "best_val_loss": tr_result.best_val_loss,
            "epochs_ran": tr_result.epochs_ran,
        }
        trials.append(row)
        if best is None or row["best_val_loss"] < best["best_val_loss"]:
            best = row
        print(f"[trial {idx}/{len(combos)}] best_val_loss={row['best_val_loss']:.6f} hp={json.dumps(hp)}")

    summary = {"best": best, "trials": trials, "model": args.model, "ticker": args.ticker, "target": args.target}
    save_json(os.path.join(out_dir, "tuning_summary.json"), summary)
    print(f"[OK] tuning summary saved to: {out_dir}")


if __name__ == "__main__":
    main()



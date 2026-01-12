from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))


def download_or_load_yfinance(
    ticker: str,
    start: str,
    end: str,
    cache_csv: str,
    *,
    allow_download: bool = True,
) -> pd.DataFrame:
    """
    优先复用本地缓存；否则（允许时）走 yfinance 下载并缓存。
    """
    if os.path.exists(cache_csv):
        df = pd.read_csv(cache_csv, parse_dates=["Date"]).set_index("Date").sort_index()
        return df

    if not allow_download:
        raise FileNotFoundError(f"未找到缓存：{cache_csv}，且 allow_download=False")

    import yfinance as yf

    # yfinance 在网络受限/被墙/被 Yahoo 限流时，常见表现为返回空或解析异常（如 tz missing / JSON 解析失败）
    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False, threads=False)
    except Exception as e:
        raise RuntimeError(
            f"yfinance 下载异常：{e}\n"
            f"建议：使用本地 CSV（--csv_path）或 Kaggle Huge 数据集目录（--kaggle_dir）。"
        ) from e
    if df is None or df.empty:
        raise RuntimeError(
            f"yfinance 下载失败或无数据：ticker={ticker}, start={start}, end={end}\n"
            f"建议：使用本地 CSV（--csv_path）或 Kaggle Huge 数据集目录（--kaggle_dir）。"
        )

    df = df.sort_index()
    df.index.name = "Date"
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    df.reset_index().to_csv(cache_csv, index=False)
    return df


def load_price_csv(csv_path: str) -> pd.DataFrame:
    """
    读取本地 CSV，并返回以 Date 为索引的 DataFrame。
    兼容列名大小写/空格差异（如 'Adj Close'/'Adj_Close'）。
    """
    df = pd.read_csv(csv_path)
    # 日期列
    date_col = None
    for c in df.columns:
        if str(c).strip().lower() in {"date", "datetime", "time"}:
            date_col = c
            break
    if date_col is None:
        raise ValueError(f"CSV 缺少日期列（Date/date/datetime）：{csv_path}")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "Date"
    return df


def _resolve_kaggle_huge_file(kaggle_dir: str, ticker: str, kind: str = "auto") -> str:
    """
    Kaggle Huge Stock Market Dataset（borismarjanovic）常见结构：
      <kaggle_dir>/
        Stocks/aapl.us.txt
        ETFs/spy.us.txt
    """
    base = os.path.abspath(kaggle_dir)
    t = ticker.strip().lower()
    # 允许传 AAPL 或 aapl.us
    if not t.endswith(".us"):
        t = f"{t}.us"
    fname = f"{t}.txt"

    candidates = []
    if kind in {"auto", "stocks"}:
        candidates.append(os.path.join(base, "Stocks", fname))
        candidates.append(os.path.join(base, "stocks", fname))
    if kind in {"auto", "etfs"}:
        candidates.append(os.path.join(base, "ETFs", fname))
        candidates.append(os.path.join(base, "etfs", fname))

    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"在 Kaggle 目录中找不到 {fname}（kind={kind}）。已尝试：{candidates}"
    )


def load_kaggle_huge_dataset(
    kaggle_dir: str,
    ticker: str,
    *,
    kind: str = "auto",
) -> pd.DataFrame:
    """
    从 Kaggle Huge Stock Market Dataset 目录加载单只股票/ETF 的日线数据。
    文件列通常为：Date,Open,High,Low,Close,Volume,OpenInt
    """
    path = _resolve_kaggle_huge_file(kaggle_dir, ticker, kind=kind)
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"Kaggle 文件缺少 Date 列：{path}")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df.index.name = "Date"
    return df


def get_price_data(
    *,
    ticker: str,
    start: str,
    end: str,
    cache_csv: str,
    csv_path: Optional[str] = None,
    kaggle_dir: Optional[str] = None,
    kaggle_kind: str = "auto",
    allow_download: bool = True,
) -> pd.DataFrame:
    """
    数据入口（优先本地，避免因网络导致实验跑不通）：
    - csv_path：完全离线（你自己下载/导出的 CSV）
    - kaggle_dir：Kaggle Huge 数据集目录（离线）
    - 否则：先读 cache_csv；没有缓存再尝试 yfinance（允许时）
    """
    if csv_path:
        df = load_price_csv(csv_path)
    elif kaggle_dir:
        df = load_kaggle_huge_dataset(kaggle_dir, ticker, kind=kaggle_kind)
    else:
        df = download_or_load_yfinance(ticker, start, end, cache_csv=cache_csv, allow_download=allow_download)

    # 统一裁剪区间（兼容离线数据不含 start/end 过滤）
    if start:
        df = df.loc[df.index >= pd.to_datetime(start)]
    if end:
        df = df.loc[df.index < pd.to_datetime(end)]
    if df.empty:
        raise RuntimeError(f"按 start/end 过滤后无数据：ticker={ticker}, start={start}, end={end}")
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入：含 Open/High/Low/Close/Adj Close/Volume 的日度数据（索引为 Date）
    输出：加入技术指标与滚动特征，处理缺失与无穷。
    """
    x = df.copy()
    cols = {c: c.lower().replace(" ", "_") for c in x.columns}
    x = x.rename(columns=cols).sort_index()

    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(set(x.columns)):
        raise ValueError(f"数据缺字段，至少需要 {sorted(required)}，但得到：{sorted(x.columns)}")

    x = x.ffill().dropna()

    # 对数收益率（当日）：既可作为预测目标，也应作为输入特征（用 r_t 预测 r_{t+1} 不属于信息泄漏）
    x["log_return"] = np.log(x["close"] / x["close"].shift(1))
    # 波动率代理：绝对收益率/平方收益率（便于切换成“波动预测”任务）
    x["abs_log_return"] = np.abs(x["log_return"])
    x["sq_log_return"] = x["log_return"] ** 2

    # ===== 未来实现波动率（更适合“波动预测”且更可预测）=====
    # 以未来 5/10 日 log_return 的滚动标准差作为“实现波动率”代理：
    # 对齐：在 t 时刻预测未来区间 [t+1, t+h] 的波动率（不泄漏未来特征）
    r1 = x["log_return"].shift(-1)
    x["future_vol_5"] = r1.rolling(5).std().shift(-4)
    x["future_vol_10"] = r1.rolling(10).std().shift(-9)

    # 价格形态/成交量
    x["hl_range"] = (x["high"] - x["low"]) / (x["close"] + 1e-12)
    x["oc_change"] = (x["close"] - x["open"]) / (x["open"] + 1e-12)
    x["vol_chg"] = x["volume"].pct_change()

    # 均线/EMA
    for w in (5, 10, 20):
        x[f"sma_{w}"] = x["close"].rolling(w).mean()
    for w in (10, 20):
        x[f"ema_{w}"] = x["close"].ewm(span=w, adjust=False).mean()

    # RSI
    x["rsi_14"] = _rsi(x["close"], period=14)

    # 波动率代理：log_return 的滚动标准差
    for w in (5, 10, 20):
        x[f"vol_{w}"] = x["log_return"].rolling(w).std()

    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    return x


@dataclass
class WindowedData:
    feature_names: List[str]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    y_clip_low: float
    y_clip_high: float


def make_supervised_windows(
    df_feat: pd.DataFrame,
    *,
    window: int = 30,
    target_col: str = "log_return",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    clip_quantile: float = 0.01,
) -> WindowedData:
    """
    预测任务：用过去 window 天特征预测下一天 target_col（默认下一日 log_return）。

    对齐方式：
    - feature at t 只用当天信息
    - label = target_col_{t+1}
    """
    if target_col not in df_feat.columns:
        raise ValueError(f"target_col 不存在：{target_col}，可选列：{list(df_feat.columns)}")

    x = df_feat.copy()
    y = x[target_col].shift(-1)
    x = x.iloc[:-1].copy()
    y = y.iloc[:-1].copy()

    # 特征选择（避免信息泄漏）：
    # - 任何以 future_ 开头的列都依赖未来信息，不能作为输入特征
    # - 对于 target_col=log_return/abs_log_return 等，当日值是可观测的，保留它作为特征没有泄漏
    # - 对于 target_col=future_vol_*，当日 future_vol_* 本身不可观测（依赖未来），因此也会被排除
    feature_names = [c for c in x.columns if not str(c).startswith("future_")]
    X_raw = x[feature_names].to_numpy(dtype=np.float32)  # (N, F)
    y_raw = y.to_numpy(dtype=np.float32)                 # (N,)

    N = X_raw.shape[0]
    if N < window + 10:
        raise ValueError(f"样本量过小：N={N}, window={window}。请扩大日期范围或减小窗口。")

    Xw = []
    yw = []
    for i in range(window - 1, N):
        Xw.append(X_raw[i - window + 1 : i + 1, :])
        yw.append(y_raw[i])
    Xw = np.stack(Xw, axis=0)  # (M, T, F)
    yw = np.asarray(yw, dtype=np.float32)  # (M,)

    M = Xw.shape[0]
    train_end = int(M * train_ratio)
    val_end = int(M * (train_ratio + val_ratio))
    train_end = max(train_end, 1)
    val_end = max(val_end, train_end + 1)
    val_end = min(val_end, M - 1)

    X_train, y_train = Xw[:train_end], yw[:train_end]
    X_val, y_val = Xw[train_end:val_end], yw[train_end:val_end]
    X_test, y_test = Xw[val_end:], yw[val_end:]

    # ===== 标签截尾（Winsorize / Clip）=====
    # 只用训练集计算阈值，避免信息泄漏
    if clip_quantile and 0.0 < clip_quantile < 0.5:
        y_clip_low = float(np.quantile(y_train, clip_quantile))
        y_clip_high = float(np.quantile(y_train, 1.0 - clip_quantile))
        y_train = np.clip(y_train, y_clip_low, y_clip_high)
        y_val = np.clip(y_val, y_clip_low, y_clip_high)
        y_test = np.clip(y_test, y_clip_low, y_clip_high)
    else:
        y_clip_low = float("nan")
        y_clip_high = float("nan")

    # 标准化：只用训练集拟合
    x_scaler = StandardScaler()
    x_scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    def scale_X(X: np.ndarray) -> np.ndarray:
        X2 = X.reshape(-1, X.shape[-1])
        X2s = x_scaler.transform(X2)
        return X2s.reshape(X.shape).astype(np.float32)

    X_train_s = scale_X(X_train)
    X_val_s = scale_X(X_val)
    X_test_s = scale_X(X_test)

    y_scaler = StandardScaler()
    y_scaler.fit(y_train.reshape(-1, 1))
    y_train_s = y_scaler.transform(y_train.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_test_s = y_scaler.transform(y_test.reshape(-1, 1)).reshape(-1).astype(np.float32)

    return WindowedData(
        feature_names=feature_names,
        X_train=X_train_s,
        y_train=y_train_s,
        X_val=X_val_s,
        y_val=y_val_s,
        X_test=X_test_s,
        y_test=y_test_s,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        y_clip_low=y_clip_low,
        y_clip_high=y_clip_high,
    )


def naive_baseline_persistence(
    df_feat: pd.DataFrame,
    *,
    window: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    target_col: str = "log_return",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Naive 基线（持久性）：预测 next_target = today's target。
    返回测试集 (y_true_test, y_pred_test)（按窗口后的样本划分）。
    """
    if target_col not in df_feat.columns:
        raise ValueError(f"target_col 不存在：{target_col}")

    y_true = df_feat[target_col].shift(-1).iloc[:-1].to_numpy(dtype=np.float32)
    y_pred = df_feat[target_col].iloc[:-1].to_numpy(dtype=np.float32)

    # 对齐到窗口样本（从 window-1 开始才有样本）
    y_true_w = y_true[window - 1 :]
    y_pred_w = y_pred[window - 1 :]

    M = y_true_w.shape[0]
    train_end = int(M * train_ratio)
    val_end = int(M * (train_ratio + val_ratio))
    val_end = min(max(val_end, train_end + 1), M - 1)

    return y_true_w[val_end:], y_pred_w[val_end:]


def naive_baseline_past_volatility(
    df_feat: pd.DataFrame,
    *,
    window: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    horizon: int = 5,
    return_col: str = "log_return",
    target_col: str = "future_vol_5",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    针对 future_vol_* 的无泄漏基线：
    - 目标：y_true = future_vol_{t+1}（由未来收益率计算，训练时可得）
    - 预测：用“过去 horizon 日实现波动率”作为预测（past_vol_horizon_t）

    注意：不能用 df_feat[target_col] 作为输入，因为它依赖未来信息（不可观测）。
    """
    if return_col not in df_feat.columns:
        raise ValueError(f"缺少收益率列 {return_col}，无法构造波动基线")
    if target_col not in df_feat.columns:
        raise ValueError(f"缺少目标列 {target_col}")

    # y_true 与窗口样本对齐：同 naive_baseline_persistence 的切法
    y_true = df_feat[target_col].shift(-1).iloc[:-1].to_numpy(dtype=np.float32)
    # past vol: rolling std of past returns up to t
    past_vol = df_feat[return_col].rolling(horizon).std().iloc[:-1].to_numpy(dtype=np.float32)
    y_pred = past_vol

    # 对齐到窗口样本（从 window-1 开始才有样本）
    y_true_w = y_true[window - 1 :]
    y_pred_w = y_pred[window - 1 :]

    M = y_true_w.shape[0]
    train_end = int(M * train_ratio)
    val_end = int(M * (train_ratio + val_ratio))
    val_end = min(max(val_end, train_end + 1), M - 1)

    return y_true_w[val_end:], y_pred_w[val_end:]



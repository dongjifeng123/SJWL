# 股市趋势预测（神经网络）实验工程（可复现）

本工程用于完成大作业的**实验部分**：自动获取股票日度数据（Yahoo Finance）、完成预处理与特征工程、训练神经网络模型（至少 LSTM；可选 Transformer-LSTM）、做简单超参搜索、输出≥3项评估指标，并对比基线进行**统计显著性分析**。

---

## 1. 环境准备

### 1.1 Python 版本
- 建议 **Python 3.10+**（3.9 也可）

### 1.2 安装依赖

在工作区根目录（`/home/djf/SJWL`）执行：

```bash
cd /home/djf/SJWL
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

---

## 2. 一键跑通（推荐）

默认任务：**预测下一交易日的对数收益率**（回归），并输出 MAE / RMSE / MAPE / 方向准确率等指标，以及显著性检验结果。

```bash
cd /home/djf/SJWL
source .venv/bin/activate

# 以 AAPL 为例（可改成 000001.SS、600519.SS 等）
python scripts/run_experiment.py --ticker AAPL --start 2015-01-01 --end 2025-01-01 --model lstm
```

### 2.1 如果 yfinance 由于网络/限流失败（推荐用离线数据）

本工程支持**不更换实验流程**的前提下，改用你本地已下载的数据：

#### 方案A：你自己准备单只股票 CSV（完全离线）

CSV 至少包含：`Date,Open,High,Low,Close,Volume`（列名大小写/空格差异可兼容）。

```bash
python scripts/run_experiment.py --csv_path /path/to/AAPL.csv --ticker AAPL --start 2015-01-01 --end 2025-01-01 --model lstm
```

#### 方案B：Kaggle “Huge Stock Market Dataset”（离线）

下载并解压后目录通常是：

- `<kaggle_dir>/Stocks/aapl.us.txt`
- `<kaggle_dir>/ETFs/spy.us.txt`

运行示例（股票）：

```bash
python scripts/run_experiment.py --kaggle_dir /path/to/price-volume-data-for-all-us-stocks-etfs --kaggle_kind stocks --ticker AAPL --start 2015-01-01 --end 2025-01-01 --model lstm
```

运行完成后会生成：
- `outputs/<ticker>/<timestamp>/metrics.json`：测试集指标
- `outputs/<ticker>/<timestamp>/predictions.csv`：预测与真实值
- `outputs/<ticker>/<timestamp>/significance.json`：显著性检验（p 值等）
- `outputs/<ticker>/<timestamp>/config.json`：本次实验配置（可复现）

---

## 3. 模型选择

### 3.1 LSTM（必须项，默认）
```bash
python scripts/run_experiment.py --ticker AAPL --model lstm
```

### 3.2 Transformer-LSTM（可选对比）
```bash
python scripts/run_experiment.py --ticker AAPL --model trans_lstm
```

---

## 4. 超参数搜索（可选）

工程内置一个轻量网格搜索（不会太慢，适合课程作业）：

```bash
python scripts/tune.py --ticker AAPL --model lstm --max_trials 12
```

同样支持离线数据（示例：Kaggle 目录）：

```bash
python scripts/tune.py --kaggle_dir /path/to/price-volume-data-for-all-us-stocks-etfs --kaggle_kind stocks --ticker AAPL --model lstm --max_trials 12
```

会输出最优配置，并将最佳 trial 的结果保存到 `outputs/.../tuning_summary.json`。

---

## 5. 数据集与特征说明（写进附录用）

### 5.1 数据来源
- **Yahoo Finance**（通过 `yfinance` 拉取）

### 5.2 时间范围
- 由命令行参数 `--start/--end` 指定（默认：2015-01-01 至 2025-01-01）

### 5.3 原始字段
- Open / High / Low / Close / Adj Close / Volume（日度）

### 5.4 特征工程（示例）
- 对数收益率：`log_return = log(Close_t / Close_{t-1})`
- 波动率代理：滚动窗口标准差（如 5/10/20）
- 技术指标：移动平均、EMA、RSI、成交量变化率等

### 5.5 预处理
- 缺失值：前向填充 + 丢弃仍缺失的开头行
- 标准化：仅用训练集拟合 `StandardScaler`，再应用到验证/测试
- 划分：按时间顺序 `train/val/test`（默认 70%/15%/15%）

---

## 6. 显著性分析（满足“统计显著性分析”要求）

默认对比基线：
- **Naive**：下一日预测 = 当日真实值（持久性预测）

统计检验输出（见 `significance.json`）：
- 配对 t 检验（误差序列差值）
- Wilcoxon 符号秩检验（非参数）
- Diebold-Mariano（DM）检验（预测误差差异的时间序列检验）

---

## 7. 常见问题

### 7.1 无法联网 / yfinance 拉取失败怎么办？
你可以先在有网环境跑一次生成 `data/raw/<ticker>.csv`，之后离线会自动复用本地缓存。

---

## 8. 目录结构

```
SJWL/
  data/
    raw/                 # 缓存的原始CSV
    processed/           # 预处理后的数据（可选输出）
  outputs/               # 训练输出（指标/预测/配置/显著性分析）
  scripts/
    run_experiment.py    # 一键实验入口
    tune.py              # 简单超参搜索
  src/
    data.py              # 下载、清洗、特征工程、窗口化
    models.py            # LSTM & Transformer-LSTM
    train.py             # 训练循环、早停
    metrics.py           # 指标
    stats_tests.py       # 显著性检验（t/Wilcoxon/DM）
    utils.py             # 复现性/保存加载
  requirements.txt
```



#!/usr/bin/env bash
set -euo pipefail

# 复现“20260110_210549”那次的主要超参（w_alpha=4, lr=1e-3, 训练300轮）
# 注意：当前代码已修复信息泄漏（不会把 future_* 特征作为输入），并使用更合理的无泄漏 baseline，
# 因此数值结果可能与当次输出不完全一致，但更适合写入论文。

cd /home/djf/SJWL

python scripts/run_experiment.py \
  --device cpu \
  --kaggle_dir /home/djf/SJWL/archive \
  --kaggle_kind stocks \
  --ticker AAPL \
  --start 2015-01-01 --end 2025-01-01 \
  --model lstm \
  --target future_vol_5 \
  --loss_type wmse --w_alpha 4.0 \
  --lr 0.001 \
  --max_epochs 300 --patience 0 --min_epochs 20



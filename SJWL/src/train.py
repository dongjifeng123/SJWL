from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainResult:
    best_val_loss: float
    epochs_ran: int


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 50,
    patience: int = 8,
    min_epochs: int = 0,
    loss_type: str = "huber",
    huber_beta: float = 1.0,
    w_alpha: float = 2.0,
) -> Tuple[nn.Module, TrainResult, Dict[str, list]]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def compute_loss(pred: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        if loss_type == "mse":
            return torch.mean((pred - yb) ** 2)
        if loss_type in {"huber", "smoothl1"}:
            # SmoothL1 == Huber（beta 为转折点，注意是在“标准化后的 y”尺度上）
            return nn.functional.smooth_l1_loss(pred, yb, beta=huber_beta)
        if loss_type == "wmse":
            # 对“高波动（高 y）”样本加权，缓解预测振幅被压缩的问题：
            # 使用标准化后的 yb 计算权重：w = 1 + w_alpha * relu(yb)
            # - 低于均值（yb<0）的样本权重接近 1
            # - 高于均值的样本权重更大，推动模型拟合高波动区
            if w_alpha < 0:
                raise ValueError("w_alpha must be >= 0")
            w = 1.0 + float(w_alpha) * torch.relu(yb)
            return torch.mean(w * (pred - yb) ** 2)
        raise ValueError("loss_type must be one of: mse/huber/wmse")

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}/{max_epochs} [train]", leave=False):
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = compute_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, desc=f"epoch {epoch}/{max_epochs} [val]", leave=False):
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                # 验证集用同样损失做对比（wmse 同样会强调高波动）
                loss = compute_loss(pred, yb)
                val_losses.append(loss.item())

        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(tr)
        history["val_loss"].append(va)

        if va < best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            # patience<=0 表示关闭早停（强制训练到 max_epochs）
            if patience > 0 and epoch >= max(min_epochs, 1) and bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, TrainResult(best_val_loss=best_val, epochs_ran=len(history["val_loss"])), history



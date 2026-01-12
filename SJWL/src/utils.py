import json
import os
import random
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_torch_deterministic(deterministic: bool = True) -> None:
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            # 兼容新显卡架构：如果当前 GPU 的 compute capability 不在 PyTorch 编译支持列表里，自动回退到 CPU
            try:
                major, minor = torch.cuda.get_device_capability(0)
                need = f"sm_{major}{minor}"
                supported = set(torch.cuda.get_arch_list())  # e.g. {"sm_80","sm_86",...}
                if need not in supported:
                    return torch.device("cpu")
                return torch.device("cuda")
            except Exception:
                # 保守策略：探测失败就用 CPU，保证能跑通作业实验
                return torch.device("cpu")
        return torch.device("cpu")
    return torch.device(device)


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return to_jsonable(asdict(x))
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)


def save_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



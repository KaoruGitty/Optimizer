"""
ユーティリティ関数群。

乱数 seed 固定、デバイス選択、Optimizer 生成、パラメータ flatten、
保存先ディレクトリ自動生成などを提供する。
"""

from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import DatasetName, ExperimentConfig, OptimizerConfig, OptimizerName

logger = logging.getLogger(__name__)


def get_ram_usage_mb() -> float:
    """
    現在プロセスの RSS メモリ使用量 [MB] を返す。

    psutil が無い環境では resource モジュールにフォールバックする。
    """
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / (1024 * 1024)
        return usage / 1024


# ---------------------------------------------------------------------------
# 再現性
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """
    乱数 seed を固定して実験の再現性を確保する。

    Parameters
    ----------
    seed : int
        乱数 seed 値。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # cuDNN の決定論的動作（速度は若干低下）
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "auto") -> torch.device:
    """
    使用デバイスを返す。

    Parameters
    ----------
    device_str : str
        "auto" の場合 CUDA が利用可能なら GPU、なければ CPU。

    Returns
    -------
    torch.device
    """
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


# ---------------------------------------------------------------------------
# ディレクトリ
# ---------------------------------------------------------------------------
def ensure_dirs(*paths: Path) -> None:
    """指定パスを再帰的に作成する（既存なら何もしない）。"""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# データローダ
# ---------------------------------------------------------------------------
def get_dataloader(
    dataset_name: DatasetName,
    data_root: str,
    batch_size: int,
    num_workers: int = 2,
    train: bool = True,
) -> DataLoader:
    """
    データセット名から DataLoader を生成する。

    将来 CIFAR-10 / Fashion-MNIST 等をここに追加する。
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    if dataset_name == "mnist":
        ds = datasets.MNIST(
            root=data_root,
            train=train,
            download=True,
            transform=transform,
        )
    else:
        raise ValueError(f"未対応データセット: {dataset_name}")

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
def build_optimizer(
    model: nn.Module,
    opt_cfg: OptimizerConfig,
) -> Optimizer:
    """
    設定から Optimizer インスタンスを生成する。

    Parameters
    ----------
    model : nn.Module
        対象モデル。
    opt_cfg : OptimizerConfig
        Optimizer 設定。

    Returns
    -------
    Optimizer
    """
    params = model.parameters()
    name: OptimizerName = opt_cfg.name

    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=opt_cfg.lr,
            momentum=0.0,
            weight_decay=opt_cfg.weight_decay,
        )
    if name == "momentum":
        return torch.optim.SGD(
            params,
            lr=opt_cfg.lr,
            momentum=opt_cfg.momentum,
            weight_decay=opt_cfg.weight_decay,
        )
    if name == "adam":
        return torch.optim.Adam(
            params,
            lr=opt_cfg.lr,
            betas=opt_cfg.betas,
            eps=opt_cfg.eps,
            weight_decay=opt_cfg.weight_decay,
        )
    raise ValueError(f"未対応 Optimizer: {name}")


def get_current_lr(optimizer: Optimizer) -> float:
    """Optimizer の現在の学習率を返す。"""
    for group in optimizer.param_groups:
        return float(group["lr"])
    return 0.0


# ---------------------------------------------------------------------------
# パラメータ操作
# ---------------------------------------------------------------------------
def flatten_params(model: nn.Module) -> np.ndarray:
    """
    全パラメータを 1 次元 numpy 配列に flatten する。

    Returns
    -------
    np.ndarray
        shape (total_params,)
    """
    parts: List[np.ndarray] = []
    for p in model.parameters():
        parts.append(p.data.detach().cpu().numpy().ravel())
    return np.concatenate(parts)


def flatten_gradients(model: nn.Module) -> np.ndarray:
    """
    全勾配を 1 次元 numpy 配列に flatten する。

    勾配が None のパラメータは 0 で埋める。
    """
    parts: List[np.ndarray] = []
    for p in model.parameters():
        if p.grad is not None:
            parts.append(p.grad.detach().cpu().numpy().ravel())
        else:
            parts.append(np.zeros(p.numel(), dtype=np.float32))
    return np.concatenate(parts)


def get_layer_tensors(
    model: nn.Module,
    attr: str,
) -> Dict[str, np.ndarray]:
    """
    各 Linear 層の指定属性（weight / grad 等）を numpy 配列で取得。

    Parameters
    ----------
    model : nn.Module
        MLP 等 get_named_linear_layers を持つモデル。
    attr : str
        "weight", "bias", "grad_weight", "grad_bias" など。
    """
    result: Dict[str, np.ndarray] = {}
    if not hasattr(model, "get_named_linear_layers"):
        return result

    for name, layer in model.get_named_linear_layers():
        if attr == "weight":
            result[name] = layer.weight.data.detach().cpu().numpy().copy()
        elif attr == "bias" and layer.bias is not None:
            result[name] = layer.bias.data.detach().cpu().numpy().copy()
        elif attr == "grad_weight" and layer.weight.grad is not None:
            result[name] = layer.weight.grad.detach().cpu().numpy().copy()
        elif attr == "grad_bias" and layer.bias is not None and layer.bias.grad is not None:
            result[name] = layer.bias.grad.detach().cpu().numpy().copy()
    return result


def compute_parameter_norm(model: nn.Module) -> float:
    """全パラメータの L2 ノルム。"""
    total = 0.0
    for p in model.parameters():
        total += p.data.norm(2).item() ** 2
    return float(np.sqrt(total))


def compute_gradient_norm(model: nn.Module) -> float:
    """全勾配の L2 ノルム。"""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.norm(2).item() ** 2
    return float(np.sqrt(total))


def snapshot_params(model: nn.Module) -> List[torch.Tensor]:
    """
    現在のパラメータ値を CPU 上のテンソルリストとして保存。

    更新量計算用。
    """
    return [p.data.detach().cpu().clone() for p in model.parameters()]


def compute_update(
    old_params: List[torch.Tensor],
    model: nn.Module,
) -> np.ndarray:
    """
    更新ベクトル Δθ = θ_new - θ_old を flatten して返す。
    """
    parts: List[np.ndarray] = []
    for old, p in zip(old_params, model.parameters()):
        delta = p.data.detach().cpu() - old
        parts.append(delta.numpy().ravel())
    return np.concatenate(parts)


def compute_layer_updates(
    old_params: List[torch.Tensor],
    model: nn.Module,
    layer_names: List[str],
) -> Dict[str, np.ndarray]:
    """
    各 Linear 層の更新量を辞書で返す。
    """
    updates: Dict[str, np.ndarray] = {}
    param_idx = 0
    if not hasattr(model, "get_named_linear_layers"):
        return updates

    for name, layer in model.get_named_linear_layers():
        # weight
        w_old = old_params[param_idx]
        w_new = layer.weight.data.detach().cpu()
        updates[f"{name}_weight"] = (w_new - w_old).numpy()
        param_idx += 1
        # bias
        if layer.bias is not None:
            b_old = old_params[param_idx]
            b_new = layer.bias.data.detach().cpu()
            updates[f"{name}_bias"] = (b_new - b_old).numpy()
            param_idx += 1
    return updates


# ---------------------------------------------------------------------------
# Optimizer 内部状態の抽出
# ---------------------------------------------------------------------------
def extract_optimizer_state(
    optimizer: Optimizer,
    model: nn.Module,
) -> Dict[str, Any]:
    """
    Momentum / Adam の内部状態を flatten して返す。

    Returns
    -------
    Dict[str, Any]
        キー例: "momentum", "adam_m", "adam_v"
        存在しない場合は空辞書。
    """
    state: Dict[str, Any] = {}
    momentum_parts: List[np.ndarray] = []
    m_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []

    for p in model.parameters():
        if p not in optimizer.state:
            continue
        s = optimizer.state[p]
        if "momentum_buffer" in s and s["momentum_buffer"] is not None:
            momentum_parts.append(s["momentum_buffer"].detach().cpu().numpy().ravel())
        if "exp_avg" in s:
            m_parts.append(s["exp_avg"].detach().cpu().numpy().ravel())
        if "exp_avg_sq" in s:
            v_parts.append(s["exp_avg_sq"].detach().cpu().numpy().ravel())

    if momentum_parts:
        state["momentum"] = np.concatenate(momentum_parts)
    if m_parts:
        state["adam_m"] = np.concatenate(m_parts)
    if v_parts:
        state["adam_v"] = np.concatenate(v_parts)
    return state


# ---------------------------------------------------------------------------
# 保存 / 読込
# ---------------------------------------------------------------------------
def save_history(history: Dict[str, Any], path: Path) -> None:
    """履歴辞書を .npz 形式で保存する。"""
    ensure_dirs(path.parent)
    # ネストした dict は JSON 文字列として保存
    serializable: Dict[str, Any] = {}
    layer_keys = ("layer_gradients", "layer_parameters", "layer_updates")
    for key, val in history.items():
        if key in layer_keys:
            # 各 step の dict を JSON 化して object 配列として保存
            serializable[key] = np.array(
                [json.dumps({k: v.tolist() for k, v in step.items()}) for step in val],
                dtype=object,
            )
        elif isinstance(val, list) and len(val) > 0 and isinstance(val[0], np.ndarray):
            serializable[key] = np.array(val)
        else:
            serializable[key] = np.array(val)
    np.savez_compressed(path, **serializable)
    logger.info("履歴を保存: %s", path)


def load_history(path: Path) -> Dict[str, Any]:
    """保存済み履歴を読み込む。"""
    data = np.load(path, allow_pickle=True)
    history: Dict[str, Any] = {}
    layer_keys = ("layer_gradients", "layer_parameters", "layer_updates")
    for key in data.files:
        arr = data[key]
        if key in layer_keys:
            history[key] = [
                {k: np.array(v) for k, v in json.loads(s).items()} for s in arr
            ]
        elif arr.dtype == object:
            history[key] = list(arr)
        else:
            history[key] = arr.tolist()
    return history


def save_config(cfg: ExperimentConfig, path: Path) -> None:
    """実験設定を JSON で保存。"""
    ensure_dirs(path.parent)

    def _serialize(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__dataclass_fields__"):
            return {k: _serialize(v) for k, v in obj.__dict__.items()}
        if isinstance(obj, tuple):
            return list(obj)
        return obj

    with open(path, "w", encoding="utf-8") as f:
        json.dump(_serialize(cfg), f, indent=2, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    """ロギング設定。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

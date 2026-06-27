"""
学習ループと履歴記録。

各 step（または指定間隔）で Loss / Accuracy / 勾配 / パラメータ /
更新ベクトル / Optimizer 内部状態を記録する。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config import ExperimentConfig
from utils import (
    compute_gradient_norm,
    compute_layer_updates,
    compute_parameter_norm,
    compute_update,
    extract_optimizer_state,
    flatten_gradients,
    flatten_params,
    get_current_lr,
    snapshot_params,
)

logger = logging.getLogger(__name__)


def _init_history() -> Dict[str, Any]:
    """
    記録用辞書の初期化。

    将来 Hessian 解析等のフィールドをここに追加する。
    """
    return {
        "steps": [],
        "epoch": [],
        "loss": [],
        "accuracy": [],
        "learning_rate": [],
        "gradient_norm": [],
        "parameter_norm": [],
        # 層別: 各要素は {layer_name: np.ndarray} の dict
        "layer_gradients": [],
        "layer_parameters": [],
        "layer_updates": [],
        # flatten 版
        "flat_parameters": [],
        "flat_gradients": [],
        "flat_updates": [],
        # Optimizer 状態（存在する場合のみ記録）
        "momentum": [],
        "adam_m": [],
        "adam_v": [],
    }


def _should_record(step: int, cfg: ExperimentConfig) -> bool:
    """この step で履歴を記録するか判定。"""
    if step % cfg.train.record_every_n_steps != 0:
        return False
    max_steps = cfg.train.max_recorded_steps
    if max_steps is not None and step >= max_steps:
        return False
    return True


def _record_step(
    history: Dict[str, Any],
    model: nn.Module,
    optimizer: Optimizer,
    old_params: List[torch.Tensor],
    loss_val: float,
    accuracy: float,
    global_step: int,
    epoch: int,
) -> None:
    """
    1 step 分の情報を history に追加する。

    Parameters
    ----------
    history : dict
        記録先辞書。
    model : nn.Module
        学習中モデル。
    optimizer : Optimizer
        Optimizer インスタンス。
    old_params : list
        step 前のパラメータスナップショット。
    loss_val : float
        現在の loss 値。
    accuracy : float
        現在の accuracy（0〜1）。
    global_step : int
        グローバル step 番号。
    epoch : int
        現在の epoch。
    """
    history["steps"].append(global_step)
    history["epoch"].append(epoch)
    history["loss"].append(loss_val)
    history["accuracy"].append(accuracy)
    history["learning_rate"].append(get_current_lr(optimizer))
    history["gradient_norm"].append(compute_gradient_norm(model))
    history["parameter_norm"].append(compute_parameter_norm(model))

    # 層別勾配
    layer_grads: Dict[str, np.ndarray] = {}
    for name, layer in model.get_named_linear_layers():
        if layer.weight.grad is not None:
            layer_grads[f"{name}_weight"] = (
                layer.weight.grad.detach().cpu().numpy().copy()
            )
        if layer.bias is not None and layer.bias.grad is not None:
            layer_grads[f"{name}_bias"] = (
                layer.bias.grad.detach().cpu().numpy().copy()
            )
    history["layer_gradients"].append(layer_grads)

    # 層別パラメータ
    layer_params: Dict[str, np.ndarray] = {}
    for name, layer in model.get_named_linear_layers():
        layer_params[f"{name}_weight"] = (
            layer.weight.data.detach().cpu().numpy().copy()
        )
        if layer.bias is not None:
            layer_params[f"{name}_bias"] = (
                layer.bias.data.detach().cpu().numpy().copy()
            )
    history["layer_parameters"].append(layer_params)

    # 層別更新量
    layer_names = [n for n, _ in model.get_named_linear_layers()]
    history["layer_updates"].append(
        compute_layer_updates(old_params, model, layer_names)
    )

    # flatten
    history["flat_parameters"].append(flatten_params(model))
    history["flat_gradients"].append(flatten_gradients(model))
    history["flat_updates"].append(compute_update(old_params, model))

    # Optimizer 内部状態
    opt_state = extract_optimizer_state(optimizer, model)
    history["momentum"].append(opt_state.get("momentum"))
    history["adam_m"].append(opt_state.get("adam_m"))
    history["adam_v"].append(opt_state.get("adam_v"))


def train_one_epoch(
    model: nn.Module,
    optimizer: Optimizer,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int,
    history: Dict[str, Any],
    global_step: int,
    cfg: ExperimentConfig,
) -> int:
    """
    1 epoch 分の学習を実行し、履歴を記録する。

    Returns
    -------
    int
        更新後の global_step。
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    for batch_idx, (data, target) in enumerate(dataloader):
        data = data.to(device)
        target = target.to(device)

        # --- step 前スナップショット ---
        old_params = snapshot_params(model)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        # --- メトリクス計算 ---
        with torch.no_grad():
            pred = output.argmax(dim=1)
            correct = (pred == target).sum().item()
            accuracy = correct / target.size(0)
            loss_val = loss.item()

        # --- 履歴記録 ---
        if _should_record(global_step, cfg):
            _record_step(
                history,
                model,
                optimizer,
                old_params,
                loss_val,
                accuracy,
                global_step,
                epoch,
            )

        # --- コンソールログ ---
        if global_step % cfg.train.log_interval == 0:
            logger.info(
                "Epoch %d | Step %d | Loss: %.4f | Acc: %.4f | GradNorm: %.4f",
                epoch,
                global_step,
                loss_val,
                accuracy,
                compute_gradient_norm(model),
            )

        global_step += 1

        # 最大記録 step 数に達したら epoch 内ループを抜ける
        max_steps = cfg.train.max_recorded_steps
        if max_steps is not None and global_step >= max_steps:
            break

    return global_step


def train(
    model: nn.Module,
    optimizer: Optimizer,
    train_loader: DataLoader,
    cfg: ExperimentConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """
    全 epoch の学習を実行し、履歴辞書を返す。

    Parameters
    ----------
    model : nn.Module
        学習対象モデル。
    optimizer : Optimizer
        Optimizer。
    train_loader : DataLoader
        学習データ。
    cfg : ExperimentConfig
        実験設定。
    device : torch.device
        計算デバイス。

    Returns
    -------
    Dict[str, Any]
        記録された履歴辞書。
    """
    history = _init_history()
    global_step = 0

    logger.info(
        "学習開始: epochs=%d, optimizer=%s, lr=%.6f, device=%s",
        cfg.train.epochs,
        cfg.optimizer.name,
        cfg.optimizer.lr,
        device,
    )

    for epoch in range(cfg.train.epochs):
        global_step = train_one_epoch(
            model,
            optimizer,
            train_loader,
            device,
            epoch,
            history,
            global_step,
            cfg,
        )

        max_steps = cfg.train.max_recorded_steps
        if max_steps is not None and global_step >= max_steps:
            logger.info("max_recorded_steps=%d に達したため学習を終了", max_steps)
            break

    logger.info(
        "学習完了: 記録 step 数 = %d",
        len(history["steps"]),
    )
    return history


def reset_model_and_optimizer(
    model: nn.Module,
    optimizer: Optimizer,
) -> None:
    """
    比較実験用: モデルと Optimizer を初期状態にリセット。

    注意: 完全な再現には set_seed + モデル再構築が望ましい。
    本関数は Optimizer 状態のクリアのみ行う。
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()
    optimizer.state.clear()

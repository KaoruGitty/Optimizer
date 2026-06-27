"""
学習ループと履歴記録。

各 step（または指定間隔）で Loss / Accuracy / 勾配 / パラメータ /
更新ベクトル / Optimizer 内部状態を記録する。

heavy データは HistoryStoreWriter 経由でチャンク単位にディスクへ保存し、
RAM から即座に解放する。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config import ExperimentConfig
from history_store import HistoryStoreRef, HistoryStoreWriter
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


def _should_record(step: int, cfg: ExperimentConfig) -> bool:
    """この step で履歴を記録するか判定。"""
    if step % cfg.train.record_every_n_steps != 0:
        return False
    max_steps = cfg.train.max_recorded_steps
    if max_steps is not None and step >= max_steps:
        return False
    return True


def _collect_step_data(
    model: nn.Module,
    optimizer: Optimizer,
    old_params: List[torch.Tensor],
    loss_val: float,
    accuracy: float,
    global_step: int,
    epoch: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    1 step 分のスカラー指標と heavy データを分離して収集する。

    Returns
    -------
    Tuple[dict, dict]
        (scalars, heavy)
    """
    scalars = {
        "steps": global_step,
        "epoch": epoch,
        "loss": loss_val,
        "accuracy": accuracy,
        "learning_rate": get_current_lr(optimizer),
        "gradient_norm": compute_gradient_norm(model),
        "parameter_norm": compute_parameter_norm(model),
    }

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

    layer_params: Dict[str, np.ndarray] = {}
    for name, layer in model.get_named_linear_layers():
        layer_params[f"{name}_weight"] = (
            layer.weight.data.detach().cpu().numpy().copy()
        )
        if layer.bias is not None:
            layer_params[f"{name}_bias"] = (
                layer.bias.data.detach().cpu().numpy().copy()
            )

    layer_names = [n for n, _ in model.get_named_linear_layers()]
    opt_state = extract_optimizer_state(optimizer, model)

    heavy = {
        "layer_gradients": layer_grads,
        "layer_parameters": layer_params,
        "layer_updates": compute_layer_updates(old_params, model, layer_names),
        "flat_parameters": flatten_params(model),
        "flat_gradients": flatten_gradients(model),
        "flat_updates": compute_update(old_params, model),
        "momentum": opt_state.get("momentum"),
        "adam_m": opt_state.get("adam_m"),
        "adam_v": opt_state.get("adam_v"),
    }
    return scalars, heavy


def train_one_epoch(
    model: nn.Module,
    optimizer: Optimizer,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int,
    store_writer: HistoryStoreWriter,
    global_step: int,
    cfg: ExperimentConfig,
) -> int:
    """
    1 epoch 分の学習を実行し、履歴をチャンクストアへ記録する。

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

        old_params = snapshot_params(model)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pred = output.argmax(dim=1)
            correct = (pred == target).sum().item()
            accuracy = correct / target.size(0)
            loss_val = loss.item()

        if _should_record(global_step, cfg):
            scalars, heavy = _collect_step_data(
                model,
                optimizer,
                old_params,
                loss_val,
                accuracy,
                global_step,
                epoch,
            )
            store_writer.append_scalars(scalars)
            store_writer.append_heavy(heavy)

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
    store_writer: HistoryStoreWriter,
) -> HistoryStoreRef:
    """
    全 epoch の学習を実行し、ディスク上の履歴参照を返す。

    Parameters
    ----------
    store_writer : HistoryStoreWriter
        チャンク書き込みライター。

    Returns
    -------
    HistoryStoreRef
        保存済み履歴への参照（RAM に全データは載らない）。
    """
    global_step = 0

    logger.info(
        "学習開始: epochs=%d, optimizer=%s, lr=%.6f, device=%s, chunk_size=%d",
        cfg.train.epochs,
        cfg.optimizer.name,
        cfg.optimizer.lr,
        device,
        cfg.train.chunk_size,
    )

    for epoch in range(cfg.train.epochs):
        global_step = train_one_epoch(
            model,
            optimizer,
            train_loader,
            device,
            epoch,
            store_writer,
            global_step,
            cfg,
        )

        max_steps = cfg.train.max_recorded_steps
        if max_steps is not None and global_step >= max_steps:
            logger.info("max_recorded_steps=%d に達したため学習を終了", max_steps)
            break

    store_ref = store_writer.finalize()
    logger.info("学習完了: 記録 step 数 = %d", store_ref.total_recorded)
    return store_ref

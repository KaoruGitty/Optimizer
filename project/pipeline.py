"""
実験パイプライン — メモリ効率版。

履歴はチャンク単位でディスク保存し、解析・可視化は保存済みデータから逐次読み込む。
Optimizer 比較は 1 つずつ完結させ、RAM を解放してから次へ進む。
"""

from __future__ import annotations

import copy
import gc
import logging
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from analysis import (
    AnalysisResults,
    analyze_history_store,
    load_analysis_results,
    save_analysis_results,
)
from config import ExperimentConfig, OptimizerName
from history_store import HistoryStoreRef, HistoryStoreWriter, load_metrics, open_history_store
from model import build_model
from train import train
from utils import (
    build_optimizer,
    ensure_dirs,
    get_dataloader,
    get_device,
    get_ram_usage_mb,
    save_config,
    set_seed,
)
from visualization import plot_all_analysis, plot_optimizer_comparison

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class ExperimentContext:
    """
    1 回の実験に必要なオブジェクトとパスを保持するコンテナ。
    """

    cfg: ExperimentConfig
    optimizer_name: OptimizerName
    device: torch.device
    exp_name: str
    exp_dir: Path
    plot_dir: Path
    config_path: Path
    model: Optional[nn.Module] = None
    optimizer: Optional[Optimizer] = None
    train_loader: Optional[DataLoader] = None
    store_ref: Optional[HistoryStoreRef] = None
    analysis_results: Optional[AnalysisResults] = field(default=None, repr=False)


def _run_phase(phase_name: str, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """フェーズ実行 + START/END ログ + 処理時間 + RAM 使用量。"""
    ram_start = get_ram_usage_mb()
    logger.info("===== %s START ===== (RAM: %.1f MB)", phase_name, ram_start)
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error(
            "===== %s FAILED (%.1f sec, RAM: %.1f MB) =====",
            phase_name,
            elapsed,
            get_ram_usage_mb(),
        )
        logger.error("Phase '%s' failed: %s", phase_name, exc)
        traceback.print_exc()
        raise
    else:
        elapsed = time.perf_counter() - start
        ram_end = get_ram_usage_mb()
        logger.info("===== %s END =====", phase_name)
        logger.info(
            "%s finished (%.1f sec, RAM: %.1f MB -> %.1f MB)",
            phase_name,
            elapsed,
            ram_start,
            ram_end,
        )
        return result


def _exp_dir(cfg: ExperimentConfig, optimizer_name: OptimizerName) -> Path:
    return cfg.history_dir / f"{optimizer_name}_lr{cfg.optimizer.lr}"


def _prepare_experiment_impl(
    cfg: ExperimentConfig,
    optimizer_name: OptimizerName,
) -> ExperimentContext:
    """データロード + モデル生成。"""
    run_cfg = copy.deepcopy(cfg)
    run_cfg.optimizer.name = optimizer_name

    set_seed(run_cfg.seed)
    device = get_device(run_cfg.device)

    exp_name = f"{optimizer_name}_lr{run_cfg.optimizer.lr}"
    exp_dir = _exp_dir(run_cfg, optimizer_name)
    plot_dir = run_cfg.plots_dir / exp_name
    config_path = exp_dir / "config.json"
    ensure_dirs(plot_dir, exp_dir)

    logger.info(
        "実験準備: optimizer=%s, device=%s, exp_dir=%s",
        optimizer_name,
        device,
        exp_dir,
    )

    train_loader = get_dataloader(
        run_cfg.dataset,
        run_cfg.data_root,
        run_cfg.train.batch_size,
        run_cfg.train.num_workers,
        train=True,
    )
    model = build_model(run_cfg.model).to(device)
    optimizer = build_optimizer(model, run_cfg.optimizer)
    logger.info("モデルパラメータ数: %d", model.count_parameters())

    return ExperimentContext(
        cfg=run_cfg,
        optimizer_name=optimizer_name,
        device=device,
        exp_name=exp_name,
        exp_dir=exp_dir,
        plot_dir=plot_dir,
        config_path=exp_dir / "config.json",
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
    )


def prepare_experiment(
    cfg: ExperimentConfig,
    optimizer_name: OptimizerName,
) -> ExperimentContext:
    """準備フェーズ: データロード・モデル生成・Optimizer 構築。"""
    return _run_phase("PREPARE", _prepare_experiment_impl, cfg, optimizer_name)


def _release_training_resources(ctx: ExperimentContext) -> None:
    """学習後にモデル・データローダを RAM から解放。"""
    ctx.model = None
    ctx.optimizer = None
    ctx.train_loader = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    logger.info("学習リソース解放 (RAM: %.1f MB)", get_ram_usage_mb())


def _run_training_impl(ctx: ExperimentContext) -> HistoryStoreRef:
    """学習 + チャンク保存（RAM に全履歴を保持しない）。"""
    if ctx.model is None or ctx.optimizer is None or ctx.train_loader is None:
        raise RuntimeError("prepare_experiment() を先に実行してください")

    writer = HistoryStoreWriter(ctx.exp_dir, ctx.cfg.train.chunk_size)
    store_ref = train(
        ctx.model,
        ctx.optimizer,
        ctx.train_loader,
        ctx.cfg,
        ctx.device,
        writer,
    )

    if store_ref.total_recorded == 0:
        raise RuntimeError(
            "記録された step が 0 です。"
            "record_every_n_steps や max_recorded_steps を確認してください。"
        )

    save_config(ctx.cfg, ctx.config_path)
    ctx.store_ref = store_ref
    _release_training_resources(ctx)
    logger.info(
        "記録 step=%d, chunks=%d, chunk_size=%d",
        store_ref.total_recorded,
        store_ref.num_chunks,
        store_ref.chunk_size,
    )
    return store_ref


def run_training(ctx: ExperimentContext) -> HistoryStoreRef:
    """
    学習フェーズ: チャンク単位でディスク保存し、HistoryStoreRef を返す。

    学習後はモデル等を RAM から解放する。
    """
    return _run_phase("TRAIN", _run_training_impl, ctx)


def _run_analysis_impl(ctx: ExperimentContext) -> AnalysisResults:
    """保存済みチャンクから IncrementalPCA 解析。"""
    if ctx.store_ref is None:
        if ctx.exp_dir.exists() and (ctx.exp_dir / "manifest.json").exists():
            ctx.store_ref = open_history_store(ctx.exp_dir)
        else:
            raise RuntimeError("run_training() を先に実行するか、exp_dir を確認してください")

    results = analyze_history_store(ctx.store_ref, ctx.cfg.analysis)
    save_analysis_results(results, ctx.store_ref.analysis_path)
    ctx.analysis_results = results
    gc.collect()
    return results


def run_analysis(ctx: ExperimentContext) -> AnalysisResults:
    """
    解析フェーズ: 保存済みチャンクを逐次読み込み PCA / 多様体学習。

    結果は exp_dir/analysis_results.npz にも保存される。
    """
    return _run_phase("ANALYSIS", _run_analysis_impl, ctx)


def _run_visualization_impl(ctx: ExperimentContext) -> None:
    """解析結果 + metrics のみで可視化（heavy 履歴は読み込まない）。"""
    if ctx.store_ref is None:
        ctx.store_ref = open_history_store(ctx.exp_dir)

    if ctx.analysis_results is None:
        analysis_path = ctx.store_ref.analysis_path
        if not analysis_path.exists():
            raise RuntimeError("run_analysis() を先に実行してください")
        ctx.analysis_results = load_analysis_results(analysis_path)

    metrics = load_metrics(ctx.store_ref.metrics_path)
    label = f"({ctx.optimizer_name.upper()})"
    plot_all_analysis(
        ctx.analysis_results,
        metrics,
        ctx.plot_dir,
        prefix="",
        label=label,
    )
    logger.info("図の保存先: %s", ctx.plot_dir)


def run_visualization(ctx: ExperimentContext) -> None:
    """
    可視化フェーズ: Analysis 結果とスカラー metrics のみ使用。

    Parameters
    ----------
    ctx : ExperimentContext
        store_ref と analysis_results（またはディスク上の保存済み）を参照。
    """
    _run_phase("VISUALIZATION", _run_visualization_impl, ctx)


def _release_experiment(ctx: ExperimentContext) -> None:
    """1 Optimizer 実験完了後の RAM 解放。"""
    ctx.store_ref = None
    ctx.analysis_results = None
    gc.collect()
    logger.info("実験コンテキスト解放 (RAM: %.1f MB)", get_ram_usage_mb())


def run_single_experiment(
    cfg: ExperimentConfig,
    optimizer_name: OptimizerName,
) -> ExperimentContext:
    """
    1 Optimizer の全フェーズを順に実行（一括実行用）。

    Returns
    -------
    ExperimentContext
        完了した実験コンテキスト（store_ref は解放済み）。
    """
    ctx = prepare_experiment(cfg, optimizer_name)
    run_training(ctx)
    run_analysis(ctx)
    run_visualization(ctx)
    logger.info("=== 実験完了: %s ===", optimizer_name)
    _release_experiment(ctx)
    return ctx


def _load_comparison_data(
    cfg: ExperimentConfig,
) -> tuple[Dict[str, Dict], Dict[str, AnalysisResults]]:
    """比較プロット用に各 Optimizer の metrics / 解析結果をディスクから読み込む。"""
    all_metrics: Dict[str, Dict] = {}
    all_pca_results: Dict[str, AnalysisResults] = {}

    for opt_name in cfg.comparison_optimizers:
        exp_dir = _exp_dir(cfg, opt_name)
        metrics_path = exp_dir / "metrics.npz"
        analysis_path = exp_dir / "analysis_results.npz"
        if not metrics_path.exists() or not analysis_path.exists():
            logger.warning("スキップ（未実行）: %s", opt_name)
            continue
        all_metrics[opt_name] = load_metrics(metrics_path)
        all_pca_results[opt_name] = load_analysis_results(analysis_path)

    return all_metrics, all_pca_results


def _run_comparison_visualization_impl(cfg: ExperimentConfig, comparison_dir: Path) -> None:
    all_metrics, all_pca_results = _load_comparison_data(cfg)
    if len(all_metrics) < 2:
        raise RuntimeError("比較可能な Optimizer が 2 未満です")
    plot_optimizer_comparison(all_metrics, all_pca_results, comparison_dir)
    logger.info("比較プロット保存先: %s", comparison_dir)


def run_comparison_visualization(cfg: ExperimentConfig) -> None:
    """比較可視化: 各 Optimizer の保存済み結果のみ読み込む。"""
    comparison_dir = cfg.plots_dir / "comparison"
    ensure_dirs(comparison_dir)
    _run_phase(
        "COMPARISON VISUALIZATION",
        _run_comparison_visualization_impl,
        cfg,
        comparison_dir,
    )


def run_comparison(cfg: ExperimentConfig) -> None:
    """
    SGD / Momentum / Adam を 1 つずつ完結実行し、最後に比較プロットを生成。

    各 Optimizer 完了後に RAM を解放してから次へ進む。
    """
    succeeded = 0
    for opt_name in cfg.comparison_optimizers:
        try:
            run_single_experiment(cfg, opt_name)
            succeeded += 1
        except Exception as exc:
            logger.error(
                "Optimizer '%s' の実験が失敗（フェーズログを確認）: %s",
                opt_name,
                exc,
            )
            continue

    if succeeded < 2:
        logger.warning("比較可能な実験が 2 未満のため比較プロットをスキップ")
        return

    try:
        run_comparison_visualization(cfg)
    except Exception as exc:
        logger.error("比較可視化フェーズが失敗: %s", exc)
        raise

    logger.info("比較実験完了")

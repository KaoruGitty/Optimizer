"""
オプティマイザ軌跡の多様体解析 — エントリポイント。

Google Colab からの実行例:
    !git clone <repo_url>
    %cd project
    !pip install -r requirements.txt
    !python main.py

単一 Optimizer 実験:
    config.optimizer.name = "adam"  # config.py で変更
    python main.py

比較実験（デフォルト）:
    config.run_comparison = True
    python main.py
"""

from __future__ import annotations

import copy
import logging
import sys
import traceback
from pathlib import Path
from typing import Dict, Tuple

from analysis import AnalysisResults, analyze_history
from config import ExperimentConfig, OptimizerName, config
from model import build_model
from train import train
from utils import (
    build_optimizer,
    ensure_dirs,
    get_dataloader,
    get_device,
    save_config,
    save_history,
    set_seed,
    setup_logging,
)
from visualization import plot_all_analysis, plot_optimizer_comparison

logger = logging.getLogger(__name__)


def run_single_experiment(
    cfg: ExperimentConfig,
    optimizer_name: OptimizerName,
) -> Tuple[dict, AnalysisResults]:
    """
    1 つの Optimizer で学習 → 解析 → 可視化を実行する。

    Parameters
    ----------
    cfg : ExperimentConfig
        実験設定（optimizer.name は上書きされる）。
    optimizer_name : OptimizerName
        使用する Optimizer 名。

    Returns
    -------
    Tuple[dict, AnalysisResults]
        (history, analysis_results)
    """
    # 設定のディープコピー（比較実験で設定が汚染されないように）
    run_cfg = copy.deepcopy(cfg)
    run_cfg.optimizer.name = optimizer_name

    # 再現性: 各 Optimizer 実験前に seed を固定
    set_seed(run_cfg.seed)

    device = get_device(run_cfg.device)
    logger.info("=== 実験開始: optimizer=%s, device=%s ===", optimizer_name, device)

    # 保存先
    exp_name = f"{optimizer_name}_lr{run_cfg.optimizer.lr}"
    plot_dir = run_cfg.plots_dir / exp_name
    history_path = run_cfg.history_dir / f"{exp_name}.npz"
    ensure_dirs(plot_dir, run_cfg.history_dir)

    try:
        # --- データ ---
        train_loader = get_dataloader(
            run_cfg.dataset,
            run_cfg.data_root,
            run_cfg.train.batch_size,
            run_cfg.train.num_workers,
            train=True,
        )

        # --- モデル & Optimizer ---
        model = build_model(run_cfg.model).to(device)
        optimizer = build_optimizer(model, run_cfg.optimizer)

        logger.info(
            "モデルパラメータ数: %d",
            model.count_parameters(),
        )

        # --- 学習 ---
        history = train(model, optimizer, train_loader, run_cfg, device)

        if len(history["steps"]) == 0:
            raise RuntimeError(
                "記録された step が 0 です。"
                "record_every_n_steps や max_recorded_steps を確認してください。"
            )

        # --- 履歴保存 ---
        save_history(history, history_path)
        save_config(run_cfg, run_cfg.history_dir / f"{exp_name}_config.json")

        # --- 解析 ---
        analysis_results = analyze_history(history, run_cfg.analysis)

        # --- 可視化 ---
        plot_all_analysis(
            analysis_results,
            history,
            plot_dir,
            prefix="",
            label=f"({optimizer_name.upper()})",
        )

        logger.info("=== 実験完了: %s ===", optimizer_name)
        return history, analysis_results

    except Exception as exc:
        logger.error("実験中にエラー: %s", exc)
        traceback.print_exc()
        raise


def run_comparison(cfg: ExperimentConfig) -> None:
    """
    SGD / Momentum / Adam の比較実験を実行する。
    """
    all_histories: Dict[str, dict] = {}
    all_pca_results: Dict[str, AnalysisResults] = {}

    comparison_dir = cfg.plots_dir / "comparison"
    ensure_dirs(comparison_dir)

    for opt_name in cfg.comparison_optimizers:
        try:
            history, results = run_single_experiment(cfg, opt_name)
            all_histories[opt_name] = history
            all_pca_results[opt_name] = results
        except Exception as exc:
            logger.error("Optimizer '%s' の実験が失敗: %s", opt_name, exc)
            continue

    if len(all_histories) < 2:
        logger.warning("比較可能な実験が 2 未満のため比較プロットをスキップ")
        return

    plot_optimizer_comparison(all_histories, all_pca_results, comparison_dir)
    logger.info("比較実験完了。結果: %s", comparison_dir)


def main() -> None:
    """メイン実行関数。"""
    setup_logging()
    cfg = config

    # 保存先ディレクトリを自動生成
    ensure_dirs(cfg.results_dir, cfg.plots_dir, cfg.history_dir)

    logger.info("プロジェクトルート: %s", cfg.project_root)
    logger.info("結果保存先: %s", cfg.results_dir)

    try:
        if cfg.run_comparison:
            logger.info("比較実験モード: %s", cfg.comparison_optimizers)
            run_comparison(cfg)
        else:
            opt_name = cfg.optimizer.name
            logger.info("単一 Optimizer 実験: %s", opt_name)
            run_single_experiment(cfg, opt_name)

        logger.info("全処理完了。")

    except KeyboardInterrupt:
        logger.info("ユーザーにより中断されました。")
        sys.exit(0)
    except Exception as exc:
        logger.error("致命的エラー: %s", exc)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

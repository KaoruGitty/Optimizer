"""
オプティマイザ軌跡の多様体解析 — エントリポイント。

一括実行:
    python main.py

Notebook から段階実行:
    from pipeline import prepare_experiment, run_training, run_analysis, run_visualization

    ctx = prepare_experiment(config, "sgd")
    run_training(ctx)        # チャンク保存 + RAM 解放
    run_analysis(ctx)        # ディスクから逐次解析
    run_visualization(ctx)   # Analysis 結果 + metrics のみ使用
"""

from __future__ import annotations

import logging
import sys
import traceback

from config import config
from pipeline import run_comparison, run_single_experiment
from utils import ensure_dirs, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    cfg = config
    ensure_dirs(cfg.results_dir, cfg.plots_dir, cfg.history_dir)

    logger.info("プロジェクトルート: %s", cfg.project_root)
    logger.info("chunk_size=%d", cfg.train.chunk_size)

    try:
        if cfg.run_comparison:
            run_comparison(cfg)
        else:
            run_single_experiment(cfg, cfg.optimizer.name)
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

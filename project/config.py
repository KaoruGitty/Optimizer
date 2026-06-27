"""
実験設定を一元管理するモジュール。

config 変数を変更するだけで Optimizer・多様体学習手法・記録間隔などを
切り替えられるように設計している。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

# ---------------------------------------------------------------------------
# 型エイリアス（将来の拡張用）
# ---------------------------------------------------------------------------
OptimizerName = Literal["sgd", "momentum", "adam"]
ManifoldMethod = Literal["isomap", "lle", "tsne"]
DatasetName = Literal["mnist"]  # 将来: cifar10, fashion_mnist など


@dataclass
class ModelConfig:
    """モデルアーキテクチャ設定。"""

    input_dim: int = 784
    hidden_dims: tuple[int, ...] = (128, 64)
    output_dim: int = 10
    activation: str = "relu"


@dataclass
class OptimizerConfig:
    """Optimizer ハイパーパラメータ。"""

    name: OptimizerName = "sgd"
    lr: float = 0.01
    # SGD / Momentum
    momentum: float = 0.9
    weight_decay: float = 0.0
    # Adam
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class TrainConfig:
    """学習ループ設定。"""

    epochs: int = 5
    batch_size: int = 128
    num_workers: int = 2
    # 何 step ごとに履歴を記録するか（1 = 毎 step）
    record_every_n_steps: int = 1
    # 記録する最大 step 数（None = 制限なし）
    max_recorded_steps: Optional[int] = None
    log_interval: int = 100  # コンソール出力間隔
    # 履歴をディスクへ書き出すチャンクサイズ（記録 step 数ベース）
    chunk_size: int = 100


@dataclass
class AnalysisConfig:
    """PCA / 多様体学習の設定。"""

    # PCA で保持する主成分数（None = 全成分）
    n_pca_components: Optional[int] = 50
    # 多様体学習を実行するか
    run_manifold: bool = True
    manifold_method: ManifoldMethod = "isomap"
    # 多様体学習の入力次元（高次元の場合は PCA 後に適用）
    manifold_n_components: int = 2
    # t-SNE 用
    tsne_perplexity: float = 30.0
    tsne_n_iter: int = 1000
    # Isomap / LLE 用近傍数
    n_neighbors: int = 10
    random_state: int = 42


@dataclass
class ExperimentConfig:
    """実験全体の設定。"""

    # --- 再現性 ---
    seed: int = 42

    # --- データ ---
    dataset: DatasetName = "mnist"
    data_root: str = "./data"

    # --- サブ設定 ---
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    # --- パス ---
    project_root: Path = field(default_factory=lambda: Path(__file__).parent)
    results_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results"
    )
    plots_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results" / "plots"
    )
    history_dir: Path = field(
        default_factory=lambda: Path(__file__).parent / "results" / "saved_history"
    )

    # --- 比較実験 ---
    # True にすると SGD / Momentum / Adam を連続実行して比較
    run_comparison: bool = True
    comparison_optimizers: tuple[OptimizerName, ...] = ("sgd", "momentum", "adam")

    # --- デバイス ---
    device: str = "auto"  # "auto" | "cuda" | "cpu"


# ---------------------------------------------------------------------------
# グローバル設定インスタンス（ここを変更して実験を切り替える）
# ---------------------------------------------------------------------------
config = ExperimentConfig()

# Optimizer を切り替える場合は以下を変更:
# config.optimizer.name = "sgd"      # "sgd" | "momentum" | "adam"
# config.optimizer.lr = 0.01

# 多様体学習を切り替える場合:
# config.analysis.manifold_method = "isomap"  # "isomap" | "lle" | "tsne"

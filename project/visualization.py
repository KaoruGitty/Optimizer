"""
解析結果の可視化。

PCA 寄与率、主成分散布図・軌跡図、多様体埋め込み、
Optimizer 比較プロットなどを生成する。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from analysis import AnalysisResults, ManifoldResult, PCAResult
from config import ManifoldMethod
from utils import ensure_dirs

logger = logging.getLogger(__name__)

# 日本語フォントが無い環境でも動作するようデフォルト設定
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }
)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    """図をファイルに保存してクローズする。"""
    ensure_dirs(path.parent)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("図を保存: %s", path)


def plot_pca_variance(
    pca_result: PCAResult,
    save_dir: Path,
    prefix: str = "",
) -> None:
    """
    PCA 寄与率プロット（個別 + 累積）を描画・保存する。

    Parameters
    ----------
    pca_result : PCAResult
        PCA 解析結果。
    save_dir : Path
        保存先ディレクトリ。
    prefix : str
        ファイル名プレフィックス（optimizer 名等）。
    """
    name = pca_result.name
    n_show = min(20, pca_result.n_components)
    components = np.arange(1, n_show + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 個別寄与率
    axes[0].bar(
        components,
        pca_result.explained_variance_ratio[:n_show],
        color="steelblue",
        alpha=0.8,
    )
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_title(f"PC Variance Ratio — {name}")
    axes[0].grid(axis="y", alpha=0.3)

    # 累積寄与率
    axes[1].plot(
        components,
        pca_result.cumulative_variance_ratio[:n_show],
        "o-",
        color="darkorange",
        markersize=4,
    )
    axes[1].axhline(y=0.9, color="gray", linestyle="--", alpha=0.6, label="90%")
    axes[1].axhline(y=0.99, color="gray", linestyle=":", alpha=0.6, label="99%")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Explained Variance")
    axes[1].set_title(f"Cumulative Variance — {name}")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fname = f"{prefix}pca_variance_{name}.png" if prefix else f"pca_variance_{name}.png"
    _save_fig(fig, save_dir / fname)


def plot_pca_scatter(
    pca_result: PCAResult,
    save_dir: Path,
    prefix: str = "",
) -> None:
    """
    主成分空間の散布図・軌跡図を描画する。

    - PC1 vs PC2 散布図
    - PC1 vs PC2 軌跡（時系列で結線）
    - PC1 vs PC3
    - PC2 vs PC3
    """
    t = pca_result.transformed
    name = pca_result.name
    n_comp = t.shape[1]

    if n_comp < 2:
        logger.warning("主成分が 2 未満のため散布図をスキップ: %s", name)
        return

    steps = np.arange(len(t))
    cmap = plt.cm.viridis

    pairs = [(0, 1), (0, 2), (1, 2)]
    pair_labels = [("PC1", "PC2"), ("PC1", "PC3"), ("PC2", "PC3")]

    for (i, j), (lx, ly) in zip(pairs, pair_labels):
        if j >= n_comp:
            continue

        # --- 散布図 ---
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(
            t[:, i],
            t[:, j],
            c=steps,
            cmap=cmap,
            s=8,
            alpha=0.7,
        )
        plt.colorbar(sc, ax=ax, label="Step")
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.set_title(f"{name}: {lx} vs {ly} (scatter)")
        ax.grid(alpha=0.3)
        fname = f"{prefix}pca_scatter_{name}_{lx}_{ly}.png"
        _save_fig(fig, save_dir / fname)

        # --- 軌跡図（PC1-PC2 のみ） ---
        if i == 0 and j == 1:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(t[:, i], t[:, j], "-", color="steelblue", alpha=0.5, linewidth=0.8)
            ax.scatter(
                t[0, i],
                t[0, j],
                c="green",
                s=80,
                zorder=5,
                label="Start",
                edgecolors="black",
            )
            ax.scatter(
                t[-1, i],
                t[-1, j],
                c="red",
                s=80,
                zorder=5,
                label="End",
                edgecolors="black",
            )
            ax.set_xlabel(lx)
            ax.set_ylabel(ly)
            ax.set_title(f"{name}: {lx}-{ly} Trajectory")
            ax.legend()
            ax.grid(alpha=0.3)
            fname = f"{prefix}pca_trajectory_{name}_{lx}_{ly}.png"
            _save_fig(fig, save_dir / fname)


def plot_manifold_embedding(
    manifold_result: ManifoldResult,
    save_dir: Path,
    prefix: str = "",
) -> None:
    """多様体学習の 2D 埋め込みを描画する。"""
    emb = manifold_result.embedding
    steps = np.arange(len(emb))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 散布図
    sc = axes[0].scatter(
        emb[:, 0],
        emb[:, 1],
        c=steps,
        cmap="viridis",
        s=10,
        alpha=0.7,
    )
    plt.colorbar(sc, ax=axes[0], label="Step")
    axes[0].set_xlabel("Dim 1")
    axes[0].set_ylabel("Dim 2")
    axes[0].set_title(
        f"{manifold_result.name}: {manifold_result.method.upper()} embedding"
    )
    axes[0].grid(alpha=0.3)

    # 軌跡
    axes[1].plot(emb[:, 0], emb[:, 1], "-", alpha=0.5, linewidth=0.8)
    axes[1].scatter(
        emb[0, 0],
        emb[0, 1],
        c="green",
        s=80,
        zorder=5,
        label="Start",
        edgecolors="black",
    )
    axes[1].scatter(
        emb[-1, 0],
        emb[-1, 1],
        c="red",
        s=80,
        zorder=5,
        label="End",
        edgecolors="black",
    )
    axes[1].set_xlabel("Dim 1")
    axes[1].set_ylabel("Dim 2")
    axes[1].set_title(f"{manifold_result.name}: {manifold_result.method.upper()} trajectory")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fname = (
        f"{prefix}manifold_{manifold_result.method}_{manifold_result.name}.png"
    )
    _save_fig(fig, save_dir / fname)


def plot_training_curves(
    metrics: Dict,
    save_dir: Path,
    prefix: str = "",
    label: str = "",
) -> None:
    """
    Loss / Accuracy / Gradient Norm / Parameter Norm の学習曲線を描画。

    Parameters
    ----------
    metrics : dict
        load_metrics() で読み込んだスカラー指標。
    """
    steps = metrics["steps"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(steps, metrics["loss"], linewidth=0.8)
    axes[0, 0].set_xlabel("Step")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title(f"Loss {label}")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(steps, metrics["accuracy"], linewidth=0.8, color="green")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_title(f"Accuracy {label}")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(steps, metrics["gradient_norm"], linewidth=0.8, color="red")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Gradient Norm")
    axes[1, 0].set_title(f"Gradient Norm {label}")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(steps, metrics["parameter_norm"], linewidth=0.8, color="purple")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_ylabel("Parameter Norm")
    axes[1, 1].set_title(f"Parameter Norm {label}")
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    fname = f"{prefix}training_curves.png" if prefix else "training_curves.png"
    _save_fig(fig, save_dir / fname)


def plot_all_analysis(
    analysis_results: AnalysisResults,
    metrics: Dict,
    save_dir: Path,
    prefix: str = "",
    label: str = "",
) -> None:
    """
    1 実験分の全解析図を一括生成する。

    Parameters
    ----------
    metrics : dict
        スカラー指標のみ（load_metrics() の戻り値）。
    """
    ensure_dirs(save_dir)

    plot_training_curves(metrics, save_dir, prefix=prefix, label=label)

    for name, pca_result in analysis_results.pca_results.items():
        plot_pca_variance(pca_result, save_dir, prefix=prefix)
        plot_pca_scatter(pca_result, save_dir, prefix=prefix)

    for _, manifold_result in analysis_results.manifold_results.items():
        plot_manifold_embedding(manifold_result, save_dir, prefix=prefix)


# ---------------------------------------------------------------------------
# Optimizer 比較プロット
# ---------------------------------------------------------------------------
def plot_optimizer_comparison(
    all_metrics: Dict[str, Dict],
    all_pca_results: Dict[str, AnalysisResults],
    save_dir: Path,
) -> None:
    """
    複数 Optimizer の結果を同一図上で比較する。

    Parameters
    ----------
    all_metrics : dict
        {optimizer_name: metrics_dict} — load_metrics() の結果。
    all_pca_results : dict
        {optimizer_name: AnalysisResults}
    save_dir : Path
        保存先。
    """
    ensure_dirs(save_dir)
    colors = {"sgd": "blue", "momentum": "orange", "adam": "green"}

    # --- Loss 比較 ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for opt_name, metrics in all_metrics.items():
        ax.plot(
            metrics["steps"],
            metrics["loss"],
            label=opt_name.upper(),
            color=colors.get(opt_name, "gray"),
            linewidth=0.8,
            alpha=0.8,
        )
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_fig(fig, save_dir / "comparison_loss.png")

    # --- Accuracy 比較 ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for opt_name, metrics in all_metrics.items():
        ax.plot(
            metrics["steps"],
            metrics["accuracy"],
            label=opt_name.upper(),
            color=colors.get(opt_name, "gray"),
            linewidth=0.8,
            alpha=0.8,
        )
    ax.set_xlabel("Step")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_fig(fig, save_dir / "comparison_accuracy.png")

    # --- PCA 累積寄与率比較（parameters） ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for opt_name, results in all_pca_results.items():
        if "parameters" not in results.pca_results:
            continue
        pca = results.pca_results["parameters"]
        n_show = min(20, pca.n_components)
        ax.plot(
            np.arange(1, n_show + 1),
            pca.cumulative_variance_ratio[:n_show],
            "o-",
            label=opt_name.upper(),
            color=colors.get(opt_name, "gray"),
            markersize=3,
        )
    ax.axhline(y=0.9, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Cumulative Variance (Parameters) — Optimizer Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_fig(fig, save_dir / "comparison_pca_cumulative_parameters.png")

    # --- PC1-PC2 軌跡比較（parameters / updates） ---
    for target in ("parameters", "updates"):
        fig, ax = plt.subplots(figsize=(7, 6))
        has_data = False
        for opt_name, results in all_pca_results.items():
            if target not in results.pca_results:
                continue
            t = results.pca_results[target].transformed
            if t.shape[1] < 2:
                continue
            ax.plot(
                t[:, 0],
                t[:, 1],
                "-",
                label=opt_name.upper(),
                color=colors.get(opt_name, "gray"),
                alpha=0.6,
                linewidth=0.8,
            )
            has_data = True
        if not has_data:
            plt.close(fig)
            continue
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"PC1-PC2 Trajectory Comparison — {target}")
        ax.legend()
        ax.grid(alpha=0.3)
        _save_fig(fig, save_dir / f"comparison_pca_trajectory_{target}.png")

    # --- 有効次元数の比較（90% 累積寄与率に必要な成分数） ---
    fig, ax = plt.subplots(figsize=(8, 5))
    opt_names: List[str] = []
    eff_dims: List[int] = []
    targets_list: List[str] = []
    bar_colors: List[str] = []

    for opt_name, results in all_pca_results.items():
        for target, pca in results.pca_results.items():
            idx = np.searchsorted(pca.cumulative_variance_ratio, 0.9)
            eff_dim = idx + 1 if idx < len(pca.cumulative_variance_ratio) else pca.n_components
            opt_names.append(opt_name.upper())
            eff_dims.append(eff_dim)
            targets_list.append(target)
            bar_colors.append(colors.get(opt_name, "gray"))

    x = np.arange(len(eff_dims))
    ax.bar(x, eff_dims, color=bar_colors, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{o}\n{t}" for o, t in zip(opt_names, targets_list)],
        fontsize=8,
    )
    ax.set_ylabel("Components for 90% Variance")
    ax.set_title("Effective Dimensionality (90% cumulative variance)")
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, save_dir / "comparison_effective_dimensionality.png")

    logger.info("Optimizer 比較プロットを保存: %s", save_dir)

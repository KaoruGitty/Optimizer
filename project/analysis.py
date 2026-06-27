"""
PCA および多様体学習 (Isomap / LLE / t-SNE) による軌跡解析。

学習終了後にパラメータ履歴・更新ベクトル履歴・勾配履歴に対して
次元削減を適用し、結果を辞書形式で返す。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE

from config import AnalysisConfig, ManifoldMethod

logger = logging.getLogger(__name__)


@dataclass
class PCAResult:
    """PCA 解析結果を保持するデータクラス。"""

    name: str  # "parameters" | "updates" | "gradients"
    transformed: np.ndarray  # (n_steps, n_components)
    explained_variance_ratio: np.ndarray  # (n_components,)
    cumulative_variance_ratio: np.ndarray  # (n_components,)
    n_components: int
    original_dim: int


@dataclass
class ManifoldResult:
    """多様体学習結果。"""

    name: str
    method: ManifoldMethod
    embedding: np.ndarray  # (n_steps, 2)
    n_steps: int


@dataclass
class AnalysisResults:
    """1 実験分の解析結果をまとめたコンテナ。"""

    pca_results: Dict[str, PCAResult] = field(default_factory=dict)
    manifold_results: Dict[str, ManifoldResult] = field(default_factory=dict)


def _stack_history(arr_list: List[np.ndarray]) -> np.ndarray:
    """
    履歴リストを (n_steps, dim) の 2 次元配列にスタックする。
    """
    if not arr_list:
        raise ValueError("履歴が空です。学習が正常に実行されたか確認してください。")
    return np.stack(arr_list, axis=0)


def run_pca(
    data: np.ndarray,
    name: str,
    n_components: Optional[int] = None,
) -> PCAResult:
    """
    指定データに PCA を適用する。

    Parameters
    ----------
    data : np.ndarray
        shape (n_samples, n_features)
    name : str
        解析対象名（parameters / updates / gradients）。
    n_components : int, optional
        主成分数。None の場合は min(n_samples, n_features) まで。

    Returns
    -------
    PCAResult
    """
    n_samples, n_features = data.shape
    max_comp = min(n_samples, n_features)
    if n_components is None:
        n_components = max_comp
    else:
        n_components = min(n_components, max_comp)

    logger.info(
        "PCA [%s]: samples=%d, features=%d, components=%d",
        name,
        n_samples,
        n_features,
        n_components,
    )

    pca = PCA(n_components=n_components, random_state=42)
    transformed = pca.fit_transform(data)
    evr = pca.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    return PCAResult(
        name=name,
        transformed=transformed,
        explained_variance_ratio=evr,
        cumulative_variance_ratio=cumulative,
        n_components=n_components,
        original_dim=n_features,
    )


def run_manifold_learning(
    data: np.ndarray,
    name: str,
    method: ManifoldMethod,
    cfg: AnalysisConfig,
) -> ManifoldResult:
    """
    多様体学習を適用する。

    高次元データの場合、事前に PCA で 50 次元程度に圧縮してから適用する
    （t-SNE / Isomap の計算コストと安定性のため）。

    Parameters
    ----------
    data : np.ndarray
        shape (n_samples, n_features)
    name : str
        解析対象名。
    method : ManifoldMethod
        "isomap" | "lle" | "tsne"
    cfg : AnalysisConfig
        解析設定。

    Returns
    -------
    ManifoldResult
    """
    n_samples = data.shape[0]
    n_features = data.shape[1]

    # 高次元の場合は PCA 前処理
    if n_features > 50:
        pre_pca = PCA(n_components=min(50, n_samples, n_features), random_state=42)
        data = pre_pca.fit_transform(data)
        logger.info(
            "多様体学習前 PCA: %d -> %d 次元",
            n_features,
            data.shape[1],
        )

    n_neighbors = min(cfg.n_neighbors, n_samples - 1)
    if n_neighbors < 2:
        raise ValueError(
            f"サンプル数 ({n_samples}) が少なすぎて多様体学習を実行できません。"
        )

    logger.info(
        "多様体学習 [%s]: method=%s, samples=%d",
        name,
        method,
        n_samples,
    )

    if method == "isomap":
        reducer = Isomap(
            n_components=cfg.manifold_n_components,
            n_neighbors=n_neighbors,
        )
        embedding = reducer.fit_transform(data)
    elif method == "lle":
        reducer = LocallyLinearEmbedding(
            n_components=cfg.manifold_n_components,
            n_neighbors=n_neighbors,
            random_state=cfg.random_state,
        )
        embedding = reducer.fit_transform(data)
    elif method == "tsne":
        perplexity = min(cfg.tsne_perplexity, n_samples - 1)
        reducer = TSNE(
            n_components=cfg.manifold_n_components,
            perplexity=perplexity,
            max_iter=cfg.tsne_n_iter,
            random_state=cfg.random_state,
            init="pca",
            learning_rate="auto",
        )
        embedding = reducer.fit_transform(data)
    else:
        raise ValueError(f"未対応の多様体学習手法: {method}")

    return ManifoldResult(
        name=name,
        method=method,
        embedding=embedding,
        n_steps=n_samples,
    )


def analyze_history(
    history: Dict[str, Any],
    cfg: AnalysisConfig,
) -> AnalysisResults:
    """
    学習履歴に対して PCA と（オプションで）多様体学習を実行する。

    Parameters
    ----------
    history : dict
        train.py が返す履歴辞書。
    cfg : AnalysisConfig
        解析設定。

    Returns
    -------
    AnalysisResults
    """
    results = AnalysisResults()

    # 解析対象: (キー, 表示名)
    targets: List[Tuple[str, str]] = [
        ("flat_parameters", "parameters"),
        ("flat_updates", "updates"),
        ("flat_gradients", "gradients"),
    ]

    for hist_key, display_name in targets:
        if hist_key not in history or len(history[hist_key]) == 0:
            logger.warning("履歴キー '%s' が空のためスキップ", hist_key)
            continue

        data = _stack_history(history[hist_key])

        # PCA
        pca_result = run_pca(data, display_name, cfg.n_pca_components)
        results.pca_results[display_name] = pca_result

        # 多様体学習
        if cfg.run_manifold:
            try:
                manifold_result = run_manifold_learning(
                    data,
                    display_name,
                    cfg.manifold_method,
                    cfg,
                )
                results.manifold_results[display_name] = manifold_result
            except Exception as exc:
                logger.error(
                    "多様体学習 [%s] でエラー: %s",
                    display_name,
                    exc,
                )

    return results

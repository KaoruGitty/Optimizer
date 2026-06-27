"""
PCA および多様体学習 (Isomap / LLE / t-SNE) による軌跡解析。

保存済みチャンクを逐次読み込み、IncrementalPCA で RAM 使用量を抑える。
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE

from config import AnalysisConfig, ManifoldMethod
from history_store import HistoryStoreRef, iter_flat_batches, load_chunk_flat_array

logger = logging.getLogger(__name__)

# history_store の flat キー → 表示名
FLAT_KEY_MAP: Dict[str, str] = {
    "flat_parameters": "parameters",
    "flat_updates": "updates",
    "flat_gradients": "gradients",
}


@dataclass
class PCAResult:
    """PCA 解析結果を保持するデータクラス。"""

    name: str
    transformed: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: np.ndarray
    n_components: int
    original_dim: int


@dataclass
class ManifoldResult:
    """多様体学習結果。"""

    name: str
    method: ManifoldMethod
    embedding: np.ndarray
    n_steps: int


@dataclass
class AnalysisResults:
    """1 実験分の解析結果をまとめたコンテナ。"""

    pca_results: Dict[str, PCAResult] = field(default_factory=dict)
    manifold_results: Dict[str, ManifoldResult] = field(default_factory=dict)


def _peek_feature_dim(store: HistoryStoreRef, hist_key: str) -> int:
    """最初のチャンクから feature 次元数を取得。"""
    for batch in iter_flat_batches(store, hist_key):
        return int(batch.shape[1])
    raise ValueError(f"キー '{hist_key}' のデータが空です")


def _first_batch_size(store: HistoryStoreRef, hist_key: str) -> int:
    """最初のチャンクのサンプル数（IncrementalPCA 制約用）。"""
    first_path = next(store.iter_chunk_paths())
    return load_chunk_flat_array(first_path, hist_key).shape[0]


def run_incremental_pca_from_store(
    store: HistoryStoreRef,
    hist_key: str,
    name: str,
    n_components: Optional[int] = None,
) -> PCAResult:
    """
    チャンクを逐次読み込み IncrementalPCA を適用する。

    全データを RAM に展開せず、fit / transform をチャンク単位で実行。
    transform 結果のみ (n_samples, n_components) を RAM に保持する。
    """
    n_samples = store.total_recorded
    n_features = _peek_feature_dim(store, hist_key)
    first_n = _first_batch_size(store, hist_key)
    max_comp = min(n_samples, n_features, first_n)
    if n_components is None:
        n_components = max_comp
    else:
        n_components = min(n_components, max_comp)

    logger.info(
        "IncrementalPCA [%s]: samples=%d, features=%d, components=%d, chunks=%d",
        name,
        n_samples,
        n_features,
        n_components,
        store.num_chunks,
    )

    batch_size = max(1, min(256, n_samples))
    ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)

    for batch in iter_flat_batches(store, hist_key):
        ipca.partial_fit(batch)

    transformed_parts: List[np.ndarray] = []
    for batch in iter_flat_batches(store, hist_key):
        transformed_parts.append(ipca.transform(batch))
        del batch

    transformed = np.vstack(transformed_parts)
    del transformed_parts
    gc.collect()

    evr = ipca.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    return PCAResult(
        name=name,
        transformed=transformed,
        explained_variance_ratio=evr,
        cumulative_variance_ratio=cumulative,
        n_components=n_components,
        original_dim=n_features,
    )


def _build_manifold_input_from_store(
    store: HistoryStoreRef,
    hist_key: str,
) -> np.ndarray:
    """
    多様体学習用入力をチャンクから構築する。

    高次元の場合は IncrementalPCA で 50 次元に圧縮（従来ロジックと同じ）。
    """
    n_samples = store.total_recorded
    n_features = _peek_feature_dim(store, hist_key)

    if n_features <= 50:
        parts: List[np.ndarray] = []
        for batch in iter_flat_batches(store, hist_key):
            parts.append(batch)
        return np.vstack(parts)

    first_n = _first_batch_size(store, hist_key)
    target_dim = min(50, n_samples, n_features, first_n)
    logger.info("多様体学習前 IncrementalPCA: %d -> %d 次元", n_features, target_dim)

    ipca = IncrementalPCA(
        n_components=target_dim,
        batch_size=max(1, min(256, n_samples)),
    )
    for batch in iter_flat_batches(store, hist_key):
        ipca.partial_fit(batch)

    parts = []
    for batch in iter_flat_batches(store, hist_key):
        parts.append(ipca.transform(batch))
        del batch
    reduced = np.vstack(parts)
    del parts
    gc.collect()
    return reduced


def run_manifold_learning(
    data: np.ndarray,
    name: str,
    method: ManifoldMethod,
    cfg: AnalysisConfig,
) -> ManifoldResult:
    """多様体学習を適用する（入力は既に低次元化済みを想定）。"""
    n_samples = data.shape[0]
    n_neighbors = min(cfg.n_neighbors, n_samples - 1)
    if n_neighbors < 2:
        raise ValueError(
            f"サンプル数 ({n_samples}) が少なすぎて多様体学習を実行できません。"
        )

    logger.info(
        "多様体学習 [%s]: method=%s, samples=%d, input_dim=%d",
        name,
        method,
        n_samples,
        data.shape[1],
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


def analyze_history_store(
    store: HistoryStoreRef,
    cfg: AnalysisConfig,
) -> AnalysisResults:
    """
    保存済みチャンク履歴に対して PCA と多様体学習を実行する。

    Parameters
    ----------
    store : HistoryStoreRef
        ディスク上の履歴参照。
    cfg : AnalysisConfig
        解析設定。

    Returns
    -------
    AnalysisResults
    """
    results = AnalysisResults()

    if store.total_recorded == 0:
        raise ValueError("記録 step 数が 0 です。学習フェーズを確認してください。")

    for hist_key, display_name in FLAT_KEY_MAP.items():
        if store.num_chunks == 0:
            logger.warning("チャンクが空のためスキップ: %s", hist_key)
            continue

        try:
            pca_result = run_incremental_pca_from_store(
                store,
                hist_key,
                display_name,
                cfg.n_pca_components,
            )
            results.pca_results[display_name] = pca_result
        except Exception as exc:
            logger.error("PCA [%s] でエラー: %s", display_name, exc)
            continue

        if cfg.run_manifold:
            try:
                manifold_input = _build_manifold_input_from_store(store, hist_key)
                manifold_result = run_manifold_learning(
                    manifold_input,
                    display_name,
                    cfg.manifold_method,
                    cfg,
                )
                results.manifold_results[display_name] = manifold_result
                del manifold_input
                gc.collect()
            except Exception as exc:
                logger.error("多様体学習 [%s] でエラー: %s", display_name, exc)

    return results


def save_analysis_results(results: AnalysisResults, path: Path) -> None:
    """解析結果を npz 形式で保存（比較プロット用）。"""
    data: Dict[str, np.ndarray] = {}
    for name, pca in results.pca_results.items():
        prefix = f"pca_{name}"
        data[f"{prefix}_transformed"] = pca.transformed
        data[f"{prefix}_evr"] = pca.explained_variance_ratio
        data[f"{prefix}_cumvar"] = pca.cumulative_variance_ratio
        data[f"{prefix}_n_comp"] = np.array([pca.n_components])
        data[f"{prefix}_orig_dim"] = np.array([pca.original_dim])
    for name, mf in results.manifold_results.items():
        prefix = f"mf_{name}_{mf.method}"
        data[f"{prefix}_embedding"] = mf.embedding
        data[f"{prefix}_n_steps"] = np.array([mf.n_steps])
    np.savez_compressed(path, **data)
    logger.info("解析結果を保存: %s", path)


def load_analysis_results(path: Path) -> AnalysisResults:
    """保存済み解析結果を読み込む。"""
    data = np.load(path, allow_pickle=True)
    results = AnalysisResults()

    pca_names = set()
    for key in data.files:
        if key.startswith("pca_") and key.endswith("_transformed"):
            pca_names.add(key[len("pca_") : -len("_transformed")])

    for name in sorted(pca_names):
        prefix = f"pca_{name}"
        evr = data[f"{prefix}_evr"]
        results.pca_results[name] = PCAResult(
            name=name,
            transformed=data[f"{prefix}_transformed"],
            explained_variance_ratio=evr,
            cumulative_variance_ratio=np.cumsum(evr),
            n_components=int(data[f"{prefix}_n_comp"][0]),
            original_dim=int(data[f"{prefix}_orig_dim"][0]),
        )

    mf_names: Dict[str, Tuple[str, str]] = {}
    for key in data.files:
        if key.startswith("mf_") and key.endswith("_embedding"):
            body = key[len("mf_") : -len("_embedding")]
            for method in ("isomap", "lle", "tsne"):
                suffix = f"_{method}"
                if body.endswith(suffix):
                    display_name = body[: -len(suffix)]
                    mf_names[body] = (display_name, method)
                    break

    for body, (name, method) in mf_names.items():
        prefix = f"mf_{body}"
        results.manifold_results[name] = ManifoldResult(
            name=name,
            method=method,  # type: ignore[arg-type]
            embedding=data[f"{prefix}_embedding"],
            n_steps=int(data[f"{prefix}_n_steps"][0]),
        )

    return results


# ---------------------------------------------------------------------------
# 後方互換: 単一 npz 履歴（旧形式）向け
# ---------------------------------------------------------------------------
def analyze_history(
    history: Dict[str, Any],
    cfg: AnalysisConfig,
) -> AnalysisResults:
    """
    メモリ上の履歴辞書に対して PCA / 多様体学習を実行（旧 API）。

    新規コードでは analyze_history_store() を使用すること。
    """
    results = AnalysisResults()

    for hist_key, display_name in FLAT_KEY_MAP.items():
        if hist_key not in history or len(history[hist_key]) == 0:
            logger.warning("履歴キー '%s' が空のためスキップ", hist_key)
            continue

        data = np.stack(history[hist_key], axis=0)
        n_samples, n_features = data.shape
        max_comp = min(n_samples, n_features)
        n_components = cfg.n_pca_components or max_comp
        n_components = min(n_components, max_comp)

        pca = PCA(n_components=n_components, random_state=42)
        transformed = pca.fit_transform(data)
        evr = pca.explained_variance_ratio_
        results.pca_results[display_name] = PCAResult(
            name=display_name,
            transformed=transformed,
            explained_variance_ratio=evr,
            cumulative_variance_ratio=np.cumsum(evr),
            n_components=n_components,
            original_dim=n_features,
        )

        if cfg.run_manifold:
            manifold_data = data
            if n_features > 50:
                pre = PCA(n_components=min(50, n_samples, n_features), random_state=42)
                manifold_data = pre.fit_transform(data)
            try:
                results.manifold_results[display_name] = run_manifold_learning(
                    manifold_data,
                    display_name,
                    cfg.manifold_method,
                    cfg,
                )
            except Exception as exc:
                logger.error("多様体学習 [%s] でエラー: %s", display_name, exc)

    return results

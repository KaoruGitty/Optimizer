"""
履歴のチャンク単位ディスク保存・読み込み。

学習中は最大 chunk_size 分の heavy データのみ RAM に保持し、
フラッシュ後に解放する。スカラー指標は metrics.npz に集約保存する。
"""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from utils import ensure_dirs

logger = logging.getLogger(__name__)

# heavy データ（チャンク npz に保存）
HEAVY_KEYS: Tuple[str, ...] = (
    "layer_gradients",
    "layer_parameters",
    "layer_updates",
    "flat_parameters",
    "flat_gradients",
    "flat_updates",
    "momentum",
    "adam_m",
    "adam_v",
)

# スカラー指標（metrics.npz に保存、RAM 使用量は step 数に対して微小）
SCALAR_KEYS: Tuple[str, ...] = (
    "steps",
    "epoch",
    "loss",
    "accuracy",
    "learning_rate",
    "gradient_norm",
    "parameter_norm",
)

LAYER_JSON_KEYS: Tuple[str, ...] = (
    "layer_gradients",
    "layer_parameters",
    "layer_updates",
)

FLAT_ARRAY_KEYS: Tuple[str, ...] = (
    "flat_parameters",
    "flat_gradients",
    "flat_updates",
)

OPT_STATE_KEYS: Tuple[str, ...] = ("momentum", "adam_m", "adam_v")


@dataclass
class HistoryStoreRef:
    """
    ディスク上の履歴への参照。RAM に全履歴を載せない。

    Attributes
    ----------
    exp_dir : Path
        実験ディレクトリ（例: saved_history/sgd_lr0.01/）。
    metrics_path : Path
        スカラー指標ファイル。
    total_recorded : int
        記録された step 総数。
    num_chunks : int
        保存されたチャンク数。
    chunk_size : int
        チャンクサイズ設定。
    """

    exp_dir: Path
    metrics_path: Path
    total_recorded: int
    num_chunks: int
    chunk_size: int

    @property
    def manifest_path(self) -> Path:
        return self.exp_dir / "manifest.json"

    @property
    def analysis_path(self) -> Path:
        return self.exp_dir / "analysis_results.npz"

    def iter_chunk_paths(self) -> Iterator[Path]:
        """チャンクファイルを順番に yield する。"""
        for i in range(self.num_chunks):
            yield self.exp_dir / f"history_{i:04d}.npz"


def _empty_chunk_buffer() -> Dict[str, Any]:
    """RAM 上のチャンクバッファ初期化。"""
    buf: Dict[str, Any] = {k: [] for k in HEAVY_KEYS}
    return buf


def _empty_scalar_buffer() -> Dict[str, List[Any]]:
    """スカラー指標バッファ初期化。"""
    return {k: [] for k in SCALAR_KEYS}


def _serialize_chunk(history: Dict[str, Any]) -> Dict[str, Any]:
    """チャンク辞書を npz 保存可能な形式へ変換。"""
    serializable: Dict[str, Any] = {}
    for key in LAYER_JSON_KEYS:
        val = history[key]
        serializable[key] = np.array(
            [json.dumps({k: v.tolist() for k, v in step.items()}) for step in val],
            dtype=object,
        )
    for key in FLAT_ARRAY_KEYS:
        arrays = history[key]
        if arrays:
            serializable[key] = np.stack(arrays, axis=0)
    for key in OPT_STATE_KEYS:
        parts: List[np.ndarray] = []
        for item in history[key]:
            if item is None:
                continue
            parts.append(item)
        if parts:
            serializable[key] = np.stack(parts, axis=0)
    return serializable


def _save_chunk_file(history: Dict[str, Any], path: Path) -> None:
    """1 チャンク分を npz 保存。"""
    ensure_dirs(path.parent)
    data = _serialize_chunk(history)
    if not data:
        logger.warning("空チャンクをスキップ: %s", path)
        return
    np.savez_compressed(path, **data)
    logger.info("チャンク保存: %s (%d steps)", path.name, len(history.get("flat_parameters", [])))


def _save_metrics(scalars: Dict[str, List[Any]], path: Path) -> None:
    """スカラー指標を npz 保存。"""
    ensure_dirs(path.parent)
    np.savez_compressed(path, **{k: np.array(v) for k, v in scalars.items()})
    logger.info("metrics 保存: %s (%d steps)", path, len(scalars["steps"]))


def load_metrics(metrics_path: Path) -> Dict[str, Any]:
    """
    スカラー指標のみ読み込む（可視化用、RAM 軽量）。

    Returns
    -------
    dict
        steps, loss, accuracy 等の 1 次元配列。
    """
    data = np.load(metrics_path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_manifest(exp_dir: Path) -> Dict[str, Any]:
    """manifest.json を読み込む。"""
    with open(exp_dir / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def open_history_store(exp_dir: Path) -> HistoryStoreRef:
    """
    既存の実験ディレクトリから HistoryStoreRef を復元する。

    Notebook で解析フェーズのみ再実行する場合に使用。
    """
    manifest = load_manifest(exp_dir)
    return HistoryStoreRef(
        exp_dir=exp_dir,
        metrics_path=exp_dir / "metrics.npz",
        total_recorded=manifest["total_recorded"],
        num_chunks=manifest["num_chunks"],
        chunk_size=manifest["chunk_size"],
    )


class HistoryStoreWriter:
    """
    学習中の履歴をチャンク単位でディスクへ書き出すライター。

    chunk_size 分の heavy データが溜まったら自動フラッシュし RAM を解放する。
    """

    def __init__(self, exp_dir: Path, chunk_size: int) -> None:
        self.exp_dir = exp_dir
        self.chunk_size = chunk_size
        self._chunk_buffer = _empty_chunk_buffer()
        self._scalars = _empty_scalar_buffer()
        self._chunk_index = 0
        self._total_recorded = 0
        ensure_dirs(exp_dir)

    def _buffer_len(self) -> int:
        return len(self._chunk_buffer["flat_parameters"])

    def append_scalars(self, scalars: Dict[str, Any]) -> None:
        """1 step 分のスカラー指標を追加（常に RAM、量は小さい）。"""
        for key in SCALAR_KEYS:
            self._scalars[key].append(scalars[key])
        self._total_recorded += 1

    def append_heavy(self, heavy: Dict[str, Any]) -> None:
        """
        1 step 分の heavy データをチャンクバッファへ追加。

        バッファが chunk_size に達したら自動フラッシュ。
        """
        for key in HEAVY_KEYS:
            self._chunk_buffer[key].append(heavy[key])
        if self._buffer_len() >= self.chunk_size:
            self.flush_chunk()

    def flush_chunk(self) -> None:
        """現在のチャンクバッファをディスクへ書き出し、RAM から解放。"""
        if self._buffer_len() == 0:
            return
        path = self.exp_dir / f"history_{self._chunk_index:04d}.npz"
        _save_chunk_file(self._chunk_buffer, path)
        self._chunk_index += 1
        self._chunk_buffer = _empty_chunk_buffer()
        gc.collect()

    def finalize(self) -> HistoryStoreRef:
        """
        残りバッファのフラッシュと metrics / manifest 保存。

        Returns
        -------
        HistoryStoreRef
        """
        self.flush_chunk()

        metrics_path = self.exp_dir / "metrics.npz"
        _save_metrics(self._scalars, metrics_path)

        manifest = {
            "total_recorded": self._total_recorded,
            "num_chunks": self._chunk_index,
            "chunk_size": self.chunk_size,
            "heavy_keys": list(HEAVY_KEYS),
            "scalar_keys": list(SCALAR_KEYS),
        }
        with open(self.exp_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(
            "履歴ストア確定: %s (recorded=%d, chunks=%d)",
            self.exp_dir,
            self._total_recorded,
            self._chunk_index,
        )

        return HistoryStoreRef(
            exp_dir=self.exp_dir,
            metrics_path=metrics_path,
            total_recorded=self._total_recorded,
            num_chunks=self._chunk_index,
            chunk_size=self.chunk_size,
        )


def load_chunk_flat_array(chunk_path: Path, key: str) -> np.ndarray:
    """
    チャンクから flatten 配列キーを読み込む。

    Returns
    -------
    np.ndarray
        shape (n_steps_in_chunk, feature_dim)
    """
    data = np.load(chunk_path, allow_pickle=True)
    if key not in data.files:
        raise KeyError(f"キー '{key}' が {chunk_path} に存在しません")
    return data[key]


def iter_flat_batches(
    store: HistoryStoreRef,
    key: str,
) -> Iterator[np.ndarray]:
    """
    全チャンクから指定 flatten キーを順次 yield（RAM に全データを載せない）。

    Yields
    ------
    np.ndarray
        shape (batch_size, feature_dim)
    """
    for chunk_path in store.iter_chunk_paths():
        if not chunk_path.exists():
            logger.warning("チャンクが見つかりません: %s", chunk_path)
            continue
        yield load_chunk_flat_array(chunk_path, key)


def count_flat_samples(store: HistoryStoreRef, key: str) -> int:
    """指定キーの総サンプル数を返す（メタデータのみ使用）。"""
    return store.total_recorded

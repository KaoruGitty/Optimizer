"""
ニューラルネットワークモデル定義。

現在は MLP のみ実装。将来 CNN / ResNet / Transformer へ拡張しやすい
ファクトリパターンを採用している。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from config import ModelConfig


class MLP(nn.Module):
    """
    多層パーセプトロン (MLP)。

    構造: input -> [hidden + ReLU] * N -> output

    Parameters
    ----------
    input_dim : int
        入力次元数（MNIST フラット化後 = 784）。
    hidden_dims : tuple[int, ...]
        隠れ層の次元数リスト。
    output_dim : int
        出力次元数（MNIST クラス数 = 10）。
    activation : str
        活性化関数名（現在 "relu" のみ）。
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: Tuple[int, ...] = (128, 64),
        output_dim: int = 10,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        layers: List[nn.Module] = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(self._make_activation(activation))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)
        # 層ごとの名前付け（勾配・パラメータ記録用）
        self._layer_names = self._build_layer_names(hidden_dims)

    @staticmethod
    def _make_activation(name: str) -> nn.Module:
        """活性化関数を生成する。"""
        if name.lower() == "relu":
            return nn.ReLU()
        raise ValueError(f"未対応の活性化関数: {name}")

    @staticmethod
    def _build_layer_names(hidden_dims: Tuple[int, ...]) -> Dict[str, str]:
        """
        Sequential 内の Linear 層に意味のある名前を割り当てる。

        Returns
        -------
        Dict[str, str]
            key: Sequential 内インデックス文字列, value: 表示名
        """
        names: Dict[str, str] = {}
        linear_idx = 0
        for i, h in enumerate(hidden_dims):
            names[f"linear_{linear_idx}"] = f"hidden_{i}_{h}"
            linear_idx += 2  # Linear + ReLU
        names[f"linear_{linear_idx}"] = f"output_{hidden_dims[-1] if hidden_dims else 'in'}"
        return names

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """順伝播。"""
        # (B, 1, 28, 28) -> (B, 784)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)

    def get_named_linear_layers(self) -> List[Tuple[str, nn.Linear]]:
        """
        Linear 層を (表示名, モジュール) のリストで返す。

        勾配・パラメータの層別記録に使用。
        """
        result: List[Tuple[str, nn.Linear]] = []
        linear_count = 0
        for module in self.network:
            if isinstance(module, nn.Linear):
                key = f"linear_{linear_count}"
                display_name = self._layer_names.get(key, key)
                result.append((display_name, module))
                linear_count += 1
        return result

    def count_parameters(self) -> int:
        """学習可能パラメータ総数。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg: ModelConfig) -> MLP:
    """
    設定からモデルを構築するファクトリ関数。

    将来 CNN / ResNet 等を追加する際はここに分岐を追加する。
    """
    # TODO: cfg.architecture == "cnn" などで分岐
    return MLP(
        input_dim=cfg.input_dim,
        hidden_dims=cfg.hidden_dims,
        output_dim=cfg.output_dim,
        activation=cfg.activation,
    )

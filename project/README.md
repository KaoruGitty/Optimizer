# Optimizer Trajectory Manifold Analysis

ニューラルネットワークの学習における **パラメータ更新軌跡** が、超高次元空間全体を探索しているのか、それとも **低次元多様体** 上を動いているのかを実験的に調査する研究用プロジェクトです。

Google Colab / ローカル CPU / GPU のいずれでも動作します。

---

## 実験目的

深層学習の Optimizer（SGD, Momentum, Adam 等）は、数百万〜数十億次元のパラメータ空間上を更新します。一見すると「全次元を使って探索している」ように見えますが、近年の研究では **実際の更新軌跡ははるかに低次元の部分空間に集中する** ことが示唆されています。

本プロジェクトでは以下を定量的に調べます。

1. **パラメータ履歴** $\theta_t$ の固有次元数（PCA 累積寄与率）
2. **更新ベクトル** $\Delta\theta_t = \theta_{t+1} - \theta_t$ の低次元性
3. **勾配** $\nabla L(\theta_t)$ の低次元性
4. Optimizer 間（SGD / Momentum / Adam）での軌跡形状の違い

これらの結果は、新しい Optimizer 設計の基礎データとして利用できます。

---

## 理論背景

### パラメータ空間の次元

MLP（784 → 128 → 64 → 10）の学習可能パラメータ数は約 **109,386 次元** です。しかし PCA 等の次元削減を適用すると、**少数の主成分で大部分の分散を説明できる** 場合、実質的な探索は低次元多様体上で行われていると解釈できます。

### PCA（主成分分析）

線形次元削減手法。パラメータ履歴行列 $[\theta_1, \theta_2, \ldots, \theta_T]^\top$ に対して固有値分解を行い、分散の大きい方向（主成分）を抽出します。

- **累積寄与率が 90% に達する成分数** → 実効次元数の指標
- **PC1–PC2 軌跡** → 学習の「経路」の形状

### 多様体学習

非線形次元削減手法。パラメータ空間の **曲がった低次元構造** を可視化します。

| 手法 | 特徴 |
|------|------|
| **Isomap** | 測地距離（多様体上の距離）を保持 |
| **LLE** | 近傍点の線形結合関係を保持 |
| **t-SNE** | 近傍構造を確率的に保持（可視化向け） |

---

## フォルダ構成

```
project/
├── config.py          # 実験設定（Optimizer 切替はここ）
├── model.py           # MLP 定義（将来 CNN 等を追加）
├── train.py           # 学習ループ & 履歴記録
├── analysis.py        # PCA / 多様体学習
├── visualization.py   # グラフ生成
├── utils.py           # ユーティリティ（seed, 保存, flatten 等）
├── main.py            # エントリポイント
├── requirements.txt
├── README.md
└── results/
    ├── plots/              # 生成された図
    └── saved_history/      # .npz 形式の履歴データ
```

---

## セットアップ & 実行

### Google Colab

```python
# セル 1: クローン & 依存関係
!git clone <your-repo-url>
%cd project
!pip install -r requirements.txt

# セル 2: 実行（比較実験）
!python main.py
```

### ローカル

```bash
cd project
pip install -r requirements.txt
python main.py
```

### Optimizer の切り替え（単一実験）

`config.py` を編集:

```python
config.run_comparison = False
config.optimizer.name = "adam"   # "sgd" | "momentum" | "adam"
config.optimizer.lr = 0.001
```

### 多様体学習手法の切り替え

```python
config.analysis.manifold_method = "tsne"  # "isomap" | "lle" | "tsne"
config.analysis.run_manifold = True       # False で PCA のみ
```

### 記録間隔の変更

```python
config.train.record_every_n_steps = 10  # 10 step ごとに記録
config.train.max_recorded_steps = 500   # 最大 500 step まで記録
```

---

## 保存データ

各 Optimizer 実験ごとに `results/saved_history/{optimizer}_lr{lr}.npz` に保存されます。

| キー | 内容 | shape 例 |
|------|------|----------|
| `steps` | グローバル step 番号 | (T,) |
| `epoch` | epoch 番号 | (T,) |
| `loss` | バッチ Loss | (T,) |
| `accuracy` | バッチ Accuracy | (T,) |
| `learning_rate` | 現在の LR | (T,) |
| `gradient_norm` | 全勾配 L2 ノルム | (T,) |
| `parameter_norm` | 全パラメータ L2 ノルム | (T,) |
| `flat_parameters` | flatten パラメータ $\theta_t$ | (T, D) |
| `flat_gradients` | flatten 勾配 | (T, D) |
| `flat_updates` | flatten 更新量 $\Delta\theta_t$ | (T, D) |
| `layer_gradients` | 各層の勾配（JSON 化） | (T,) |
| `layer_parameters` | 各層のパラメータ | (T,) |
| `layer_updates` | 各層の更新量 | (T,) |
| `momentum` | Momentum バッファ（該当時） | (T, D) or None |
| `adam_m` | Adam 一次モーメント | (T, D) or None |
| `adam_v` | Adam 二次モーメント | (T, D) or None |

$T$ = 記録 step 数、$D$ = パラメータ総数（≈109,386）

---

## 各グラフの意味

### 学習曲線 (`training_curves.png`)

- **Loss / Accuracy**: 学習の収束状況
- **Gradient Norm**: 勾配の大きさ（消失 / 爆発の兆候）
- **Parameter Norm**: パラメータの大きさの推移

### PCA 寄与率 (`pca_variance_*.png`)

- **左: 各主成分寄与率** — どの方向に分散が集中するか
- **右: 累積寄与率** — 何次元で 90%/99% を説明できるか（**実効次元数**）

### PCA 散布図・軌跡 (`pca_scatter_*`, `pca_trajectory_*`)

- **散布図**: 各 step が主成分空間のどこにあるか（色 = step）
- **軌跡図**: PC1–PC2 平面上での学習経路（緑 = 開始、赤 = 終了）

### 多様体埋め込み (`manifold_*`)

- Isomap / LLE / t-SNE による 2D 埋め込みと軌跡
- 非線形な低次元構造の可視化

### 比較プロット (`results/plots/comparison/`)

| ファイル | 内容 |
|----------|------|
| `comparison_loss.png` | Optimizer 間 Loss 比較 |
| `comparison_accuracy.png` | Accuracy 比較 |
| `comparison_pca_cumulative_parameters.png` | パラメータ PCA 累積寄与率比較 |
| `comparison_pca_trajectory_*.png` | PC1–PC2 軌跡の重ね合わせ |
| `comparison_effective_dimensionality.png` | 90% 分散に必要な成分数 |

---

## この実験から何が分かるか

1. **実効次元数**
   - 累積寄与率 90% に必要な主成分数が $D \ll 109{,}386$ なら、更新軌跡は低次元多様体上を動いている証拠となる。

2. **Optimizer による軌跡の違い**
   - SGD は比較的「直線的」な軌跡、Momentum / Adam は曲がった軌跡を描くことが多い。
   - Adam の軌跡がより低次元に集中する場合、適応的学習率が探索空間を制限している可能性。

3. **更新ベクトル vs 勾配 vs パラメータ**
   - 勾配は高次元でも更新ベクトル（Optimizer 変換後）は低次元 → Optimizer が暗黙の次元削減を行っている。
   - パラメータ自体の分散が低次元 → 解空間の特定領域に集中。

4. **多様体の形状**
   - Isomap / LLE で得られる曲がった軌跡は、線形 PCA では捉えきれない構造を示す。

---

## 次にどんな研究へ発展できるか

| 方向 | 内容 |
|------|------|
| **新 Optimizer 設計** | 低次元多様体を明示的に利用する Optimizer（例: 部分空間制約付き更新） |
| **Hessian 解析** | 低次元部分空間での曲率情報 → Loss Landscape の形状推定 |
| **Loss Landscape 可視化** | 1D/2D 断面プロットと軌跡の重ね合わせ |
| **更新方向のコサイン類似度** | 連続 step 間の更新方向の一貫性 / 振動の定量化 |
| **Gradient Flow 解析** | 勾配場の時間発展と定常解への収束経路 |
| **Layer 別 PCA** | どの層が最も低次元に集中するか |
| **大規模モデル** | CNN / ResNet / Transformer + CIFAR-10 への拡張 |
| **LR Scheduler 比較** | 学習率スケジュールが軌跡の次元数に与える影響 |
| **Generalization との関係** | 低次元軌跡と汎化性能の相関分析 |

---

## 今後追加したい実験（設計上の拡張ポイント）

コード内に `TODO` コメントを残しており、以下を追加しやすい設計にしています。

- [ ] CNN / ResNet / Transformer モデル（`model.py` の `build_model`）
- [ ] CIFAR-10 / Fashion-MNIST データセット（`utils.py` の `get_dataloader`）
- [ ] Hessian / Hessian Eigenvalue 解析（`analysis.py` に追加）
- [ ] Loss Landscape 可視化（`visualization.py` に追加）
- [ ] Layer ごとの PCA / 多様体学習
- [ ] 更新方向コサイン類似度解析
- [ ] Gradient Flow 解析
- [ ] Learning Rate Scheduler 比較
- [ ] カスタム Optimizer の追加（`utils.py` の `build_optimizer`）

---

## ライセンス

研究・教育目的で自由に利用・改変してください。

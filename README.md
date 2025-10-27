# RAG-FSCIL-3D

RAG-based Few-Shot Class-Incremental Learning for 3D Point Clouds

## 🚀 クイックスタート

```bash
# 1. プロジェクトに移動
cd /home/gkita/master-projects/rag_fscil_project

# 2. 依存関係のインストール
uv sync

# 3. データディレクトリを作成
mkdir -p data checkpoints

# 4. ModelNet40データセットをダウンロード・配置
# wget https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
# unzip modelnet40_ply_hdf5_2048.zip -d data/

# 5. 実行！
uv run python scripts/main.py
```

## プロジェクト構造

```
rag_fscil_project/
├── pyproject.toml              # プロジェクト設定とパッケージ依存関係
├── README.md                   # このファイル
├── .gitignore                  # Git除外設定
├── uv.lock                     # 依存関係のロックファイル
├── .venv/                      # 仮想環境
│
├── src/
│   └── rag_fscil_3d/          # メインパッケージ
│       ├── __init__.py         # パッケージ初期化
│       ├── dataset.py          # ModelNet40データセットローダー
│       ├── models.py           # PointCloudEncoder, ProjectionMLP
│       ├── rag_prototype.py    # RAGプロトタイプマネージャー
│       ├── learner.py          # インクリメンタル学習エージェント
│       ├── train.py            # 学習・評価ループ
│       └── utils.py            # 点群前処理ユーティリティ
│
└── scripts/
    └── main.py                 # メインスクリプト（エントリーポイント）
```

## セットアップ

### 1. 依存関係のインストール

```bash
# uv を使用（推奨）
uv sync

# または pip を使用
pip install -e .
```

### 2. データセットの準備

ModelNet40データセットをダウンロードして配置:

```bash
# データディレクトリを作成
mkdir -p data

# ModelNet40をダウンロード（例）
# wget https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip
# unzip modelnet40_ply_hdf5_2048.zip -d data/
```

### 3. チェックポイントディレクトリの作成

```bash
mkdir -p checkpoints
```

## 使用方法

### 🚀 コード実行方法（重要）

#### ✅ 推奨: uvコマンドで実行

**プロジェクトのルートディレクトリから実行**してください：

```bash
# 1. プロジェクトルートに移動
cd /home/gkita/master-projects/rag_fscil_project

# 2. uvで実行（推奨）
uv run python scripts/main.py
```

**uvを使用する利点:**
- 自動的に仮想環境が使用される
- 依存関係が確実にインストールされた状態で実行
- 環境の有効化/無効化が不要
- 再現性が高い

#### 方法2: 仮想環境を有効化して実行

```bash
# 1. プロジェクトルートに移動
cd /home/gkita/master-projects/rag_fscil_project

# 2. 仮想環境を有効化
source .venv/bin/activate

# 3. 実行
python scripts/main.py

# 4. 終了後（オプション）
deactivate
```

#### 方法3: パッケージとして実行

```bash
cd /home/gkita/master-projects/rag_fscil_project
uv run python -m scripts.main
```

#### ⚠️ 重要な注意事項

**✅ 正しい実行方法:**
```bash
# プロジェクトルートから実行
cd /home/gkita/master-projects/rag_fscil_project
uv run python scripts/main.py
```

**❌ 間違った実行方法:**
```bash
# scripts/ディレクトリ内から実行しない
cd /home/gkita/master-projects/rag_fscil_project/scripts
python main.py  # ← インポートエラーが発生します
```

**理由**: srcレイアウトでは、Pythonのインポートパスがプロジェクトルートを基準にしているため、必ずルートディレクトリから実行する必要があります。

### パッケージのインポート

```python
from rag_fscil_3d import (
    ModelNet40Dataset,
    PointCloudEncoder,
    ProjectionMLP,
    RAGPrototypeManager,
    IncrementalLearner,
    train_base_session,
    train_incremental_session,
    evaluate
)
```

### パラメータ設定

`scripts/main.py` の冒頭で設定を変更できます:

```python
MODELNET_DATA_DIR = "./data/modelnet40_ply_hdf5_2048"  # データセットのパス
CHECKPOINT_DIR = "./checkpoints"                        # モデル保存先
BASE_CLASSES = 20           # ベースセッションのクラス数
INCREMENT_CLASSES = 4       # インクリメンタルセッションのクラス数
K_SHOT = 5                  # Few-shotのサンプル数
EPOCHS_BASE = 100           # ベースセッションのエポック数
EPOCHS_INC = 50             # インクリメンタルセッションのエポック数
BATCH_SIZE = 32
USE_RAG = True              # RAGを使用するかどうか
```

**パスの指定について:**
- **相対パス** (推奨): プロジェクトルートからの相対パス `"./data/..."`
- **絶対パス**: フルパス `/home/gkita/master-projects/rag_fscil_project/data/...` も使用可能

### 実行例

```bash
$ cd /home/gkita/master-projects/rag_fscil_project
$ uv run python scripts/main.py

Using device: cuda
Loading ModelNet40...
==================================================
BASE SESSION: 20 classes
==================================================
Training base session...
Epoch 1/100: Loss=2.345, Acc=45.2%
Epoch 2/100: Loss=1.987, Acc=52.8%
...
Base session accuracy: 85.30%

==================================================
INCREMENTAL SESSION 1: 4 new classes (K=5)
==================================================
Generating RAG prototypes for new classes...
Training incremental session...
Session 1 accuracy: 78.45%

==================================================
INCREMENTAL SESSION 2: 4 new classes (K=5)
==================================================
...

==================================================
FSCIL Run Finished.
==================================================
Accuracies per session: ['85.30', '78.45', '75.12', '72.89', '70.56']
Average accuracy: 76.46%
Final accuracy: 70.56%
Forgetting: 14.74%
```

## 開発

### 🔧 トラブルシューティング

#### インポートエラーが出る場合

```bash
# パッケージを再インストール
cd /home/gkita/master-projects/rag_fscil_project
uv sync --reinstall

# または開発モードで再インストール
pip install -e . --force-reinstall
```

#### "ModuleNotFoundError: No module named 'rag_fscil_3d'"

**原因**: プロジェクトルート以外のディレクトリから実行している

**解決方法**:
```bash
# 必ずプロジェクトルートに移動してから実行
cd /home/gkita/master-projects/rag_fscil_project
uv run python scripts/main.py
```

#### データセットが見つからないエラー

```bash
# データの配置を確認
ls data/modelnet40_ply_hdf5_2048/

# 期待される出力:
# ply_data_train0.h5
# ply_data_train1.h5
# ply_data_test0.h5
# ...
```

パスが異なる場合は、`scripts/main.py`の`MODELNET_DATA_DIR`を修正してください。

#### CUDA out of memoryエラー

`scripts/main.py`でバッチサイズを減らす：
```python
BATCH_SIZE = 16  # または 8
```

#### 仮想環境が見つからない

```bash
cd /home/gkita/master-projects/rag_fscil_project
uv sync  # 仮想環境を再作成
```

### コードフォーマット

```bash
# Black でフォーマット
uv run black src/ scripts/

# isort でインポート整理
uv run isort src/ scripts/

# flake8 でリント
uv run flake8 src/ scripts/
```

### テスト

```bash
uv run pytest tests/
```

## アーキテクチャの説明

### srcレイアウトの利点

1. **明確な分離**: パッケージコードとプロジェクトファイルを分離
2. **インポートの安全性**: インストールされたパッケージのみをテスト
3. **ベストプラクティス**: Pythonコミュニティで推奨される標準構成
4. **配布可能**: PyPIなどへの配布が容易

### モジュール説明

- **dataset.py**: ModelNet40データセットのロードとタスク分割
- **models.py**: 点群エンコーダーとMLP
- **rag_prototype.py**: RAGベースのプロトタイプ生成
- **learner.py**: Few-Shot Class-Incremental Learning エージェント
- **train.py**: 学習・評価ループ
- **utils.py**: 点群前処理ユーティリティ

## ライセンス

MIT License

## 引用

```bibtex
@misc{rag-fscil-3d,
  author = {Your Name},
  title = {RAG-based Few-Shot Class-Incremental Learning for 3D Point Clouds},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/rag-fscil-3d}
}
```

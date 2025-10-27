# 🚀 実行方法チートシート

## 基本的な実行手順

### 1️⃣ プロジェクトルートに移動（必須！）

```bash
cd /home/gkita/master-projects/rag_fscil_project
```

⚠️ **重要**: 必ずこのディレクトリから実行してください。他のディレクトリからだとインポートエラーが発生します。

### 2️⃣ コードを実行

```bash
# 推奨: uvコマンドで実行
uv run python scripts/main.py
```

## コマンド早見表

| やりたいこと | コマンド |
|------------|---------|
| **メインプログラムを実行** | `cd /path/to/rag_fscil_project && uv run python scripts/main.py` |
| **依存関係をインストール** | `cd /path/to/rag_fscil_project && uv sync` |
| **パッケージを再インストール** | `cd /path/to/rag_fscil_project && uv sync --reinstall` |
| **インポートテスト** | `uv run python -c "from rag_fscil_3d import ModelNet40; print('OK')"` |
| **仮想環境を有効化** | `source .venv/bin/activate` |
| **仮想環境を無効化** | `deactivate` |

## ディレクトリ構造と実行場所

```
/home/gkita/master-projects/rag_fscil_project/  ← ★ ここから実行
├── scripts/
│   └── main.py                                  ← これを実行
├── src/
│   └── rag_fscil_3d/                           ← パッケージ本体
│       ├── dataset.py
│       ├── models.py
│       └── ...
├── data/                                        ← データセット配置先
└── checkpoints/                                 ← モデル保存先
```

## ✅ 正しい実行例

```bash
# パターン1: uvで実行（推奨）
cd /home/gkita/master-projects/rag_fscil_project
uv run python scripts/main.py

# パターン2: 仮想環境を有効化して実行
cd /home/gkita/master-projects/rag_fscil_project
source .venv/bin/activate
python scripts/main.py
deactivate

# パターン3: ワンライナー
cd /home/gkita/master-projects/rag_fscil_project && uv run python scripts/main.py
```

## ❌ よくある間違い

### 間違い1: scripts/ディレクトリから実行

```bash
cd /home/gkita/master-projects/rag_fscil_project/scripts
python main.py
```

**エラー**: `ModuleNotFoundError: No module named 'rag_fscil_3d'`

**理由**: Pythonのインポートパスがプロジェクトルートを基準にしているため

**解決方法**: 必ずプロジェクトルートから実行
```bash
cd /home/gkita/master-projects/rag_fscil_project
uv run python scripts/main.py
```

### 間違い2: 依存関係をインストールせずに実行

```bash
python scripts/main.py  # 仮想環境なし
```

**エラー**: `ModuleNotFoundError: No module named 'torch'` など

**解決方法**: uvを使用するか、仮想環境を有効化
```bash
uv run python scripts/main.py
# または
source .venv/bin/activate
python scripts/main.py
```

### 間違い3: データパスが間違っている

**エラー**: `FileNotFoundError: data/modelnet40_ply_hdf5_2048/...`

**解決方法**: 
1. データが正しく配置されているか確認
   ```bash
   ls data/modelnet40_ply_hdf5_2048/
   ```

2. `scripts/main.py`のパスを確認・修正
   ```python
   # 相対パス（プロジェクトルートからの相対）
   MODELNET_DATA_DIR = "./data/modelnet40_ply_hdf5_2048"
   
   # または絶対パス
   MODELNET_DATA_DIR = "/home/gkita/master-projects/rag_fscil_project/data/modelnet40_ply_hdf5_2048"
   ```

## パラメータのカスタマイズ

`scripts/main.py`を編集：

```python
# --- 設定 ---
MODELNET_DATA_DIR = "./data/modelnet40_ply_hdf5_2048"
CHECKPOINT_DIR = "./checkpoints"
BASE_CLASSES = 20          # ベースクラス数
INCREMENT_CLASSES = 4      # 追加クラス数
K_SHOT = 5                 # Few-shotサンプル数
EPOCHS_BASE = 100          # ベースセッションのエポック数
EPOCHS_INC = 50            # インクリメンタルセッションのエポック数
BATCH_SIZE = 32            # バッチサイズ（メモリ不足なら16や8に）
USE_RAG = True             # RAGの使用ON/OFF
```

## 実行フロー

```
1. cd /home/gkita/master-projects/rag_fscil_project
   ↓
2. uv run python scripts/main.py
   ↓
3. データセット読み込み (data/modelnet40_ply_hdf5_2048/)
   ↓
4. ベースセッション学習 (20クラス)
   ↓
5. インクリメンタルセッション (4クラス×5回)
   ↓
6. 結果表示・モデル保存 (checkpoints/)
```

## 便利なコマンド

### GPUの確認
```bash
nvidia-smi
```

### 実行中のプロセスを確認
```bash
ps aux | grep python
```

### ログを保存しながら実行
```bash
uv run python scripts/main.py 2>&1 | tee log.txt
```

### バックグラウンドで実行
```bash
nohup uv run python scripts/main.py > output.log 2>&1 &
```

### 実行時間を測定
```bash
time uv run python scripts/main.py
```

## トラブルシューティング早見表

| エラーメッセージ | 原因 | 解決方法 |
|----------------|------|---------|
| `ModuleNotFoundError: No module named 'rag_fscil_3d'` | プロジェクトルート以外から実行 | `cd /path/to/rag_fscil_project` |
| `ModuleNotFoundError: No module named 'torch'` | 依存関係未インストール | `uv sync` |
| `FileNotFoundError: data/...` | データセットが見つからない | データパスを確認 |
| `CUDA out of memory` | GPU メモリ不足 | `BATCH_SIZE` を減らす |
| `ImportError: cannot import name '...'` | パッケージが古い | `uv sync --reinstall` |

## まとめ

### 🎯 覚えるべき3つのコマンド

1. **プロジェクトに移動**
   ```bash
   cd /home/gkita/master-projects/rag_fscil_project
   ```

2. **依存関係をインストール（初回のみ）**
   ```bash
   uv sync
   ```

3. **実行**
   ```bash
   uv run python scripts/main.py
   ```

これだけ覚えれば大丈夫です！ 🚀

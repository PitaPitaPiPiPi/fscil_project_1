# ModelNet40 データセットのダウンロード方法

## ❌ 問題: 公式サイトに接続できない

ShapeNetの公式サイトが接続を拒否しています。以下の代替方法を試してください。

## ✅ 代替ダウンロード方法

### 方法1: GitHub経由（推奨）

多くの研究者がGitHubでホストしています：

```bash
# 例1: PointNet++のリポジトリから
git clone https://github.com/charlesq34/pointnet2.git
# データセットのダウンロードスクリプトを確認

# 例2: 直接ダウンロード（ミラーサイト）
wget https://shapenet.cs.stanford.edu/ply_data_train0.h5
```

### 方法2: Google Drive経由

1. 以下のGoogle Driveリンクからダウンロード:
   https://drive.google.com/drive/folders/1fAx8Jquh5ES92g1zm2WG6_ozgkwgHhUq

2. または、コマンドラインから:
```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1fAx8Jquh5ES92g1zm2WG6_ozgkwgHhUq
```

### 方法3: Kaggle経由

```bash
# Kaggle CLIをインストール
pip install kaggle

# データセットを検索
kaggle datasets search modelnet40

# ダウンロード（例）
kaggle datasets download -d balraj98/modelnet40-princeton-3d-object-dataset
```

### 方法4: 手動でミラーサイトを探す

以下のキーワードでGoogle検索:
- "modelnet40_ply_hdf5_2048.zip mirror"
- "modelnet40 hdf5 download"
- "modelnet40 dataset alternative download"

### 方法5: Hugging Face Datasets

```bash
pip install datasets
```

```python
from datasets import load_dataset
dataset = load_dataset("modelnet40")
```

## 📁 データセット構造（参考）

ダウンロード後、以下の構造になっているか確認:

```
data/modelnet40_ply_hdf5_2048/
├── ply_data_train0.h5
├── ply_data_train1.h5
├── ply_data_train2.h5
├── ply_data_train3.h5
├── ply_data_train4.h5
├── ply_data_test0.h5
├── ply_data_test1.h5
├── shape_names.txt
└── train_files.txt
└── test_files.txt
```

## 🔧 ダミーデータで動作確認（開発用）

データセットのダウンロードに時間がかかる場合、まず小さなダミーデータで動作確認できます：

```python
# scripts/create_dummy_data.py
import h5py
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/modelnet40_ply_hdf5_2048")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ダミートレーニングデータ
for i in range(5):
    with h5py.File(DATA_DIR / f"ply_data_train{i}.h5", 'w') as f:
        f.create_dataset('data', data=np.random.randn(200, 2048, 3).astype('float32'))
        f.create_dataset('label', data=np.random.randint(0, 40, 200).astype('int64'))

# ダミーテストデータ
for i in range(2):
    with h5py.File(DATA_DIR / f"ply_data_test{i}.h5", 'w') as f:
        f.create_dataset('data', data=np.random.randn(100, 2048, 3).astype('float32'))
        f.create_dataset('label', data=np.random.randint(0, 40, 100).astype('int64'))

print("✅ ダミーデータ作成完了")
```

実行:
```bash
uv run python scripts/create_dummy_data.py
```

## 📞 サポート

データセットが見つからない場合:
1. 大学/研究機関の場合: 既にダウンロード済みの同僚に共有してもらう
2. 研究室のサーバーにあるか確認
3. PointNet/PointNet++の公式リポジトリのIssuesを確認

## 🔗 役立つリンク

- PointNet公式: https://github.com/charlesq34/pointnet
- PointNet++公式: https://github.com/charlesq34/pointnet2
- ModelNet公式: https://modelnet.cs.princeton.edu/
- Papers with Code: https://paperswithcode.com/dataset/modelnet


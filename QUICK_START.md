# 🚀 クイックスタートガイド

## 現状まとめ

### ✅ 完了したこと

1. **プロジェクト構造**: srcレイアウトへの移行完了
2. **依存関係**: `uv sync`でインストール完了
3. **ダミーデータ**: ModelNet40のダミーデータ作成スクリプト完成
4. **コード**: Pathを使用した実装、エラーハンドリング追加

### ⚠️ 現在の状態

- **データセット**: ShapeNet公式サイトが接続拒否
- **モデル**: ULIPチェックポイントなし → ダミーモデルで動作
- **CUDA**: ダミーデータ+ダミーモデルでCUDAインデックスエラー発生中

## 📝 実行方法

### 1. プロジェクトルートに移動

```bash
cd /home/gkita/master-projects/rag_fscil_project
```

### 2. ダミーデータで動作確認（開発用）

```bash
# ダミーデータ作成
uv run python scripts/create_dummy_data.py

# メインプログラム実行（CPU mode）
uv run python scripts/main.py
```

**注意**: 現在CPUモードで動作します（`scripts/main.py`の32行目参照）

## 🔧 次のステップ（実際のデータで実行する場合）

### ステップ1: データセットの入手

ModelNet40データセットを以下のいずれかの方法で入手：

1. **Google Drive** （推奨）
   ```bash
   pip install gdown
   # Google Driveのリンクからダウンロード
   # 詳細は download_modelnet40.md を参照
   ```

2. **Kaggle**
   ```bash
   pip install kaggle
   kaggle datasets search modelnet40
   ```

3. **研究室/同僚から共有してもらう**

4. **ミラーサイトを探す**
   - Google検索: "modelnet40_ply_hdf5_2048.zip mirror"

### ステップ2: データの配置

```bash
# データを解凍して配置
unzip modelnet40_ply_hdf5_2048.zip
mv modelnet40_ply_hdf5_2048 data/

# 構造確認
ls data/modelnet40_ply_hdf5_2048/
# 期待される出力: ply_data_train*.h5, ply_data_test*.h5
```

### ステップ3: ULIP モデルの入手（オプション）

本格的な実験の場合、ULIPの事前学習モデルが必要：

1. ULIP公式リポジトリからダウンロード
2. チェックポイントをプロジェクトルートに配置: `ulip_checkpoint.pt`
3. またはダミーモデルのまま実行（精度は低い）

### ステップ4: 設定を調整

`scripts/main.py`を編集：

```python
# 行15-27あたり
BASE_CLASSES = 20
INCREMENT_CLASSES = 4
K_SHOT = 5
EPOCHS_PER_TASK = 100  # 開発中は10に設定推奨
BATCH_SIZE = 32

USE_RAG = True  # 本番実験ではTrue（現在はFalse）

# 行32: デバイス設定
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# CUDAを使用する場合は上記に変更
```

### ステップ5: 実行

```bash
# 実行
uv run python scripts/main.py

# ログを保存しながら実行
uv run python scripts/main.py 2>&1 | tee experiment.log

# バックグラウンドで実行
nohup uv run python scripts/main.py > output.log 2>&1 &
```

## 📂 主要ファイル

| ファイル | 説明 |
|---------|------|
| `scripts/main.py` | メイン実行スクリプト |
| `scripts/create_dummy_data.py` | ダミーデータ生成 |
| `src/rag_fscil_3d/` | パッケージ本体 |
| `README.md` | 詳細なドキュメント |
| `EXECUTION_GUIDE.md` | 実行方法チートシート |
| `download_modelnet40.md` | データセットダウンロード方法 |

## 🐛 トラブルシューティング

### CUDA index out of bounds

**現象**: `vectorized_gather_kernel: ... index out of bounds`

**原因**: ダミーテキストエンコーダーの語彙サイズとトークナイザーの不一致

**解決方法**:
1. CPUモードで実行（現在の設定）
2. または実際のULIPモデルを使用

### データセットが見つからない

**解決方法**:
```bash
# ダミーデータで動作確認
uv run python scripts/create_dummy_data.py

# または実際のデータを配置
```

### インポートエラー

**解決方法**:
```bash
cd /home/gkita/master-projects/rag_fscil_project
uv sync --reinstall
```

##  まとめ

**現在の状態**:
- ✅ プロジェクト構造: 完成
- ✅ 基本的なコード: 動作可能
- ⚠️  実データ: 未入手（ダミーデータで代用可能）
- ⚠️  実モデル: 未入手（ダミーモデルで代用中）
- ⚠️  CUDA: インデックスエラー（CPU modeで回避）

**次にやるべきこと**:
1. ModelNet40データセットを入手して配置
2. （オプション）ULIPモデルを入手
3. `scripts/main.py`のdevice設定をCUDAに変更
4. エポック数を増やして本格実験

**開発を続ける場合**:
- ダミーデータで動作確認しながら開発可能
- CPUモードでエラーなく動作
- 実データ入手後に本格実験へ移行

---

**質問・サポート**:
- 詳細なドキュメント: `README.md`
- 実行方法: `EXECUTION_GUIDE.md`
- データダウンロード: `download_modelnet40.md`

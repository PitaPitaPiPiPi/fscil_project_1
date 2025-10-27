# 🎉 NVIDIA GPU対応完了！

## ✅ 完了した作業

### 1. GPU設定の有効化
- `scripts/main.py`のデバイス設定を修正
- CPUモードから自動CUDA検出に変更

### 2. CUDAインデックスエラーの修正
- `DummyTextEncoder`の語彙サイズを拡大（49408 → 50000）
- `input_ids`のクリッピング処理を追加
- インデックス範囲外エラーを防止

### 3. 動作確認
```
✓ PyTorch version: 2.9.0+cu130
✓ CUDA version: 13.0
✓ GPU: NVIDIA GeForce RTX 4060
✓ GPU memory: 8.59 GB
✓ Model inference on GPU: Working
```

## 🚀 実行方法

### 基本実行（GPU自動使用）
```bash
cd /home/gkita/master-projects/rag_fscil_project
uv run python scripts/main.py
```

### GPU使用状況の確認
```bash
# リアルタイム監視
watch -n 1 nvidia-smi

# 詳細情報
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv

# プロセス確認
nvidia-smi pmon
```

### バックグラウンド実行
```bash
# nohupで実行
nohup uv run python scripts/main.py > output.log 2>&1 &

# ログ確認
tail -f output.log

# プロセス確認
ps aux | grep python
```

## 📊 期待される出力

```
Using device: cuda
✓ CUDA is available!
  GPU: NVIDIA GeForce RTX 4060
  Memory: 8.59 GB
Checkpoint directory: /home/gkita/master-projects/rag_fscil_project/checkpoints

Loading ModelNet40...
...
Training AlignmentMLP for 10 epochs...
Epoch 1/10 - Avg Loss: 0.5892
Epoch 2/10 - Avg Loss: 0.1584
...
```

## ⚙️ 設定のカスタマイズ

### GPU使用を強制的にOFF（CPUのみ）
`scripts/main.py`の32行目を変更：
```python
device = torch.device("cpu")  # 強制的にCPU使用
```

### バッチサイズの調整（メモリ節約）
`scripts/main.py`の24行目：
```python
BATCH_SIZE = 16  # または 8（デフォルトは32）
```

### Mixed Precision（高速化・メモリ節約）
将来的な拡張として、`train.py`に追加可能：
```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
```

## 🔧 トラブルシューティング

### CUDA out of memory
**症状**: `RuntimeError: CUDA out of memory`

**解決方法**:
1. バッチサイズを減らす: `BATCH_SIZE = 16` or `8`
2. ダミーモデルをより小さく
3. `torch.cuda.empty_cache()`を追加

### GPU使用率が低い
**症状**: `nvidia-smi`でGPU使用率が0-10%

**原因**: データローダーのボトルネック、小さなモデル、CPUバウンド

**解決方法**:
1. `num_workers`を増やす（現在0）
2. バッチサイズを増やす
3. より大きなモデルを使用

### CUDAバージョン不一致
**症状**: `RuntimeError: CUDA error: no kernel image is available`

**確認**:
```bash
python -c "import torch; print(torch.version.cuda)"
nvidia-smi | grep "CUDA Version"
```

## 📈 パフォーマンス

### 現在の設定（ダミーデータ）
- **GPU**: NVIDIA GeForce RTX 4060 (8GB)
- **バッチサイズ**: 32
- **エポック数**: 10 (Base), 5 (Incremental)
- **速度**: ~1-2秒/エポック

### 実データ使用時の推定
- **速度**: ~10-30秒/エポック（データサイズによる）
- **メモリ使用**: 2-4GB（モデルとデータ）
- **全体時間**: 30-60分（6タスク、本格的なエポック数）

## 🎯 次のステップ

1. **実データの使用**
   - ModelNet40の実データをダウンロード
   - `data/modelnet40_ply_hdf5_2048/`に配置

2. **ULIPモデルの使用**
   - 事前学習済みULIPモデルを入手
   - `ulip_checkpoint.pt`として配置
   - より高精度な結果が期待できる

3. **エポック数の増加**
   - `EPOCHS_PER_TASK = 100`に変更
   - 本格的な実験を実行

4. **RAGの有効化**
   - `USE_RAG = True`に変更
   - リッチプロトタイプで精度向上

## 📝 まとめ

**✅ GPU対応完了！**
- NVIDIA GeForce RTX 4060が正常に動作
- CUDAエラーを修正
- ダミーデータで動作確認済み
- 実データ・実モデルで本格実験が可能な状態

**次の作業**:
```bash
# 1. 実データを配置
# 2. 実行
uv run python scripts/main.py

# 3. リアルタイムでGPU監視
watch -n 1 nvidia-smi
```

---

**GPU使用時の注意**:
- WSL2環境でGPUを使用しているため、ドライバーが最新か確認
- メモリ不足時はバッチサイズを調整
- 長時間実行時は温度に注意（`nvidia-smi`で確認）

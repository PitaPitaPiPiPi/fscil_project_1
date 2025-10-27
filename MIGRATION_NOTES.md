# プロジェクト構造の移行完了

## ✅ 完了した変更

### 1. **srcレイアウトへの移行**
- フラットレイアウトから推奨される**srcレイアウト**に変更
- すべてのPythonモジュールを`src/rag_fscil_3d/`に移動
- `scripts/`ディレクトリを作成し、エントリーポイント(`main.py`)を配置

### 2. **プロジェクト構造**
```
rag_fscil_project/
├── pyproject.toml          # プロジェクト設定（hatchling設定を追加）
├── README.md               # 詳細なドキュメント
├── .gitignore              # Git除外設定
├── uv.lock                 # 依存関係ロック
├── .venv/                  # 仮想環境
│
├── src/
│   └── rag_fscil_3d/      # ✅ メインパッケージ
│       ├── __init__.py     # パッケージエクスポート
│       ├── dataset.py      # ModelNet40, TaskSplitter
│       ├── models.py       # AlignmentMLP, load_ulip_models
│       ├── rag_prototype.py
│       ├── learner.py      # IncrementalLearner
│       ├── train.py        # 学習・評価ループ
│       └── utils.py        # PointCloudPreprocessor
│
└── scripts/
    └── main.py             # ✅ エントリーポイント
```

### 3. **pyproject.tomlの修正**
- `[tool.hatch.build.targets.wheel]` セクションを追加
  ```toml
  [tool.hatch.build.targets.wheel]
  packages = ["src/rag_fscil_3d"]
  ```
- 非推奨の`tool.uv.dependency-groups.dev`を`dependency-groups`に変更

### 4. **インポートの修正**
- パッケージ内の相対インポートを修正（`.`プレフィックス）
  - `from models import` → `from .models import`
  - `from utils import` → `from .utils import`
- `scripts/main.py`のインポートを絶対インポートに変更
  - `from rag_fscil_3d.dataset import ModelNet40`

### 5. **ビルドとテスト**
- ✅ `uv sync` 成功
- ✅ パッケージのインストール完了
- ✅ インポートテスト成功

## srcレイアウトの利点

### 1. **明確な分離**
- パッケージコードとプロジェクトファイル（README、設定など）を分離
- プロジェクトのルートが整理される

### 2. **インポートの安全性**
- テスト時に、ローカルの未インストールモジュールではなく、
  インストールされたパッケージを確実に使用
- 本番環境と同じ状態でテスト可能

### 3. **ベストプラクティス**
- Pythonコミュニティで推奨される標準構成
- PyPA（Python Packaging Authority）公式推奨
- 大規模プロジェクトでの採用例多数（Django、Flask、NumPyなど）

### 4. **配布可能性**
- PyPI、GitHub、社内リポジトリへの配布が容易
- `pip install -e .`でエディタブルインストール可能
- wheelパッケージの生成が容易

### 5. **スケーラビリティ**
- プロジェクトが大きくなっても構造が明確
- 複数パッケージへの拡張が容易
- テスト、ドキュメント、サンプルなどの追加が整理しやすい

## 使用方法

### インストール
```bash
uv sync
```

### 実行
```bash
# スクリプトとして実行
python scripts/main.py

# またはパッケージとして実行
python -m rag_fscil_3d.scripts.main
```

### パッケージのインポート
```python
from rag_fscil_3d import (
    ModelNet40,
    IncrementalLearner,
    AlignmentMLP,
    PointCloudPreprocessor
)
```

## 次のステップ

1. **データディレクトリの作成**
   ```bash
   mkdir -p data checkpoints
   ```

2. **ModelNet40データセットのダウンロード**
   - データを`data/`に配置

3. **テストの追加**（オプション）
   ```bash
   mkdir tests
   # pytest用のテストファイルを追加
   ```

4. **実行**
   ```bash
   python scripts/main.py
   ```

## トラブルシューティング

### インポートエラーが出る場合
```bash
# パッケージを再インストール
uv sync --reinstall

# または
pip install -e .
```

### モジュールが見つからない場合
```bash
# 仮想環境が有効か確認
which python

# uvを使用して実行
uv run python scripts/main.py
```

---

**移行完了!** srcレイアウトにより、プロジェクトがより保守性・拡張性の高い構造になりました。

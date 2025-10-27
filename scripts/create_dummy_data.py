"""
ダミーデータ作成スクリプト
ModelNet40のダウンロードに時間がかかる場合、開発・テスト用に小さなダミーデータを生成します。
"""
import h5py
import numpy as np
from pathlib import Path

def create_dummy_modelnet40():
    """ダミーのModelNet40データセットを作成"""
    
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data" / "modelnet40_ply_hdf5_2048"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating dummy ModelNet40 dataset in: {DATA_DIR}")
    
    # ダミートレーニングデータ (5ファイル)
    print("\nCreating training data...")
    for i in range(5):
        file_path = DATA_DIR / f"ply_data_train{i}.h5"
        with h5py.File(file_path, 'w') as f:
            # 200サンプル × 2048点 × 3次元(XYZ)
            data = np.random.randn(200, 2048, 3).astype('float32')
            # 正規化（単位球内に収める）
            data = data / (np.linalg.norm(data, axis=2, keepdims=True) + 1e-8)
            
            # ラベル（40クラス）
            label = np.random.randint(0, 40, 200).astype('int64')
            
            f.create_dataset('data', data=data)
            f.create_dataset('label', data=label)
        
        print(f"  ✓ {file_path.name} (200 samples)")
    
    # ダミーテストデータ (2ファイル)
    print("\nCreating test data...")
    for i in range(2):
        file_path = DATA_DIR / f"ply_data_test{i}.h5"
        with h5py.File(file_path, 'w') as f:
            # 100サンプル × 2048点 × 3次元(XYZ)
            data = np.random.randn(100, 2048, 3).astype('float32')
            data = data / (np.linalg.norm(data, axis=2, keepdims=True) + 1e-8)
            
            label = np.random.randint(0, 40, 100).astype('int64')
            
            f.create_dataset('data', data=data)
            f.create_dataset('label', data=label)
        
        print(f"  ✓ {file_path.name} (100 samples)")
    
    # shape_names.txt（40クラスの名前）
    shape_names_path = DATA_DIR / "shape_names.txt"
    class_names = [
        "airplane", "bathtub", "bed", "bench", "bookshelf",
        "bottle", "bowl", "car", "chair", "cone",
        "cup", "curtain", "desk", "door", "dresser",
        "flower_pot", "glass_box", "guitar", "keyboard", "lamp",
        "laptop", "mantel", "monitor", "night_stand", "person",
        "piano", "plant", "radio", "range_hood", "sink",
        "sofa", "stairs", "stool", "table", "tent",
        "toilet", "tv_stand", "vase", "wardrobe", "xbox"
    ]
    with open(shape_names_path, 'w') as f:
        f.write('\n'.join(class_names))
    print(f"\n  ✓ {shape_names_path.name}")
    
    # train_files.txt
    train_files_path = DATA_DIR / "train_files.txt"
    with open(train_files_path, 'w') as f:
        for i in range(5):
            f.write(f"ply_data_train{i}.h5\n")
    print(f"  ✓ {train_files_path.name}")
    
    # test_files.txt
    test_files_path = DATA_DIR / "test_files.txt"
    with open(test_files_path, 'w') as f:
        for i in range(2):
            f.write(f"ply_data_test{i}.h5\n")
    print(f"  ✓ {test_files_path.name}")
    
    print(f"\n{'='*60}")
    print("✅ ダミーデータ作成完了！")
    print(f"{'='*60}")
    print(f"データセット: {DATA_DIR}")
    print(f"トレーニングサンプル: 1000 (200 × 5ファイル)")
    print(f"テストサンプル: 200 (100 × 2ファイル)")
    print(f"クラス数: 40")
    print(f"点数/サンプル: 2048")
    print(f"\n次のステップ:")
    print(f"  uv run python scripts/main.py")
    print(f"\n⚠️  注意: これはランダムデータです。本物のデータセットで精度を確認してください。")

if __name__ == "__main__":
    create_dummy_modelnet40()

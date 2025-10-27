"""
メインスクリプト: RAG-based Few-Shot Class-Incremental Learning for 3D Point Clouds
"""
import torch
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path

from rag_fscil_3d.dataset import ModelNet40, TaskSplitter
from rag_fscil_3d.learner import IncrementalLearner
from rag_fscil_3d.train import train_alignment_mlp, evaluate_fscil

# --- 設定 ---
# Pathオブジェクトを使用
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "modelnet40_ply_hdf5_2048"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# ハイパーパラメータ
BASE_CLASSES = 20
INCREMENT_CLASSES = 4
K_SHOT = 5
EPOCHS_PER_TASK = 10  # 開発用に短縮（本番は100）
BATCH_SIZE = 32

# RAG設定
USE_RAG = False  # ⚠️ 開発用: RAGを無効化して高速化
                 # 本番実験では True に設定してください
# ---

def main():
    # デバイスの設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA is available!")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print(f"⚠️  CUDA not available, using CPU")
    
    # チェックポイントディレクトリの作成
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    
    # データディレクトリの確認
    if not DATA_DIR.exists():
        print(f"\n{'='*60}")
        print("❌ ERROR: データセットが見つかりません")
        print(f"{'='*60}")
        print(f"データセットのパス: {DATA_DIR}")
        print("\nModelNet40データセットをダウンロードして配置してください：")
        print("\n1. データディレクトリを作成:")
        print(f"   mkdir -p {DATA_DIR}")
        print("\n2. ModelNet40をダウンロード:")
        print("   wget https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip")
        print("\n3. 解凍:")
        print(f"   unzip modelnet40_ply_hdf5_2048.zip -d {DATA_DIR.parent}")
        print("\n4. データ構造を確認:")
        print(f"   ls {DATA_DIR}/")
        print("   # 期待される出力: ply_data_train*.h5, ply_data_test*.h5")
        print(f"\n{'='*60}")
        return
    
    # 1. データセットの準備とタスク分割
    print(f"\nLoading ModelNet40 from {DATA_DIR}...")
    try:
        train_dataset = ModelNet40(str(DATA_DIR), split='train', num_points=1024)
        test_dataset = ModelNet40(str(DATA_DIR), split='test', num_points=1024)
    except Exception as e:
        print(f"\n❌ ERROR: データセットのロードに失敗しました")
        print(f"エラー: {e}")
        print(f"\nデータディレクトリの内容を確認してください:")
        print(f"  ls {DATA_DIR}/")
        return
    
    task_splitter = TaskSplitter(
        train_dataset, 
        base_classes=BASE_CLASSES, 
        increment_classes=INCREMENT_CLASSES, 
        k_shot=K_SHOT
    )
    
    num_tasks = len(task_splitter.tasks)
    print(f"Total tasks: {num_tasks} (1 Base + {num_tasks-1} Incremental)")
    
    # テストローダー (全テストデータを一度にロード)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 2. Incremental Learnerの初期化
    print(f"\n{'='*60}")
    print("Initializing Incremental Learner...")
    print(f"{'='*60}")
    learner = IncrementalLearner(
        device=device, 
        use_rag=USE_RAG
    )
    
    # 3. タスクループ
    task_accuracies = []
    
    for task_id in range(num_tasks):
        print(f"\n{'='*60}")
        print(f"Task {task_id}: {'Base' if task_id == 0 else f'Incremental (K={K_SHOT})'}")
        print(f"{'='*60}")
        
        # 3a. タスクのクラス名とIDを取得
        class_names, class_ids = task_splitter.get_class_names_for_task(task_id)
        print(f"Classes: {class_names}")
        
        # 3b. Learnerに新しいタスクをセットアップ (プロトタイプ作成)
        learner.setup_new_task(class_names, class_ids)
        
        # 3c. このタスク用の学習データセットを取得
        task_train_dataset = task_splitter.get_task_dataset(task_id, learner.active_global_to_task_map)
        task_train_loader = DataLoader(
            task_train_dataset, 
            batch_size=BATCH_SIZE, 
            shuffle=True, 
            num_workers=0  # CUDAエラー回避のため0に設定
        )

        # 3d. タスクの学習
        current_epochs = EPOCHS_PER_TASK if task_id == 0 else EPOCHS_PER_TASK // 2
        print(f"\nTraining for {current_epochs} epochs...")
        
        train_alignment_mlp(
            learner=learner,
            train_loader=task_train_loader,
            epochs=current_epochs,
            lr=1e-4
        )
        
        # 3e. 評価 (全既知クラスで評価)
        all_prototypes_tensor = learner.get_all_known_prototypes_tensor()
        known_class_indices = list(learner.known_prototypes.keys())
        
        print(f"\nEvaluating on {len(known_class_indices)} known classes...")
        accuracy = evaluate_fscil(
            learner=learner,
            test_loader=test_loader,
            all_known_prototypes_tensor=all_prototypes_tensor,
            known_class_indices=known_class_indices
        )
        
        print(f"\n{'='*60}")
        print(f"Task {task_id} Accuracy: {accuracy:.2f}%")
        print(f"{'='*60}")
        task_accuracies.append(accuracy)
        
        # チェックポイントの保存
        checkpoint_path = CHECKPOINT_DIR / f"task_{task_id}_checkpoint.pt"
        torch.save({
            'task_id': task_id,
            'alignment_mlp': learner.alignment_mlp.state_dict(),
            'known_prototypes': learner.known_prototypes,
            'accuracy': accuracy
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    # 最終結果
    print(f"\n{'='*60}")
    print("FSCIL Run Finished.")
    print(f"{'='*60}")
    print(f"Task Accuracies: {[f'{a:.2f}%' for a in task_accuracies]}")
    print(f"Average accuracy: {np.mean(task_accuracies):.2f}%")
    print(f"Final accuracy: {task_accuracies[-1]:.2f}%")
    if len(task_accuracies) > 1:
        forgetting = task_accuracies[0] - task_accuracies[-1]
        print(f"Forgetting: {forgetting:.2f}%")

if __name__ == "__main__":
    main()

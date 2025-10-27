import torch
import torch.nn as nn
from .models import AlignmentMLP, load_ulip_models
from .rag_prototype import generate_rich_prototype, get_simple_prototype
from .train import train_alignment_mlp, evaluate_fscil
from torch.utils.data import DataLoader
from .dataset import TaskSplitter, ALL_CLASSES, IDX_TO_CLASS

class IncrementalLearner:
    def __init__(self, device, use_rag=True, ulip_ckpt_path="ulip_checkpoint.pt"):
        self.device = device
        self.use_rag = use_rag
        
        # 1. ULIPモデルのロードと凍結
        (
            self.ulip_point_encoder,
            self.ulip_text_model,
            self.ulip_tokenizer,
            self.point_dim,
            self.text_dim
        ) = load_ulip_models(ulip_ckpt_path, device)
        
        # 2. 学習対象のアラインメントMLP
        self.alignment_mlp = AlignmentMLP(self.point_dim, self.text_dim).to(device)
        
        # 3. プロトタイプ管理
        # グローバルID（0-39）をキーとする
        self.known_prototypes = {} # {global_idx: tensor}
        
        # 4. 現在のタスク用マッピング
        self.active_global_to_task_map = {} # {global_idx: task_idx (0, 1...)}

    def setup_new_task(self, new_class_names: list, new_class_ids: list):
        """
        新しいタスク（クラス群）をセットアップし、プロトタイプを作成する
        """
        self.active_global_to_task_map.clear()
        
        print(f"\nSetting up new task with classes: {new_class_names}")

        for task_idx, (global_idx, class_name) in enumerate(zip(new_class_ids, new_class_names)):
            if global_idx not in self.known_prototypes:
                # このクラスが初めて登場した場合、プロトタイプを生成
                print(f"  Generating prototype for '{class_name}'...", end=" ")
                
                if self.use_rag:
                    try:
                        prototype = generate_rich_prototype(
                            class_name, 
                            self.ulip_text_model, 
                            self.ulip_tokenizer, 
                            self.device
                        )
                    except Exception as e:
                        print(f"\n    ⚠️  RAG failed ({e}), falling back to simple prototype")
                        prototype = get_simple_prototype(
                            class_name,
                            self.ulip_text_model,
                            self.ulip_tokenizer,
                            self.device
                        )
                else:
                    prototype = get_simple_prototype(
                        class_name,
                        self.ulip_text_model,
                        self.ulip_tokenizer,
                        self.device
                    )
                
                # CPUに保存してメモリ節約
                self.known_prototypes[global_idx] = prototype.cpu()
                print("✓")
            
            # 現在のタスク用のマッピングを作成
            self.active_global_to_task_map[global_idx] = task_idx
        
        print(f"Total known classes: {len(self.known_prototypes)}")

    def get_active_prototypes(self):
        """
        現在のタスクのプロトタイプを「タスクID順」で返す (Num_Active_Classes, D)
        """
        # {task_idx: global_idx}
        task_to_global_map = {v: k for k, v in self.active_global_to_task_map.items()}
        
        prototypes = []
        for task_idx in sorted(task_to_global_map.keys()):
            global_idx = task_to_global_map[task_idx]
            prototypes.append(self.known_prototypes[global_idx])
        return torch.stack(prototypes) # (CPU tensor)

    def get_all_known_prototypes_tensor(self):
        """
        これまでに学習した全てのプロトタイプを「グローバルID順」で返す
        """
        prototypes = []
        # グローバルIDの昇順でソート
        for global_idx in sorted(self.known_prototypes.keys()):
            prototypes.append(self.known_prototypes[global_idx])
        return torch.stack(prototypes).to(self.device) # (GPU tensor)

    def learn_task(
        self, 
        task_dataset, # このタスク専用のSubset
        epochs=100, 
        batch_size=32
    ):
        """
        単一タスクの学習を実行する
        """
        # 1. タスク用データローダーの準備
        # ラベルをタスク内ID (0, 1...) に変換するラッパー
        class RemappedDataset(Dataset):
            def __init__(self, subset, mapping):
                self.subset = subset
                self.mapping = mapping # {global_idx: task_idx}
            def __len__(self):
                return len(self.subset)
            def __getitem__(self, idx):
                pc, global_label = self.subset[idx]
                task_label = self.mapping[global_label]
                return pc, task_label

        train_dataset = RemappedDataset(task_dataset, self.active_global_to_task_map)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        
        # 2. MLPの学習
        train_alignment_mlp(self, train_loader, epochs)
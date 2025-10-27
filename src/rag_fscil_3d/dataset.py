import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from .utils import load_h5, PointCloudPreprocessor

# ModelNet40のクラスリスト
ALL_CLASSES = [
    "airplane", "bathtub", "bed", "bench", "bookshelf", 
    "bottle", "bowl", "car", "chair", "cone", 
    "cup", "curtain", "desk", "door", "dresser", 
    "flower_pot", "glass_box", "guitar", "keyboard", "lamp",
    "laptop", "mantel", "monitor", "night_stand", "person",
    "piano", "plant", "radio", "range_hood", "sink",
    "sofa", "stairs", "stool", "table", "tent",
    "toilet", "tv_stand", "vase", "wardrobe", "xbox"
]
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(ALL_CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(ALL_CLASSES)}

class ModelNet40(Dataset):
    """
    ModelNet40のHDF5ファイルをロードするデータセットクラス。
    """
    def __init__(self, data_dir, split='train', num_points=1024):
        self.data_dir = data_dir
        self.split = split
        self.preprocessor = PointCloudPreprocessor(num_points=num_points)
        
        h5_files = glob.glob(os.path.join(self.data_dir, f'ply_data_{split}*.h5'))
        
        all_data = []
        all_labels = []
        for h5_file in h5_files:
            data, label = load_h5(h5_file)
            all_data.append(data)
            all_labels.append(label)
            
        self.data = np.concatenate(all_data, axis=0) # (Num_Samples, Num_Points, 3)
        self.labels = np.concatenate(all_labels, axis=0).squeeze() # (Num_Samples,)
        
        print(f"Loaded ModelNet40 {split} split: {len(self.data)} samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        point_cloud = self.data[idx]
        label = self.labels[idx]
        
        # 前処理 (Numpy -> Tensor)
        processed_pc = self.preprocessor(point_cloud)
        
        return processed_pc, int(label)

class TaskSplitter:
    """
    データセットをFSCILタスクに分割するクラス。
    """
    def __init__(self, full_dataset, base_classes=20, increment_classes=4, k_shot=5):
        self.full_dataset = full_dataset
        self.base_classes = base_classes
        self.increment_classes = increment_classes
        self.k_shot = k_shot
        
        self.class_order = list(range(40))
        np.random.shuffle(self.class_order) # クラス順をシャッフル
        
        self.tasks = []
        self._split_tasks()

    def _split_tasks(self):
        # クラスごとのインデックスを収集
        self.indices_by_class = {i: [] for i in range(40)}
        for i, (_, label) in enumerate(self.full_dataset):
            self.indices_by_class[label].append(i)

        # タスク0 (Base)
        base_class_ids = self.class_order[:self.base_classes]
        base_indices = []
        for cid in base_class_ids:
            base_indices.extend(self.indices_by_class[cid]) # 全データを使用
        self.tasks.append(base_indices)
        
        # タスク1以降 (Few-Shot)
        num_inc_tasks = (40 - self.base_classes) // self.increment_classes
        for i in range(num_inc_tasks):
            start = self.base_classes + i * self.increment_classes
            end = start + self.increment_classes
            inc_class_ids = self.class_order[start:end]
            
            inc_indices = []
            for cid in inc_class_ids:
                # k-shotサンプリング
                class_samples = np.random.choice(
                    self.indices_by_class[cid], self.k_shot, replace=False
                )
                inc_indices.extend(class_samples)
            self.tasks.append(inc_indices)

    def get_task_dataset(self, task_id, class_mapping):
        """
        指定されたタスクIDのSubsetとクラスマッピングを返す
        """
        indices = self.tasks[task_id]
        task_dataset = Subset(self.full_dataset, indices)
        # ラベルをタスク内IDにマッピング
        return TaskDatasetWrapper(task_dataset, class_mapping)

    def get_class_names_for_task(self, task_id):
        if task_id == 0:
            class_ids = self.class_order[:self.base_classes]
        else:
            start = self.base_classes + (task_id - 1) * self.increment_classes
            end = start + self.increment_classes
            class_ids = self.class_order[start:end]
            
        return [IDX_TO_CLASS[cid] for cid in class_ids], class_ids


class TaskDatasetWrapper(Dataset):
    """
    グローバルラベルをタスク内ラベルにマッピングするラッパー
    """
    def __init__(self, base_dataset, global_to_task_map):
        """
        Args:
            base_dataset: 元のデータセット
            global_to_task_map: {global_id: task_id} のマッピング辞書
        """
        self.base_dataset = base_dataset
        self.global_to_task_map = global_to_task_map
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        point_cloud, global_label = self.base_dataset[idx]
        # グローバルラベルをタスク内ラベルに変換
        # global_labelがtensorの場合とintの場合に対応
        if isinstance(global_label, torch.Tensor):
            global_label_int = global_label.item()
        else:
            global_label_int = int(global_label)
        
        task_label = self.global_to_task_map[global_label_int]
        return point_cloud, torch.tensor(task_label, dtype=torch.long)

        return [IDX_TO_CLASS[cid] for cid in class_ids], class_ids
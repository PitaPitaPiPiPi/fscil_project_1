import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

def train_alignment_mlp(learner, train_loader, epochs=100, lr=1e-4):
    """
    現在のアクティブなクラスを用いてアラインメントMLPを学習する
    
    Args:
        learner: IncrementalLearnerインスタンス
        train_loader: 学習用DataLoader
        epochs: エポック数
        lr: 学習率
    """
    device = learner.device
    learner.alignment_mlp.to(device)
    learner.alignment_mlp.train()
    
    optimizer = optim.Adam(learner.alignment_mlp.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # コサイン埋め込み損失
    loss_fn = nn.CosineEmbeddingLoss()
    
    # 現在のタスクのテキストプロトタイプ（学習中は固定）
    target_prototypes_cpu = learner.get_active_prototypes()
    target_prototypes_gpu = target_prototypes_cpu.to(device)

    print(f"Training AlignmentMLP for {epochs} epochs...")
    
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for point_clouds, labels in pbar:
            point_clouds = point_clouds.to(device)  # (B, N_Points, 3)
            labels = labels.to(device)  # (B,) タスク内ラベル（0, 1, 2, ...）
            
            # 1. 点群特徴の抽出（凍結E_p）
            with torch.no_grad():
                point_features = learner.ulip_point_encoder(point_clouds)  # (B, POINT_DIM)
            
            # 2. アラインメントMLPによる射影
            aligned_features = learner.alignment_mlp(point_features)  # (B, TEXT_DIM)
            aligned_features = F.normalize(aligned_features, p=2, dim=-1)
            
            # 3. 対応するテキストプロトタイプの取得
            target_prototypes = target_prototypes_gpu[labels]  # (B, TEXT_DIM)
            
            # 4. 損失計算（target=1で類似度を最大化）
            target_ones = torch.ones(labels.size(0), device=device)
            loss = loss_fn(aligned_features, target_prototypes, target_ones)
            
            # 5. 最適化ステップ
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.alignment_mlp.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{total_loss / num_batches:.4f}"})
        
        scheduler.step()
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.4f}")
    
    print("MLP training finished.")


def evaluate_fscil(learner, test_loader, all_known_prototypes_tensor, known_class_indices):
    """
    FSCILの評価: これまで学習した「全て」のクラスで精度を測定する
    
    Args:
        learner: IncrementalLearnerインスタンス
        test_loader: テスト用DataLoader
        all_known_prototypes_tensor: (Num_Known_Classes, TEXT_DIM) 全既知プロトタイプ
        known_class_indices: 既知クラスのグローバルIDリスト
    
    Returns:
        accuracy: 精度（%）
    """
    device = learner.device
    learner.alignment_mlp.to(device)
    learner.alignment_mlp.eval()
    
    all_preds = []
    all_global_labels = []
    
    with torch.no_grad():
        for point_clouds, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            point_clouds = point_clouds.to(device)  # (B, N_Points, 3)
            # labels は元のグローバルラベル（0-39）
            
            # 1. 点群特徴の抽出と射影
            point_features = learner.ulip_point_encoder(point_clouds)  # (B, POINT_DIM)
            aligned_features = learner.alignment_mlp(point_features)  # (B, TEXT_DIM)
            aligned_features = F.normalize(aligned_features, p=2, dim=-1)
            
            # 2. 全既知プロトタイプとの類似度計算
            # (B, TEXT_DIM) @ (TEXT_DIM, Num_Known) -> (B, Num_Known)
            similarity_scores = aligned_features @ all_known_prototypes_tensor.T
            
            # 3. 予測（プロトタイプインデックス -> グローバルクラスIDへ変換）
            prototype_indices = torch.argmax(similarity_scores, dim=1)  # (B,)
            
            # known_class_indicesを使って予測をグローバルIDに変換
            preds = torch.tensor([known_class_indices[idx] for idx in prototype_indices.cpu().numpy()], 
                                device=device)
            
            all_preds.append(preds.cpu())
            all_global_labels.append(labels.cpu())
    
    all_preds = torch.cat(all_preds)
    all_global_labels = torch.cat(all_global_labels)
    
    # 4. 精度計算（現在知っているクラスのみを対象）
    known_class_tensor = torch.tensor(known_class_indices)
    mask = torch.isin(all_global_labels, known_class_tensor)
    
    if mask.sum() == 0:
        return 0.0  # 評価対象データがない
    
    correct = (all_preds[mask] == all_global_labels[mask]).sum().item()
    total = mask.sum().item()
    
    accuracy = 100.0 * correct / total
    return accuracy
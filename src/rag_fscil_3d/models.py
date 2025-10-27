import torch
import torch.nn as nn
import os

# --- ULIPモデルのロード ---
# 指示: ChatGPTは、ULIPの公式リポジトリからモデル定義をインポートすること。
# 例: ULIPリポジトリが 'ulip_lib' としてパス上にあると仮定
# from ulip_lib.models import PointBERT, TextEncoder # 仮のインポート
# ここでは、インポートが成功したと仮定してダミークラスを定義するが、
# ChatGPTはこれを「本物のインポート」に置き換えること。

# === ChatGPTが置き換えるべきダミー定義 ===
# 目的のインターフェースを示すためのダミー
class DummyPointEncoder(nn.Module):
    def __init__(self, dim=768, num_points=2048):
        super().__init__()
        self.dim = dim
        self.num_points = num_points
        # より柔軟な入力サイズ対応
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, dim, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(dim)
        
    def forward(self, pc_tensor):
        # pc_tensor: (B, N, 3) -> (B, 3, N)
        pc_tensor = pc_tensor.transpose(2, 1)
        
        x = torch.relu(self.bn1(self.conv1(pc_tensor)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        
        # Max pooling
        x = torch.max(x, 2)[0]  # (B, dim)
        return x

class DummyTextEncoder(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.dim = dim
        # CLIP tokenizerの最大語彙サイズ + 余裕を持たせる
        self.embedding = nn.Embedding(50000, 512)  # 語彙サイズを大きめに設定
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True),
            num_layers=2
        )
        self.fc = nn.Linear(512, dim)
        
    def forward(self, input_ids, attention_mask=None):
        # input_ids: (B, seq_len)
        # インデックスが範囲外の場合はクリップ
        input_ids = torch.clamp(input_ids, 0, 49999)
        x = self.embedding(input_ids)  # (B, seq_len, 512)
        x = self.transformer(x)  # (B, seq_len, 512)
        # [CLS]トークン（最初のトークン）を使用
        x = x[:, 0, :]  # (B, 512)
        x = self.fc(x)  # (B, dim)
        return x

# === ここまで置き換える ===


def load_ulip_models(checkpoint_path, device):
    """
    ULIPの公式チェックポイントから凍結済みのモデルをロードする
    チェックポイントがない場合はダミーモデルを使用
    """
    # 仮の次元数
    POINT_DIM = 768
    TEXT_DIM = 512 
    
    # 1. チェックポイントの確認
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  WARNING: ULIP checkpoint not found at {checkpoint_path}")
        print(f"⚠️  Using dummy encoders for development/testing")
        print(f"⚠️  For real experiments, please provide ULIP checkpoint")
        
        # ダミーモデルを使用
        point_encoder = DummyPointEncoder(dim=POINT_DIM)
        text_model = DummyTextEncoder(dim=TEXT_DIM)
        
        # ダミーのトークナイザー
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
        # モデルを凍結
        for param in point_encoder.parameters():
            param.requires_grad = False
        for param in text_model.parameters():
            param.requires_grad = False
        
        point_encoder.to(device).eval()
        text_model.to(device).eval()
        
        print("✓ Dummy models loaded and frozen.")
        
        return point_encoder, text_model, tokenizer, POINT_DIM, TEXT_DIM
    
    # 2. 実際のチェックポイントをロード
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu')) 
    
    point_encoder = DummyPointEncoder(dim=POINT_DIM)
    text_model = DummyTextEncoder(dim=TEXT_DIM)
    
    # 3. パラメータのロード
    #    ULIPのチェックポイントのキー構造に合わせてロードすること
    # 例:
    # point_encoder_state_dict = {k.replace('point_encoder.', ''): v for k, v in checkpoint['model'].items() if k.startswith('point_encoder.')}
    # point_encoder.load_state_dict(point_encoder_state_dict)
    # text_model_state_dict = {k.replace('text_model.', ''): v for k, v in checkpoint['model'].items() if k.startswith('text_model.')}
    # text_model.load_state_dict(text_model_state_dict)
    
    print("Warning: Using Dummy Encoders. ChatGPT must replace with real ULIP imports.")

    # 4. 全てのパラメータを凍結
    for param in text_model.parameters():
        param.requires_grad = False
    for param in point_encoder.parameters():
        param.requires_grad = False
        
    text_model.to(device).eval()
    point_encoder.to(device).eval()
    
    print("ULIP models (Text & Point) loaded and frozen.")
    
    # ULIPのテキストプロセッサ（Tokenizer）も必要
    # CLIPのTokenizerを使用
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    return point_encoder, text_model, tokenizer, POINT_DIM, TEXT_DIM


class AlignmentMLP(nn.Module):
    """
    点群特徴空間 (POINT_DIM) からテキスト特徴空間 (TEXT_DIM) へ
    射影するアラインメントMLP。
    """
    def __init__(self, input_dim, output_dim):
        super(AlignmentMLP, self).__init__()
        hidden_dim = (input_dim + output_dim) // 2
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        # x: (B, input_dim) のグローバル点群特徴量
        return self.layers(x)
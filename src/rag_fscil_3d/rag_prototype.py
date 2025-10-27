import torch
import torch.nn.functional as F
from transformers import (
    T5ForConditionalGeneration, 
    T5Tokenizer,
    RagTokenizer,
    RagRetriever,
    RagTokenForGeneration
)
import os

# ============================================================================
# 知識ベース: ModelNet40クラスの詳細な幾何学的特徴
# ============================================================================
GEOMETRIC_KNOWLEDGE_DB = {
    "airplane": {
        "shape": "aerodynamic vehicle with fixed wings extending from fuselage",
        "features": ["long cylindrical fuselage", "swept wings with airfoil cross-section", "vertical and horizontal tail stabilizers", "streamlined nose cone"],
        "distinctive": "bilateral symmetry along longitudinal axis, high aspect ratio wings, tapering fuselage"
    },
    "bathtub": {
        "shape": "elongated basin with curved bottom and raised sides",
        "features": ["rectangular outline with rounded corners", "concave interior surface", "drainage fixtures at one end", "smooth interior walls"],
        "distinctive": "deep concave structure, ergonomic curved bottom, oval or rectangular top opening"
    },
    "bed": {
        "shape": "horizontal rectangular platform for sleeping",
        "features": ["flat horizontal surface", "headboard at one end", "supporting frame or legs", "raised edges"],
        "distinctive": "large flat rectangular top surface, vertical headboard, low to ground placement"
    },
    "bench": {
        "shape": "elongated seating surface without backrest",
        "features": ["long horizontal plank or surface", "multiple supporting legs", "simple geometric form", "uniform width"],
        "distinctive": "extended length for multiple people, no backrest or armrests, parallel supporting structures"
    },
    "bookshelf": {
        "shape": "vertical storage unit with horizontal shelves",
        "features": ["multiple parallel horizontal planes", "vertical side supports", "regular grid pattern", "open front access"],
        "distinctive": "stacked horizontal compartments, vertical rectangular frame, evenly spaced shelves"
    },
    "bottle": {
        "shape": "cylindrical container with narrow neck",
        "features": ["rotational symmetry around vertical axis", "wider base tapering to narrow opening", "distinct neck and body sections", "circular cross-sections"],
        "distinctive": "strong vertical orientation, neck-to-body transition, perfect cylindrical symmetry"
    },
    "bowl": {
        "shape": "hemispherical concave container",
        "features": ["circular rim opening", "smooth curved interior", "rounded bottom", "radial symmetry"],
        "distinctive": "deep concave curvature, circular opening, smooth continuous surface without edges"
    },
    "car": {
        "shape": "four-wheeled vehicle with enclosed cabin",
        "features": ["rectangular chassis", "four wheels at corners", "windowed passenger compartment", "distinct hood and trunk sections"],
        "distinctive": "low profile box structure, bilateral symmetry, horizontal orientation, four wheel placement"
    },
    "chair": {
        "shape": "single-person seat with vertical backrest",
        "features": ["horizontal seat surface", "vertical back support", "four legs", "right angles between seat and back"],
        "distinctive": "vertical backrest distinguishes from stool, L-shaped side profile, supporting legs"
    },
    "cone": {
        "shape": "geometric solid tapering from circular base to apex",
        "features": ["circular base", "pointed apex", "straight slanted sides", "rotational symmetry"],
        "distinctive": "perfect conical geometry, smooth linear taper, single apex point, circular base"
    },
    "cup": {
        "shape": "small cylindrical container with handle",
        "features": ["circular rim", "vertical or slightly tapered walls", "protruding handle", "small volume"],
        "distinctive": "vertical cylindrical body, attached handle loop, open circular top"
    },
    "curtain": {
        "shape": "hanging fabric with vertical folds",
        "features": ["vertical draped surface", "wave-like ripples", "soft flowing contours", "irregular folding patterns"],
        "distinctive": "soft organic folds, vertical hanging orientation, irregular wavy surface texture"
    },
    "desk": {
        "shape": "work table with storage compartments",
        "features": ["large flat horizontal surface", "drawer compartments", "leg supports", "rectangular form"],
        "distinctive": "horizontal work surface with integrated storage drawers, functional workspace geometry"
    },
    "door": {
        "shape": "rectangular panel with hinges and handle",
        "features": ["flat rectangular surface", "hinges on one vertical edge", "handle or knob fixture", "minimal thickness"],
        "distinctive": "thin flat rectangular panel, asymmetric handle placement, hinge alignment on one side"
    },
    "dresser": {
        "shape": "chest of drawers stacked vertically",
        "features": ["multiple horizontal drawer units", "rectangular cabinet structure", "flat top surface", "vertical stacking"],
        "distinctive": "multiple stacked rectangular drawers, vertical cabinet form, uniform drawer spacing"
    },
    "flower_pot": {
        "shape": "tapered cylindrical planter container",
        "features": ["circular opening at top", "tapered body narrowing downward", "drainage hole at base", "thick walls"],
        "distinctive": "inverted truncated cone shape, wider top than bottom, vertical orientation"
    },
    "glass_box": {
        "shape": "transparent rectangular container",
        "features": ["six flat rectangular faces", "right angle corners", "cubic or box proportions", "thin walls"],
        "distinctive": "perfect rectangular geometry, flat parallel surfaces, sharp right-angled edges"
    },
    "guitar": {
        "shape": "stringed instrument with hourglass body",
        "features": ["hourglass or figure-eight body", "long thin neck", "headstock with tuning pegs", "sound hole in body"],
        "distinctive": "distinctive hourglass body curve, elongated neck, organic flowing contours"
    },
    "keyboard": {
        "shape": "rectangular array of keys",
        "features": ["grid pattern of buttons", "flat horizontal base", "regular key spacing", "rectangular outline"],
        "distinctive": "dense regular grid of small rectangular protrusions, flat overall profile"
    },
    "lamp": {
        "shape": "light fixture with base and shade",
        "features": ["supporting base or stand", "vertical stem", "wider shade at top", "bulb housing"],
        "distinctive": "vertical structure with wider top, base-to-shade proportion, functional lighting geometry"
    },
    "laptop": {
        "shape": "clamshell portable computer",
        "features": ["two flat rectangular panels", "hinged connection", "keyboard on bottom panel", "screen on top panel"],
        "distinctive": "hinged dual-panel design, thin flat rectangular components, bilateral symmetry"
    },
    "mantel": {
        "shape": "horizontal shelf with decorative molding",
        "features": ["long horizontal platform", "decorative front edge", "supports or corbels", "wall-mounted"],
        "distinctive": "extended horizontal ledge, decorative front facade, rectangular shelf profile"
    },
    "monitor": {
        "shape": "flat screen display with stand",
        "features": ["thin rectangular screen panel", "supporting base or stand", "slight backward tilt", "minimal depth"],
        "distinctive": "thin flat vertical rectangle, supporting stand at bottom, landscape orientation"
    },
    "night_stand": {
        "shape": "small bedside storage cabinet",
        "features": ["compact rectangular form", "drawer or shelf storage", "flat top surface", "short legs"],
        "distinctive": "small cubic proportions, single drawer or shelf, compact footprint"
    },
    "person": {
        "shape": "bipedal humanoid figure",
        "features": ["head at top", "torso in center", "two arms extending from shoulders", "two legs supporting body"],
        "distinctive": "vertical bipedal posture, bilateral symmetry, head-torso-limbs structure"
    },
    "piano": {
        "shape": "large keyboard instrument with cabinet",
        "features": ["keyboard with many keys", "large resonating chamber", "rectangular cabinet", "pedals at base"],
        "distinctive": "horizontal keyboard array, large box resonator, distinctive key pattern"
    },
    "plant": {
        "shape": "organic branching structure",
        "features": ["central stem or trunk", "branching limbs", "leaf clusters", "irregular organic form"],
        "distinctive": "irregular branching patterns, organic asymmetry, natural growth structure"
    },
    "radio": {
        "shape": "box-shaped audio device",
        "features": ["rectangular housing", "speaker grille", "control knobs or buttons", "compact form"],
        "distinctive": "cubic or rectangular box, front speaker panel, control interface"
    },
    "range_hood": {
        "shape": "ventilation canopy above stove",
        "features": ["wide canopy or hood shape", "tapered or curved profile", "mounted above surface", "intake vents"],
        "distinctive": "wide top canopy narrowing downward, trapezoidal or curved profile"
    },
    "sink": {
        "shape": "basin with plumbing fixtures",
        "features": ["concave bowl", "faucet mounting", "drainage opening", "rim edge"],
        "distinctive": "deep concave basin, integrated faucet fixture, drainage hole at bottom"
    },
    "sofa": {
        "shape": "long upholstered seating for multiple people",
        "features": ["extended horizontal seating surface", "backrest along length", "armrests at ends", "cushioned form"],
        "distinctive": "elongated horizontal form, continuous backrest, armrests at both ends"
    },
    "stairs": {
        "shape": "stepped ascending structure",
        "features": ["series of horizontal treads", "vertical risers", "parallel alignment", "ascending angle"],
        "distinctive": "regular stepped pattern, consistent tread depth, linear ascending arrangement"
    },
    "stool": {
        "shape": "seat without back or arms",
        "features": ["circular or square seat surface", "three or four supporting legs", "no backrest", "compact form"],
        "distinctive": "simple seat with no backrest, minimal supporting structure, circular top"
    },
    "table": {
        "shape": "horizontal surface supported by legs",
        "features": ["large flat top surface", "four legs at corners", "rectangular or circular top", "minimal vertical structure"],
        "distinctive": "dominant horizontal surface, corner leg placement, simple geometric form"
    },
    "tent": {
        "shape": "portable peaked shelter",
        "features": ["triangular or dome profile", "sloped fabric sides", "peaked roof", "ground-level base"],
        "distinctive": "peaked or dome roof, triangular side profile, fabric construction"
    },
    "toilet": {
        "shape": "plumbing fixture with bowl and tank",
        "features": ["curved bowl basin", "water tank at rear", "seat rim", "bowl opening"],
        "distinctive": "two-part structure with bowl and tank, curved ceramic bowl, rear tank"
    },
    "tv_stand": {
        "shape": "low media furniture",
        "features": ["horizontal rectangular platform", "storage shelves or cabinets", "low height", "wide surface"],
        "distinctive": "low horizontal profile, wide top surface, integrated storage compartments"
    },
    "vase": {
        "shape": "decorative container with narrow base",
        "features": ["narrow base widening upward", "circular cross-section", "smooth curved profile", "open top"],
        "distinctive": "elegant curved profile, wider opening than base, vertical orientation"
    },
    "wardrobe": {
        "shape": "tall storage cabinet with doors",
        "features": ["tall vertical rectangular cabinet", "front-opening doors", "interior hanging space", "large enclosed volume"],
        "distinctive": "tall vertical cabinet, door panels on front, human-height scale"
    },
    "xbox": {
        "shape": "gaming console box",
        "features": ["rectangular box shape", "ventilation slots or grilles", "compact proportions", "rounded edges"],
        "distinctive": "compact rectangular box, ventilation pattern, rounded corners"
    }
}

# ============================================================================
# RAGモデルの初期化（グローバル変数）
# ============================================================================
_rag_model = None
_rag_tokenizer = None
_t5_model = None
_t5_tokenizer = None
_rag_initialized = False

def initialize_rag_models(device, use_full_rag=False):
    """
    RAGモデルを初期化
    
    Args:
        device: 使用するデバイス
        use_full_rag: True=完全なRAG (HuggingFace RAG), False=T5ベースの簡易RAG
    """
    global _rag_model, _rag_tokenizer, _t5_model, _t5_tokenizer, _rag_initialized
    
    if _rag_initialized:
        return
    
    try:
        if use_full_rag:
            # 完全なHuggingFace RAG実装
            print("Initializing full RAG model (this may take a while)...")
            _rag_tokenizer = RagTokenizer.from_pretrained("facebook/rag-token-nq")
            _rag_model = RagTokenForGeneration.from_pretrained("facebook/rag-token-nq")
            _rag_model.to(device)
            _rag_model.eval()
            print("Full RAG model loaded successfully.")
        else:
            # T5ベースの簡易RAG実装
            print("Initializing T5-based RAG model...")
            _t5_tokenizer = T5Tokenizer.from_pretrained("t5-base")
            _t5_model = T5ForConditionalGeneration.from_pretrained("t5-base")
            _t5_model.to(device)
            _t5_model.eval()
            print("T5-based RAG model loaded successfully.")
        
        _rag_initialized = True
        
    except Exception as e:
        print(f"Warning: Could not load RAG model: {e}")
        print("Will fall back to simple prompts.")
        _rag_initialized = False

def retrieve_knowledge(class_name):
    """
    知識ベースから関連情報を取得（RAGのRetrievalステップ）
    
    Args:
        class_name: クラス名
        
    Returns:
        retrieved_text: 取得された知識テキスト
    """
    if class_name not in GEOMETRIC_KNOWLEDGE_DB:
        return f"A 3D object with geometric structure and spatial features."
    
    knowledge = GEOMETRIC_KNOWLEDGE_DB[class_name]
    
    # 構造化された知識を自然言語テキストに変換
    retrieved_text = f"The {class_name} is {knowledge['shape']}. "
    retrieved_text += f"Key features include: {', '.join(knowledge['features'])}. "
    retrieved_text += f"Distinctive characteristics: {knowledge['distinctive']}."
    
    return retrieved_text

def augment_with_retrieval(class_name, retrieved_knowledge):
    """
    取得した知識でプロンプトを拡張（RAGのAugmentationステップ）
    
    Args:
        class_name: クラス名
        retrieved_knowledge: 取得された知識
        
    Returns:
        augmented_prompt: 拡張されたプロンプト
    """
    # T5用のタスクプレフィックスを含む拡張プロンプト
    augmented_prompt = (
        f"summarize the key geometric features that distinguish {class_name} from other objects: "
        f"{retrieved_knowledge}"
    )
    
    return augmented_prompt

def generate_rich_description(augmented_prompt, device, max_length=60):
    """
    LLMで識別的な記述を生成（RAGのGenerationステップ）
    
    Args:
        augmented_prompt: 拡張されたプロンプト
        device: デバイス
        max_length: 生成する最大長
        
    Returns:
        generated_text: 生成されたリッチな記述
    """
    if _t5_model is None or _t5_tokenizer is None:
        # フォールバック: 知識ベースから直接抽出
        return "geometric object with distinctive structural features"
    
    # T5でテキスト生成
    inputs = _t5_tokenizer(
        augmented_prompt,
        return_tensors="pt",
        max_length=256,
        truncation=True
    ).to(device)
    
    with torch.no_grad():
        outputs = _t5_model.generate(
            inputs.input_ids,
            max_length=max_length,
            num_beams=5,
            early_stopping=True,
            no_repeat_ngram_size=3,
            temperature=0.8,
            do_sample=False,
            length_penalty=1.0
        )
    
    generated_text = _t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return generated_text

def get_ulip_text_features(prompts, ulip_text_model, ulip_tokenizer, device):
    """
    プロンプトリストを受け取り、ULIPテキスト特徴量を返す
    
    Args:
        prompts: プロンプトのリスト
        ulip_text_model: ULIPのテキストエンコーダ
        ulip_tokenizer: ULIPのトークナイザー
        device: デバイス
        
    Returns:
        text_features: テキスト特徴量 (B, TEXT_DIM)
    """
    ulip_text_model.to(device)
    
    # CLIPトークナイザーでエンコード
    inputs = ulip_tokenizer(
        prompts,
        padding='max_length',
        truncation=True,
        max_length=77,
        return_tensors="pt"
    )
    
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)
    
    with torch.no_grad():
        text_features = ulip_text_model(input_ids, attention_mask)
    
    return text_features

def get_simple_prototype(class_name, ulip_text_model, ulip_tokenizer, device):
    """
    ベースライン: "a point cloud of [CLASS]" 形式の単純なプロトタイプを生成
    
    Args:
        class_name: クラス名
        ulip_text_model: ULIPのテキストエンコーダ
        ulip_tokenizer: ULIPのトークナイザー
        device: デバイス
        
    Returns:
        prototype: 正規化されたプロトタイプベクトル (TEXT_DIM,)
    """
    prompt = f"a point cloud of {class_name}"
    features = get_ulip_text_features([prompt], ulip_text_model, ulip_tokenizer, device)
    prototype = F.normalize(features, p=2, dim=-1)
    return prototype.squeeze(0)

def generate_rich_prototype(class_name, ulip_text_model, ulip_tokenizer, device, use_rag=True):
    """
    RAG: 外部知識を用いてリッチなテキスト記述を生成し、プロトタイプを作成する
    
    完全なRAGの3ステップを実装:
    1. Retrieval: 知識ベースから関連情報を取得
    2. Augmentation: 取得した知識でプロンプトを拡張
    3. Generation: LLMで識別的な記述を生成
    
    Args:
        class_name: クラス名
        ulip_text_model: ULIPのテキストエンコーダ
        ulip_tokenizer: ULIPのトークナイザー
        device: デバイス
        use_rag: RAGを使用するかどうか
        
    Returns:
        prototype: 正規化されたプロトタイプベクトル (TEXT_DIM,)
    """
    if not use_rag:
        # RAG無効時は単純なプロトタイプを返す
        return get_simple_prototype(class_name, ulip_text_model, ulip_tokenizer, device)
    
    # RAGモデルの初期化（初回のみ）
    if not _rag_initialized:
        initialize_rag_models(device, use_full_rag=False)
    
    if not _rag_initialized:
        # RAGモデルのロードに失敗した場合はフォールバック
        print(f"RAG unavailable for {class_name}, using simple prototype.")
        return get_simple_prototype(class_name, ulip_text_model, ulip_tokenizer, device)
    
    # ===== RAGの3ステップ =====
    
    # 1. (R) Retrieval: 知識ベースから幾何学的特徴を取得
    retrieved_knowledge = retrieve_knowledge(class_name)
    
    # 2. (A) Augmentation: 取得した知識でプロンプトを拡張
    augmented_prompt = augment_with_retrieval(class_name, retrieved_knowledge)
    
    # 3. (G) Generation: LLMで識別的な要約を生成
    rich_description = generate_rich_description(augmented_prompt, device, max_length=60)
    
    # 4. 最終プロンプトの作成
    # 生成された記述を活用した識別的なプロンプト
    final_prompt = f"a 3D point cloud of {class_name}, which is {rich_description}"
    
    print(f"[RAG] {class_name:15s} -> {rich_description[:70]}...")
    
    # 5. ULIPテキストエンコーダでエンコードしてプロトタイプ化
    features = get_ulip_text_features([final_prompt], ulip_text_model, ulip_tokenizer, device)
    prototype = F.normalize(features, p=2, dim=-1)
    
    return prototype.squeeze(0)

def batch_generate_prototypes(class_names, ulip_text_model, ulip_tokenizer, device, use_rag=True):
    """
    複数クラスのプロトタイプを一括生成（効率化のため）
    
    Args:
        class_names: クラス名のリスト
        ulip_text_model: ULIPのテキストエンコーダ
        ulip_tokenizer: ULIPのトークナイザー
        device: デバイス
        use_rag: RAGを使用するかどうか
        
    Returns:
        prototypes: プロトタイプのリスト
    """
    prototypes = []
    
    for class_name in class_names:
        prototype = generate_rich_prototype(
            class_name,
            ulip_text_model,
            ulip_tokenizer,
            device,
            use_rag=use_rag
        )
        prototypes.append(prototype)
    
    return prototypes
"""RAG-based Few-Shot Class-Incremental Learning for 3D Point Clouds."""

__version__ = "0.1.0"

from .dataset import ModelNet40, TaskSplitter, ALL_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from .models import AlignmentMLP, load_ulip_models
from .learner import IncrementalLearner
from .utils import PointCloudPreprocessor, load_h5, pc_normalize, farthest_point_sample

# Note: RAGPrototypeManager and train functions should be imported 
# from their respective modules when needed

__all__ = [
    "ModelNet40",
    "TaskSplitter",
    "ALL_CLASSES",
    "CLASS_TO_IDX",
    "IDX_TO_CLASS",
    "AlignmentMLP",
    "load_ulip_models",
    "IncrementalLearner",
    "PointCloudPreprocessor",
    "load_h5",
    "pc_normalize",
    "farthest_point_sample",
]

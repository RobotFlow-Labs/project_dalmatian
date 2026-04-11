"""Dataset loaders + synthetic pipeline writers for DALMATIAN.

Public datasets supported:
  - VisDrone (COCO-style annotations + image dirs)
  - UAVDT (MOT txt + image dirs)
  - Internal 1.8M MegaUAV (YOLO format)

All loaders return an iterable of ``ImageLayout`` objects so the preprocessing
and trainer stages consume one uniform representation.
"""

from .megauav import MegaUAVLoader
from .splits import SplitIndices, make_splits
from .synthetic import SyntheticSampleRecord, write_layout_shard
from .uavdt import UAVDTLoader
from .visdrone import VisDroneLoader

__all__ = [
    "MegaUAVLoader",
    "SplitIndices",
    "make_splits",
    "SyntheticSampleRecord",
    "write_layout_shard",
    "UAVDTLoader",
    "VisDroneLoader",
]

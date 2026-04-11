"""FLUX-conditioned diffusion trainer scaffold for DALMATIAN.

Implements the structural pieces of the paper's Sec. 4.1 + Appx. A.1 training
recipe. Designed to be runnable only once the FLUX.1-dev weights and the public
UAV datasets are staged on shared storage. Running it without those assets is a
hard failure by design — we do not silently fall back to synthetic noise.
"""

from .conditioning import ConditionBundle, UAVGenConditioning
from .dataset import UAVGenSample, UAVLayoutDataset
from .scheduler import FlowMatchingSchedule, build_scheduler
from .trainer import TrainState, UAVGenTrainer

__all__ = [
    "ConditionBundle",
    "UAVGenConditioning",
    "UAVGenSample",
    "UAVLayoutDataset",
    "FlowMatchingSchedule",
    "build_scheduler",
    "TrainState",
    "UAVGenTrainer",
]

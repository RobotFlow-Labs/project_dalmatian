"""Config loading for DALMATIAN."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


class ProjectConfig(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperConfig(BaseModel):
    title: str
    short_name: str
    arxiv_id: str
    github: str
    published_pdf: str


class ComputeConfig(BaseModel):
    backend: Literal["auto", "mlx", "cuda", "cpu"]
    batch_size_mlx: int
    batch_size_cuda: int


class VerificationConfig(BaseModel):
    status: str
    public_code_available: bool
    citations: int
    shared_public_datasets_present: bool
    cto_review_required: bool


class YOLO26Config(BaseModel):
    model: str
    finetuned: str
    imgsz: int


class GenerationConfig(BaseModel):
    train_resolution: int
    learning_rate: float
    main_paper_iterations: int
    supplement_steps: int
    batch_size: int
    pretrained_diffusion: str


class PrototypeSelectionConfig(BaseModel):
    tau_det: float
    alpha: float
    latent_percentile: float


class FocalRegionConfig(BaseModel):
    candidate_resolutions: list[int]
    default_resolution: int
    cluster_count: int


class LabelRefinementConfig(BaseModel):
    tau_ref: float
    alpha: float
    beta: float
    gamma: float


class DetectorTrainingConfig(BaseModel):
    paper_general_detector: str
    paper_uav_detector: str
    adaptation_detector: str
    gfl_epochs: int
    gfl_batch_size: int
    gfl_learning_rate: float
    uav_detector_epochs: int
    uav_detector_learning_rate: float


class PathsConfig(BaseModel):
    dataset_volume: str
    papers: str
    repositories: str
    synthetic: str


class DalmatianConfig(BaseModel):
    project: ProjectConfig
    paper: PaperConfig
    compute: ComputeConfig
    verification: VerificationConfig
    yolo26: YOLO26Config
    generation: GenerationConfig
    prototype_selection: PrototypeSelectionConfig
    focal_region: FocalRegionConfig
    label_refinement: LabelRefinementConfig
    detector_training: DetectorTrainingConfig
    paths: PathsConfig


DEFAULT_CONFIG = Path("configs/default.toml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> DalmatianConfig:
    config_path = Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    return DalmatianConfig.model_validate(raw)

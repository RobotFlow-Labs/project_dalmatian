# DALMATIAN — Asset Manifest

## Paper

- Title: Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection
- Short name: UAVGen
- ArXiv: 2604.02966
- Authors: Wenhao Li, Zimeng Wu, Yu Wu, Zehua Fu, Jiaxin Chen
- Local PDF: `papers/uavgen.pdf`
- Reference repo snapshot: `repositories/UAVGen`

## Status

`CONDITIONALLY VERIFIED / CTO REVIEW REQUIRED`

Reason:

- Paper is real and readable.
- Public repo exists but does not yet ship code.
- Dataset entry points are public, but the shared volume is currently missing the expected copies.
- Training details are inconsistent between paper sections.

## Pretrained Weights

| Model | Role | Source | Expected Path | Status |
|-------|------|--------|---------------|--------|
| FLUX.1-dev | Diffusion backbone init | paper Sec. 4.1 + Appx A.1 | `/Volumes/AIFlowDev/RobotFlowLabs/models/flux/FLUX.1-dev` | MISSING |
| Faster R-CNN | Prototype selection + label refinement detector | paper Sec. 4.1 | `/Volumes/AIFlowDev/RobotFlowLabs/models/faster_rcnn/` | MISSING |
| GFL-ResNet50 | Paper general-detector evaluation | paper Sec. 4.3 + Appx A.3 | `/Volumes/AIFlowDev/RobotFlowLabs/models/gfl_resnet50/` | MISSING |
| RemDet-X | Paper UAV-specific detector evaluation | paper Table 2 | `/Volumes/AIFlowDev/RobotFlowLabs/models/remdet_x/` | MISSING |
| YOLO26m | DALMATIAN downstream detector base | project adaptation | `/Volumes/AIFlowDev/RobotFlowLabs/models/yolo26/yolo26m.pt` | REQUIRED |

## Datasets

| Dataset | Scope | Paper Usage | Expected Path | Status |
|---------|-------|-------------|---------------|--------|
| VisDrone | Public | primary benchmark | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/VisDrone` | MISSING_ON_MOUNT |
| UAVDT | Public | secondary benchmark | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/UAVDT` | MISSING_ON_MOUNT |
| DroneVehicle | Public | adaptation candidate | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/DroneVehicle` | MISSING_ON_MOUNT |
| SeaDronesSee | Public | adaptation candidate | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/SeaDronesSee` | MISSING_ON_MOUNT |
| 1.8M Mega UAV | Internal | production-scale adaptation | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/MegaUAV` | UNVERIFIED |

## Hyperparameters From Paper

| Parameter | Value | Source |
|-----------|-------|--------|
| diffusion resolution | 512x512 | Sec. 4.1 and Appx A.1 |
| diffusion batch size | 8 | Sec. 4.1 and Appx A.1 |
| diffusion lr | 1e-5 | Sec. 4.1 and Appx A.1 |
| diffusion iterations | 60K | Sec. 4.1 |
| diffusion steps | 30k | Appx A.1 |
| general detector | GFL-ResNet50 | Sec. 4.3 / Appx A.3 |
| GFL epochs | 12 | Appx A.3 |
| GFL batch size | 16 | Appx A.3 |
| GFL lr | 0.005 | Appx A.3 |
| UAV detector | RemDet | Appx A.3 |
| UAV detector epochs | 300 | Appx A.3 |
| UAV detector lr | 0.01 | Appx A.3 |

## Expected Metrics

| Benchmark | Metric | Paper Value | Our Target |
|-----------|--------|-------------|-----------|
| VisDrone + GFL | mAP | 25.9 | 25.9 +/- 0.5 after we have our own trainer |
| VisDrone + GFL | AP50 | 44.8 | 44.8 +/- 0.5 |
| VisDrone + GFL | AP75 | 26.0 | 26.0 +/- 0.5 |
| UAVDT + GFL | mAP | 16.6 | 16.6 +/- 0.5 |
| UAVDT + GFL | AP50 | 30.9 | 30.9 +/- 0.5 |
| VisDrone + RemDet-X | mAP | 30.2 | 30.2 +/- 0.5 |

## Verified Public Entry Points

- VisDrone: https://github.com/VisDrone/VisDrone-Dataset
- UAVDT: https://sites.google.com/view/dataset-uavdt/
- Paper: https://arxiv.org/abs/2604.02966
- Repo: https://github.com/Sirius-Li/UAVGen

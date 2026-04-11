# DALMATIAN — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection.

## 1. Working Rules
- Work only inside `project_dalmatian/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[DALMATIAN]`
- Stage only `project_dalmatian/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING
- Current verification state may proceed only with explicit red-flag documentation

## 2. The Paper
- **Title**: Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2604.02966
- **Repo**: https://github.com/Sirius-Li/UAVGen
- **Compute**: GPU-NEED
- **Defense Score**: 38/50
- **Verification status**: CONDITIONALLY VERIFIED - CTO REVIEW REQUIRED

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/Volumes/AIFlowDev/RobotFlowLabs/datasets/
Many datasets are shared across projects. Check before downloading.

### Download
`bash scripts/download_data.sh`

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone + inspect; public code not released)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions (none found as of 2026-04-10)
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Write download_data.sh
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [ ] Implement Phase 2: reproduce on reference dataset
- [ ] Implement Phase 3: adapt to our hardware
- [ ] Implement Phase 4: integration (ROS2 + Simulator + Docker)

## 6a. Verification Red Flags
- Public GitHub repo exists but only contains a placeholder README, not the promised implementation.
- The paper body reports diffusion training with `60K iterations on 1x NVIDIA A800`, while the supplement reports `30k steps on 8x RTX 3080Ti`.
- Semantic Scholar reports `0` citations and we found no independent reproductions.
- Expected public datasets are not currently present on the shared volume.

## 6b. Build Decision
- Proceed with a paper-faithful reimplementation and ANIMA scaffolding.
- Do not claim reproduction parity until either upstream code releases or our own training loop matches the paper.
- Flag this module for CTO review before resource-heavy training allocation.

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex DALMATIAN | Read paper and supplement, cloned placeholder repo, audited reproducibility, generated PRD suite/tasks/assets, implemented deterministic paper scaffold and YOLO26 manifest export | CTO review on red flags, then implement FLUX-conditioned trainer and public benchmark loop |
| 2026-04-11 | Opus 4.6 DALMATIAN | Building full solution (no training — NIGHTHAWK holds GPUs 2-7). 5 small commits: foundation/manifest, FLUX trainer scaffold, dataset loaders + synthetic CLI, eval+export+serve, hero+ROS2+README. Training blocked until GPU free. | Phase 2 FLUX trainer real run when NIGHTHAWK done + datasets staged |

## 8. Wave-10 Build Mode (2026-04-11)

Scope this session: **BUILD EVERYTHING, TRAIN NOTHING.**

GPUs 2-7 are running the NIGHTHAWK HiRes mega-dataset. Do not touch them. GPU 0-1
are reserved for downstream detector smoke tests only if the user explicitly asks.

Commit plan:
1. [x] Foundation: `anima_module.yaml`, `PIPELINE_MAP.md`, deps refresh, prototype/refine bug fixes (8c4fae7)
2. [x] FLUX diffusion trainer scaffold (conditioning, scheduler, training loop — no run) (1514fda)
3. [x] Dataset loaders (VisDrone/UAVDT/MegaUAV) + synthetic pipeline CLI (166a82e)
4. [x] Evaluation (mAP/AP50/AP75), export stubs (ONNX/TRT), FastAPI `serve.py`, `Dockerfile.serve` (8d9eaa1)
5. [x] Hero page (`assets/hero.html` + `hero.png`), ROS2 node stub, README hero block (0ee70ef)
6. [x] `/code-review` sweep + fixes: bf16 autocast, ckpt pruning, 90/5/5 splits, Dockerfile.{cuda,mlx}, serve uv (190ca9f)

All 6 commits pushed to `origin/main`. 14 tests pass. Training still deferred
until NIGHTHAWK releases GPUs 2-7 and FLUX.1-dev + public datasets are staged.

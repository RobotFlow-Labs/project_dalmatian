# PIPELINE_MAP — DALMATIAN / UAVGen

Single source of truth for paper-faithful execution. Each step maps to a specific
section of the paper. Execute in order. Mark steps as you complete them.

Paper: Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection
ArXiv: https://arxiv.org/abs/2604.02966

## Phase 1 — Deterministic bootstrap  (Sec. 3.2 + 3.3 structural pieces)

- [x] Read paper + supplement, record verification red flags
- [x] Clone reference repo snapshot (placeholder only, no runnable code)
- [x] Implement `BoundingBox`, `ImageLayout`, `Detection`, `iou` primitives
- [x] Implement dual-criterion visual prototype selection (Eq. 3-4)
- [x] Implement multi-source prompt encoding (text templates, Eq. 5-9 scaffolding)
- [x] Implement focal region K-means clustering + window search (Eq. 10-11)
- [x] Implement label refinement (Eq. 12-16)
- [x] YOLO26 manifest writer
- [x] Minimal unit tests for prototype / focal / refine

## Phase 2 — FLUX-based trainer  (Sec. 4.1 + Appx. A.1)

- [ ] Diffusion conditioning encoder (prototype embedding + text + Fourier + gated attention)
- [ ] DDPM/flow-matching scheduler wrapper (resolves main-paper vs supplement ambiguity at runtime)
- [ ] FLUX.1-dev loader (loads frozen backbone, unfreezes LoRA heads)
- [ ] Dataset abstraction for VisDrone / UAVDT in paper-native layout
- [ ] Training loop skeleton — optimizer, EMA, grad clip, ckpt save/resume
- [ ] Config-driven: `main_paper_iterations=60000` vs `supplement_steps=30000`
- [ ] bf16 mixed precision on CUDA, fp32 on MLX
- [ ] Training is **blocked** until NIGHTHAWK mega-dataset finishes (GPUs 2-7 busy)

## Phase 3 — Synthetic data pipeline + detector adaptation  (Sec. 3.3 + DALMATIAN adaptation)

- [ ] Focal-crop renderer: takes layout + region + generated pixels, emits composite
- [ ] Paper-native synthetic dataset writer (coco json)
- [ ] Synthetic manifest writer for YOLO26 adaptation (already partially done)
- [ ] Label refinement integration on generated samples
- [ ] YOLO26 finetune script (hooks into ultralytics once yolo26m.pt is available)

## Phase 4 — Evaluation + exports  (Sec. 4.2, 4.3)

- [ ] mAP / AP50 / AP75 evaluator (VisDrone + UAVDT splits)
- [ ] Paper-metric comparison table writer (TRAINING_REPORT.md)
- [ ] Export pipeline: pth → safetensors → ONNX → TensorRT FP16 → TensorRT FP32
- [ ] HuggingFace push to `ilessio-aiflowlab/project_dalmatian`

## Phase 5 — Serving + integration

- [ ] FastAPI serve.py with `/health`, `/info`, `/generate`
- [ ] Dockerfile.serve (cuda variant) + docker-compose.serve.yml
- [ ] ROS2 node `anima_dalmatian_node` publishing synthetic frames
- [ ] Registry entry under `/mnt/forge-data/anima-infra-main/registry/dalmatian.yaml`

## Phase 6 — Hardening

- [ ] Integration tests (end-to-end plan → generate → manifest)
- [ ] CLI smoke test in CI
- [ ] Ruff + pytest gate
- [ ] Production readiness score ≥ 70 via `/test-mvp-production`

## Blockers

- **GPUs 2-7**: occupied by NIGHTHAWK HiRes mega build until ~2026-04-18. Training deferred.
- **FLUX.1-dev weights**: not yet staged in shared models volume.
- **Public datasets**: VisDrone / UAVDT not on shared mount; download gate closed until CTO review.
- **Reference repo**: upstream shipped only a placeholder README — no code to mirror.

## Next action (as of 2026-04-11)

Build Phases 2-5 infrastructure so everything is ready the moment NIGHTHAWK frees
the GPUs and the dataset gate opens. **Do not train.** Only scaffolding, tests,
config, and CLI wiring.

# DALMATIAN — Design & Implementation TODO

Paper: Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection (2026-04-10)
ArXiv: https://arxiv.org/abs/2604.02966
Defense Score: 38/50 | Tier: T2

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo (if exists): https://github.com/Sirius-Li/UAVGen
- [x] Run reference repo audit: code not released yet
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: CONDITIONALLY VERIFIED / CTO REVIEW REQUIRED

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone models
- [x] Design config schema (Pydantic)
- [x] Draw architecture diagram in PRD suite

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_dalmatian/ package structure
- [x] Config loading (TOML + Pydantic)
- [x] Synthetic test fixtures
- [x] Unit test skeleton
- [ ] Docker setup verification

## Phase 2 — Paper Reproduction
- [ ] Download reference dataset
- [ ] Implement FLUX-conditioned trainer
- [ ] Implement ControlNet + layout encoder path
- [ ] Train on reference dataset (GPU)
- [ ] Train on 1.8M mega UAV dataset
- [ ] Eval: match paper metrics (±5%)
- [ ] Document results in NEXT_STEPS.md

## Phase 3 — Hardware Adaptation
- [ ] Sensor data pipeline (ZED 2i / Unitree LiDAR)
- [ ] MLX port (Apple Silicon)
- [ ] CUDA optimization (Vast.ai GPU)
- [ ] Live inference test
- [ ] Performance benchmarks (FPS, latency, memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container (extends wave10 base image)
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [ ] README.md finalized
- [ ] Shenzhen demo ready

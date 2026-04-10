# DALMATIAN — Implementation PRD

## Module Identity

- Module: `DALMATIAN`
- Wave: `10 / WARDOG`
- Date: `2026-04-10`
- Paper: `Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection`
- Short name: `UAVGen`
- ArXiv: https://arxiv.org/abs/2604.02966
- Repo: https://github.com/Sirius-Li/UAVGen
- Adaptation target: `YOLO26`

## Executive Summary

DALMATIAN turns `UAVGen` into an ANIMA-ready synthetic data module for drone defense. The paper contributes three pieces that matter for us:

1. Visual prototype selection to improve layout conditioning for tiny aerial objects.
2. Focal-region generation to spend synthesis capacity on dense small-object regions instead of empty sky/background.
3. Label refinement to repair missed objects, false generations, and box drift before the synthetic data is fed into a detector.

We are not treating this as a clean reproduction from public artifacts. The paper is valid, but public release quality is incomplete, so the initial implementation must be a paper-faithful reimplementation and not a wrapper around upstream code.

## Verification Verdict

Status: `conditionally_verified_cto_review`

What is verified:

- The arXiv paper is real and was read locally from `papers/uavgen.pdf`.
- The public GitHub repo exists at commit `0d181090d25b65e53548f1c99e528ba48a682e2a`.
- The public dataset entry points are reachable.
- The reported gains are plausible for a synthetic data augmentation paper: `+1.4 mAP` on VisDrone GFL and `+2.1 mAP` on UAVDT GFL, plus `+0.4 mAP` on RemDet-X.

Red flags that require explicit documentation:

1. The public repo currently exposes no runnable code, only a placeholder README.
2. The main paper and supplementary material disagree on diffusion training details:
   `60K iterations on 1x A800` in Sec. 4.1 vs `30k steps on 8x 3080Ti` in Appendix A.1.
3. Semantic Scholar currently reports `0` citations and we found no independent reproductions as of `2026-04-10`.
4. The shared dataset volume does not currently contain the named public datasets at the expected paths.

Decision:

- Proceed with DALMATIAN as a buildable ANIMA module.
- Mark reproducibility as `paper-only` until either upstream code releases or we complete our own training/eval loop.
- Flag the module for CTO review before claiming reproduction parity.

## Paper Take / Skip / Adapt

What we take:

- The `VPC-DM` conditioning strategy from Sec. `3.2`, especially Eq. `(3)` to `(9)`.
- The `FRE-DP` focal-region and label-refinement pipeline from Sec. `3.3`, especially Eq. `(10)` to `(16)`.
- The evaluation framing on `VisDrone` and `UAVDT`.

What we skip:

- Blind dependence on unreleased upstream code.
- Exact detector choices from the paper as product dependencies.
- Any claim that the published FLUX-based training recipe is settled; it is not.

What we adapt:

- Downstream detector training goes to `YOLO26`, even though the paper evaluates with `GFL` and `RemDet`.
- The module must expose a dual-compute path for Mac Studio iteration and CUDA training infrastructure.
- We plan for integration with the `1.8M Mega UAV Dataset`, `ROS2`, and the simulator stack.

## Architecture

### Paper-faithful core

1. `Dual-Criterion Visual Prototype Selection`
   Paper reference: Sec. `3.2`, Eq. `(3)` and `(4)`.
   Use a pretrained detector to collect candidate boxes per class, filter by IoU and confidence quantile, then keep latent embeddings close to the class centroid.

2. `Multi-Source Condition Encoding`
   Paper reference: Sec. `3.2`, Eq. `(5)` to `(9)`.
   Combine:
   - visual prototype layout embedding
   - global text prompt: `An aerial image with ...`
   - object-level prompt: `An aerial image of {class}.`
   - Fourier positional embeddings and gated attention

3. `Focal Region-Enhanced Data Pipeline`
   Paper reference: Sec. `3.3`, Eq. `(10)` and `(11)`.
   Cluster object centers with K-means, select dense windows, generate at small-object-friendly crop scales, then merge the resulting focal images back into full-resolution training samples.

4. `Label Refinement`
   Paper reference: Sec. `3.3`, Eq. `(12)` to `(16)`.
   Run a detector on generated samples, retain strong matches, add credible false generations, and replace misaligned boxes when detector confidence justifies it.

### DALMATIAN product adaptation

- `YOLO26` is the downstream detector target and manifest format.
- The synthetic-data module is productized separately from the full diffusion trainer.
- The initial codebase focuses on deterministic components first: geometry, clustering, prototype selection, label refinement, config, CLI, and manifest generation.
- Full diffusion training remains a Phase 2 deliverable because the public implementation is not released.

## Assets and Dependencies

Primary assets:

- Paper PDF: `papers/uavgen.pdf`
- Reference repo snapshot: `repositories/UAVGen`
- Shared datasets root: `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`

Required pretrained components:

- `FLUX.1-dev` base weights for the diffusion backbone
- `Faster R-CNN` for prototype selection and label refinement, per paper
- `YOLO26` base weights for our downstream detector adaptation

## Phases

### Phase 1 — Verified bootstrap

- Read and audit paper + supplement
- Record reproducibility gaps
- Build deterministic paper modules:
  - prototype selection
  - focal region clustering
  - label refinement
  - YOLO26 manifest export
- Generate the full ANIMA PRD suite and tasks

### Phase 2 — Paper-faithful trainer

- Implement the FLUX-based condition encoder and training loop
- Resolve the `60K vs 30K` training ambiguity experimentally
- Recreate VisDrone/UAVDT generation workflow

### Phase 3 — Detector adaptation

- Export synthetic data into `YOLO26` layout
- Train on public sets first, then the internal `1.8M Mega UAV Dataset`
- Benchmark against paper-scale gains

### Phase 4 — ANIMA integration

- API serving
- ROS2 node
- simulator bridge
- packaging and monitoring

## Success Criteria

1. DALMATIAN can explain and execute the paper's deterministic pieces without upstream code.
2. The PRD suite is sufficient for another agent to continue implementation without rereading the paper.
3. The module emits a valid `YOLO26` dataset manifest.
4. Reproducibility risks are surfaced clearly enough for CTO review.
5. Later training stages can target:
   - `VisDrone`: `mAP 25.9 / AP50 44.8 / AP75 26.0`
   - `UAVDT`: `mAP 16.6 / AP50 30.9 / AP75 16.1`
   - `RemDet-X on VisDrone`: `mAP 30.2 / AP50 48.7 / AP75 31.1`

## Non-Goals For This Pass

- Full diffusion model training
- Full benchmark reproduction
- Actual ROS2 serving
- Edge deployment tuning

## Immediate Next Build Targets

See `prds/` for the 7-PRD breakdown and `tasks/` for the granular execution graph.

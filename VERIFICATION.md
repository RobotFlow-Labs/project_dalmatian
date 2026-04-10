# DALMATIAN — Paper Verification Report

## Verdict

`UAVGen` is a valid paper and a reasonable ANIMA candidate, but it is not publicly reproducible from upstream artifacts today.

Status: `CONDITIONALLY VERIFIED / CTO REVIEW REQUIRED`

## What Was Checked

1. Paper read from `papers/uavgen.pdf`, including the supplementary material.
2. Reference repo cloned from `https://github.com/Sirius-Li/UAVGen`.
3. Shared dataset volume inspected for the named public datasets.
4. Public dataset entry points checked for reachability.
5. Citation / reproduction signal checked via Semantic Scholar.

## Findings

### Paper

- Exact title: `Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection`
- arXiv ID: `2604.02966`
- Core method:
  - `VPC-DM` with dual-criterion prototype selection and multi-source condition encoding
  - `FRE-DP` with focal-region generation and label refinement

### Reference Repo

- Repo exists.
- Public branch: `master`
- HEAD at audit time: `0d181090d25b65e53548f1c99e528ba48a682e2a`
- Public README says: `The relevant code will be released after publication!`

Interpretation:

- There is no runnable upstream code today.
- DALMATIAN must not depend on an upstream training script, config layout, or weight conversion path.

### Datasets

Paper benchmarks:

- `VisDrone`: `6471 train / 548 val / 1580 test`
- `UAVDT`: `24143 train / 16592 test`

Shared volume status on this machine:

- `VisDrone`: missing
- `UAVDT`: missing
- `DroneVehicle`: missing
- `SeaDronesSee`: missing

Public entry points are reachable:

- `https://github.com/VisDrone/VisDrone-Dataset`
- `https://sites.google.com/view/dataset-uavdt/`

### Metrics Plausibility

The paper's gains are modest enough to be plausible for synthetic augmentation:

- `VisDrone + GFL`: `24.5 -> 25.9 mAP`
- `UAVDT + GFL`: `14.5 -> 16.6 mAP`
- `VisDrone + RemDet-X`: `29.8 -> 30.2 mAP`

The fidelity improvements also track the stated method goals:

- `VisDrone FID`: `48.04 (AeroGen) -> 34.34 (UAVGen)`
- `UAVDT FID`: `31.99 (AeroGen) -> 29.73 (UAVGen)`

### Independent Reproduction Signal

- Semantic Scholar citation count at audit time: `0`
- No independent reproductions located

This is expected for a very recent April 2026 paper, but it means there is no external validation yet.

## Red Flags

1. Public code is not released.
2. The training description is inconsistent:
   - Sec. `4.1`: `60K iterations`, `1x NVIDIA A800`
   - Appx `A.1`: `30k steps`, `8x RTX 3080Ti`
3. Shared public datasets are absent from the mounted dataset volume.
4. Internal `1.8M Mega UAV Dataset` path remains unverified.

## DALMATIAN Build Decision

Proceed with:

- paper-faithful deterministic components
- a clean-room trainer plan
- `YOLO26` adaptation for downstream detection

Do not proceed with:

- reproduction claims
- large compute allocation
- integration milestones that assume upstream code exists

until the CTO review acknowledges the upstream-code gap and the training-detail inconsistency.

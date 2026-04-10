# PRD-06: ROS2 and ANIMA Integration

> Module: DALMATIAN | Priority: P1
> Depends on: PRD-05
> Status: ⬜ Not started

## Objective

Wrap DALMATIAN as an ANIMA-compatible ROS2 module that can accept focal-region requests and publish synthetic-data artifacts or training jobs.

## Context (from paper)

The paper is offline-training oriented, but DALMATIAN must plug into the Shenzhen Robot Fair stack, which requires ROS2 and manifest-based composition.

## Acceptance Criteria

- [ ] `anima_module.yaml` exists with DALMATIAN IO definitions.
- [ ] ROS2 node exposes config-backed synthesis/export calls.
- [ ] Launch file works in the ANIMA simulator environment.
- [ ] Module status reports verification and asset state.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/ros2_node.py` | ROS2 wrapper | adaptation | ~120 |
| `anima_module.yaml` | manifest for compiler | adaptation | ~50 |
| `launch/dalmatian.launch.py` | launch file | adaptation | ~30 |

## Test Plan

```bash
ros2 launch project_dalmatian dalmatian.launch.py
```

## References

- Project adaptation requirements

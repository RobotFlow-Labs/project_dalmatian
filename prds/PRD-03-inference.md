# PRD-03: Focal Region and Inference Planning

> Module: DALMATIAN | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective

Implement the deterministic `FRE-DP` pieces needed to turn layouts into focal crops and refined labels, then export the downstream `YOLO26` training manifest.

## Context (from paper)

Paper reference: Sec. `3.3`, Eq. `(10)` to `(16)`.

The paper improves trainability by generating on dense regions and cleaning the resulting labels before detector training.

## Acceptance Criteria

- [ ] Focal-region clustering and region selection exist.
- [ ] Label refinement exists for missed, false, and misaligned generations.
- [ ] `YOLO26` manifest export exists.
- [ ] CLI path supports a deterministic end-to-end bootstrap sample.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/focal.py` | Eq. 10-11 | Sec. 3.3 | ~120 |
| `src/anima_dalmatian/refine.py` | Eq. 12-16 | Sec. 3.3 | ~120 |
| `src/anima_dalmatian/yolo26.py` | downstream detector handoff | adaptation | ~60 |

## Test Plan

```bash
python -m anima_dalmatian export-yolo26 --output artifacts/yolo26-dataset.yaml
uv run pytest tests/test_focal.py tests/test_refine.py -v
```

## References

- Paper: Sec. 3.3
- Appendix: Algorithm 1

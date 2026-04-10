# PRD-04: Evaluation and Reproduction Loop

> Module: DALMATIAN | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Build the public-benchmark evaluation loop for `VisDrone` and `UAVDT`, with paper-vs-ours comparison reports and explicit red-flag tracking.

## Context (from paper)

Paper reference: Sec. `4.1` to `4.4`, Table `1`, Table `2`, Table `3`, Table `4`.

The entire value of DALMATIAN depends on whether our synthetic data improves detection enough to justify product integration.

## Acceptance Criteria

- [ ] Benchmark scripts target `VisDrone` and `UAVDT`.
- [ ] Paper metrics are encoded as targets.
- [ ] Output includes fidelity and detector metrics.
- [ ] Gaps from the paper are reported, not hidden.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/evaluation.py` | metrics + targets | Tables 1-4 | ~150 |
| `scripts/eval_public_benchmarks.sh` | benchmark runner | Sec. 4 | ~60 |
| `TRAINING_REPORT.md` | reproduction log | Sec. 4 / Appx A | ~100 |

## Test Plan

```bash
bash scripts/eval_public_benchmarks.sh
```

## References

- Paper: Sec. 4.1-4.4
- Targets: Table 1 and Table 2

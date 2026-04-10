# PRD-02: Core Model and Conditioning

> Module: DALMATIAN | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective

Implement the paper-faithful core conditioning path for `VPC-DM`, including prototype selection, layout embedding, and prompt construction.

## Context (from paper)

Paper reference: Sec. `3.2`, Eq. `(3)` to `(9)`.

The paper's novelty is not generic diffusion training. It is the way layout conditions are upgraded before hitting the diffusion backbone.

## Acceptance Criteria

- [ ] Dual-criterion prototype selection exists and matches Eq. `(3)` and `(4)`.
- [ ] Global and object-level prompts follow Eq. `(6)` and `(7)`.
- [ ] Layout embedding planning matches Eq. `(5)`.
- [ ] A clean interface exists for future FLUX / ControlNet training.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/prototype.py` | Visual prototype selection | Eq. 3-4 | ~120 |
| `src/anima_dalmatian/pipeline.py` | Bootstrap orchestration | Eq. 5-9 | ~120 |
| `tests/test_prototype.py` | Selection smoke tests | — | ~30 |

## Architecture Detail

### Inputs

```text
ImageLayout
Detection[]
latent embeddings per candidate
```

### Outputs

```text
prototypes_by_label
global prompt
instance prompts
layout condition summary
```

## Test Plan

```bash
python -m anima_dalmatian plan-sample
uv run pytest tests/test_prototype.py -v
```

## References

- Paper: Sec. 3.2
- Table linkage: Table 3

# PRD-07: Production Hardening and Release

> Module: DALMATIAN | Priority: P2
> Depends on: PRD-04
> Status: ⬜ Not started

## Objective

Harden DALMATIAN for repeatable training, artifact export, monitoring, and release packaging.

## Context (from paper)

The paper demonstrates promising gains, but product value depends on reproducible runs, versioned assets, and explicit failure handling around missing weights or datasets.

## Acceptance Criteria

- [ ] Missing weights and datasets fail loudly with actionable messages.
- [ ] Export path supports intermediate artifact packaging for downstream training.
- [ ] Benchmark and verification reports are versioned.
- [ ] Release checklist exists for Shenzhen demo readiness.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/export.py` | artifact export | adaptation | ~100 |
| `scripts/package_release.sh` | release packaging | adaptation | ~40 |
| `RELEASE_CHECKLIST.md` | operational readiness | adaptation | ~80 |

## Test Plan

```bash
bash scripts/package_release.sh
```

## References

- Paper metrics from Table 1 / Table 2 remain release gates

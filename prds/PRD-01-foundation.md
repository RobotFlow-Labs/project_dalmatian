# PRD-01: Foundation and Verification

> Module: DALMATIAN | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective

Establish a verified project baseline with correct paper metadata, config loading, shared types, asset tracking, and deterministic paper utilities.

## Context (from paper)

UAVGen is a synthetic-data framework, so reproducibility depends on the correctness of data contracts and annotation flow before model training begins.

Paper reference: Sec. `3.1` and Sec. `4.1`.

## Acceptance Criteria

- [ ] `configs/default.toml` reflects the exact paper title and reproducibility status.
- [ ] `ASSETS.md` and `VERIFICATION.md` capture repo, dataset, and citation status.
- [ ] Config loads via `python -m anima_dalmatian status`.
- [ ] Base geometry and annotation types exist and pass unit tests.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/config.py` | TOML to Pydantic config | Sec. 4.1 | ~120 |
| `src/anima_dalmatian/types.py` | Bounding boxes, layouts, detections | Sec. 3.1 | ~120 |
| `VERIFICATION.md` | Repro audit | Sec. 4.1 / Appx A | ~100 |
| `ASSETS.md` | Asset registry | Sec. 4.1 / Appx A | ~80 |

## Architecture Detail

### Inputs

```text
configs/default.toml
papers/uavgen.pdf
repositories/UAVGen
```

### Outputs

```text
DalmatianConfig
ImageLayout
Detection
```

## Test Plan

```bash
python -m anima_dalmatian status
uv run pytest tests/test_prototype.py tests/test_focal.py tests/test_refine.py -v
```

## References

- Paper: Sec. 3.1, Sec. 4.1
- Reference repo: https://github.com/Sirius-Li/UAVGen

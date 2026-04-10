# PRD-05: API and Docker Serving

> Module: DALMATIAN | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Expose DALMATIAN as a service that can synthesize, refine, and export samples for downstream detector training.

## Context (from paper)

Paper reference: Appx `C. Inference time`.

The paper already frames synthesis time as an operational cost. ANIMA needs that cost surfaced through stable serving endpoints.

## Acceptance Criteria

- [ ] `/health`, `/ready`, and `/export/yolo26` exist.
- [ ] Docker image builds on CPU and CUDA targets.
- [ ] The service reports verification status and model availability.
- [ ] Service latency and artifact paths are logged.

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_dalmatian/api.py` | FastAPI service | Appx C | ~120 |
| `docker/Dockerfile.serve` | runtime image | adaptation | ~40 |
| `docker-compose.serve.yml` | local serving | adaptation | ~30 |

## Test Plan

```bash
docker compose -f docker-compose.serve.yml up --build
curl localhost:8000/health
```

## References

- Paper: Appendix C

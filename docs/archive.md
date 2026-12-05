# Issues

## Stock example environment

**2026-12-05 · Resolved for the stock run.** The default `python3` was 3.13.7 and `python3.11` was absent from `PATH`. The sandbox could not resolve PyPI, so dependency downloads used approved network access. A temporary CPython 3.11.18 environment at `/private/tmp/splitwise-stock-311` ran the stock script successfully with the pinned requirements. The system Python and repository requirements were left untouched.

# AGENTS.md

Guidance for coding agents working in this repository.

## Commands

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # full suite
PYTHONPATH=src python3 examples/composite_demo.py      # 0.3 tour
python3 -m pip install -e .                            # optional
```

## Layout & dependency rules

- Layers: `core` < `analysis` < `checks` < `reporting`
  (see `docs/architecture.md`). Never import upward.
- Flat modules are canonical; layered packages are facades. New public
  API is exported from its layer and `quant_overfit_audit/__init__.py`,
  with tests.
- Pure standard library, Python >= 3.10. No numpy/pandas, ever.

## Non-negotiables

- **Audit the selection, not just the winner.** CSCV/PBO and DSR inputs
  must be the full trial set; never add a helper that silently drops
  losing configurations.
- **No look-ahead in evaluation callbacks**: walk-forward/CSCV helpers
  fit on train blocks only. Keep block structure contiguous.
- **Honest verdicts.** Green means "not refuted", never "edge proven".
  Keep that wording in reports and README.
- Deterministic: explicit seeds for every stochastic routine.
- Report test counts from a real run; do not weaken assertions to
  go green, and do not claim a metric you did not compute.

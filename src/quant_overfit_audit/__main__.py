"""Allow ``python -m quant_overfit_audit ...``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

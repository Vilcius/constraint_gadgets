#!/usr/bin/env python3
"""Run the QAOA+ benchmark over the fixed final-experiment manifest."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.runner import main


if __name__ == "__main__":
    raise SystemExit(main("qaoa_plus"))

"""Generate data/sample_bonds.json and data/sample_market.json.

Usage: uv run python scripts/gen_sample.py [n_bonds]
"""
import sys
from pathlib import Path

from bondengine.sample import write_sample

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    bp, mp = write_sample(Path("data"), n)
    print(f"wrote {bp} and {mp} ({n} bonds)")

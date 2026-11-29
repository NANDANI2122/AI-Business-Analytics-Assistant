"""Clean all four datasets into data/working/*.parquet.

Usage:
    python scripts/prepare_data.py                # all datasets
    python scripts/prepare_data.py superstore     # one dataset

Raw files are expected in data/raw/ with the folder names from the dataset
reference document (Superstore Dataset/, Online Retail II/, ...).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.loaders import LOADERS  # noqa: E402

names = sys.argv[1:] or list(LOADERS)
for name in names:
    t = time.time()
    print(f"→ {name} ...", flush=True)
    log = LOADERS[name]()
    for s in log.steps:
        removed = f"  (-{s['rows_removed']:,} rows)" if s.get("rows_removed") else ""
        print(f"   • {s['step']}{removed}")
    print(f"   done in {time.time() - t:.0f}s\n")

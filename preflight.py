# run this before training anything: proves every existing checkpoint still loads
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.train import MODELS, load_model

tags = [f"{m}_{e}_seed{s}"
        for m in ["absolute", "delta_concat", "delta_antisym"]
        for e in ["identity", "scaffold"]
        for s in range(5)]

ok, missing, broken = [], [], []
for tag in tags:
    if not (MODELS / f"{tag}.pt").exists():
        missing.append(tag)
        continue
    try:
        load_model(tag)
        ok.append(tag)
    except Exception as e:
        broken.append((tag, type(e).__name__))

print(f"loaded fine   {len(ok)}")
print(f"not on disk   {len(missing)}")
print(f"BROKEN        {len(broken)}")
for tag, err in broken:
    print(f"  {tag}  {err}")
print("\nSAFE TO PROCEED" if not broken else "\nSTOP, revert the code")

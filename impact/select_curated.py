"""Combine the pipeline's checks into the curated episode list and score it against the
injected faults. Usage: python3 select_curated.py impact/cur_B_faulty impact/data/faults.json"""
import json
import sys
from pathlib import Path

import pandas as pd

cur, faults = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["faults"]
ep = pd.read_parquet(cur / "episodes_curated")
cs = pd.read_parquet(cur / "content_sync.parquet")[["episode_index", "content_in_sync"]]
ep = ep.merge(cs, on="episode_index")
ep["keep_final"] = ep["keep"] & ep["content_in_sync"]
kept = sorted(ep.loc[ep["keep_final"], "episode_index"].astype(int).tolist())
bad = {int(e) for e in faults}
dropped = set(ep["episode_index"].astype(int)) - set(kept)
print(f"kept {len(kept)}/{len(ep)}; faults caught {len(bad & dropped)}/{len(bad)}; "
      f"clean episodes wrongly dropped {len(dropped - bad)}")
for kind in sorted(set(faults.values())):
    eps = {int(e) for e, k in faults.items() if k == kind}
    print(f"  {kind:7s} caught {len(eps & dropped)}/{len(eps)}")
(cur / "curated_episodes.json").write_text(json.dumps(kept))

"""Phase 1: align multi-camera video with robot telemetry and write one Parquet table.

For a LeRobot v3 dataset (one concatenated MP4 per camera + a telemetry Parquet),
this reads the real presentation timestamp (PTS) of every video frame with ffprobe,
maps each telemetry row to the nearest frame of every camera, measures the offset,
and flags episodes whose cameras drift or drop frames.

Usage: python3 sync.py /work/raw/aloha_static_cups_open /work/out
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
info = json.loads((root / "meta/info.json").read_text())
fps = info["fps"]
cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
tol_s = 0.5 / fps  # half a frame period

tele = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
eps = pd.concat(pd.read_parquet(p) for p in sorted((root / "meta/episodes").rglob("*.parquet")))


def frame_pts(mp4: Path) -> np.ndarray:
    """Presentation time of every frame in the file, in seconds."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "csv=p=0", str(mp4)],
        capture_output=True, text=True, check=True)
    return np.array([float(x) for x in r.stdout.split() if x and x != "N/A"])


t0 = time.time()
pts = {}
for cam in cams:
    files = sorted((root / "videos" / cam).rglob("*.mp4"))
    assert len(files) == 1, f"{cam}: expected one chunk file, got {len(files)}"
    pts[cam] = frame_pts(files[0])
    print(f"{cam}: {len(pts[cam])} frames, {pts[cam][-1]:.2f}s")

rows, ep_report = [], []
for _, ep in eps.iterrows():
    e = int(ep["episode_index"])
    t = tele[tele["episode_index"] == e].sort_values("frame_index")
    rep = {"episode_index": e, "telemetry_frames": len(t)}
    aligned = {}
    for cam in cams:
        start = float(ep[f"videos/{cam}/from_timestamp"])
        end = float(ep[f"videos/{cam}/to_timestamp"])
        p = pts[cam]
        sel = p[(p >= start - tol_s) & (p < end - tol_s)] - start
        # nearest video frame for every telemetry timestamp
        ts = t["timestamp"].to_numpy(dtype=np.float64)
        idx = np.clip(np.searchsorted(sel, ts), 1, len(sel) - 1)
        left, right = sel[idx - 1], sel[idx]
        nearest = np.where(np.abs(ts - left) <= np.abs(ts - right), idx - 1, idx)
        offset = sel[nearest] - ts
        aligned[cam] = (nearest, offset)
        short = cam.replace("observation.images.", "")
        rep[f"{short}_frames"] = len(sel)
        rep[f"{short}_max_offset_ms"] = float(np.abs(offset).max() * 1000)
        # A whole-frame shift snaps to the wrong frame with ~0 ms offset, so also
        # check that telemetry row i lands on video frame i of the episode.
        rep[f"{short}_shifted_rows"] = int((nearest != t["frame_index"].to_numpy()).sum())
        # Clock check: where the episode's first frame actually starts vs. where the index says.
        rep[f"{short}_start_drift_ms"] = float((sel[0] if len(sel) else np.nan) * 1000)
    rep["in_sync"] = all(
        rep[f"{s}_frames"] == len(t)
        and rep[f"{s}_max_offset_ms"] <= tol_s * 1000
        and rep[f"{s}_shifted_rows"] == 0
        and abs(rep[f"{s}_start_drift_ms"]) <= tol_s * 1000
        for s in (c.replace("observation.images.", "") for c in cams))
    ep_report.append(rep)

    df = pd.DataFrame({
        "episode_index": e,
        "frame_index": t["frame_index"].to_numpy(),
        "timestamp": t["timestamp"].to_numpy(),
        "state": list(np.stack(t["observation.state"].to_numpy())),
        "action": list(np.stack(t["action"].to_numpy())),
    })
    for cam in cams:
        short = cam.replace("observation.images.", "")
        df[f"{short}_frame"] = aligned[cam][0]
        df[f"{short}_offset_ms"] = aligned[cam][1] * 1000
    rows.append(df)

frames = pd.concat(rows, ignore_index=True)
frames.to_parquet(out / "frames.parquet", index=False)
report = pd.DataFrame(ep_report)
report.to_parquet(out / "sync_report.parquet", index=False)

print(f"\n{len(frames)} telemetry rows aligned to {len(cams)} cameras in {time.time() - t0:.1f}s")
print(f"episodes in sync: {int(report['in_sync'].sum())}/{len(report)} (tolerance {tol_s * 1000:.0f} ms)")
cols = [c for c in report.columns if c.endswith("_max_offset_ms")]
print("worst offset per camera (ms):", report[cols].max().round(2).to_dict())
bad = report[~report["in_sync"]]
if len(bad):
    show = ["episode_index"] + [c for c in report.columns
                                if c.endswith(("_frames", "_max_offset_ms", "_shifted_rows", "_start_drift_ms"))
                                and bad[c].ne(bad[c].iloc[0] if c.endswith("_frames") else 0).any()]
    print(f"out-of-sync episodes ({len(bad)}):")
    print(bad[show].round(1).to_string(index=False, max_rows=12))

"""Content-based sync check: catches a constant camera delay that timestamps cannot show.

For every episode it compares two signals that should move together:
  video motion   mean absolute difference between consecutive frames
  robot motion   summed absolute joint velocity from the telemetry
and finds the lag (in frames) where they correlate best. A camera that runs late shows
up as a positive lag. Episodes whose lag differs from the dataset's typical lag are
flagged.

Usage: python3 content_sync.py <dataset root> <out dir>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
info = json.loads((root / "meta/info.json").read_text())
cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
tele = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
eps = pd.concat(pd.read_parquet(p) for p in sorted((root / "meta/episodes").rglob("*.parquet")))
MAX_LAG, W, H = 15, 160, 120
MIN_GAIN = 0.1


def motion(mp4, start, end):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                          "-i", str(mp4), "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)
    return np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))


def best_lag(video, robot):
    n = min(len(video), len(robot))
    v, r = video[:n], robot[:n]
    v, r = (v - v.mean()) / (v.std() + 1e-9), (r - r.mean()) / (r.std() + 1e-9)
    scores = {}
    for k in range(-MAX_LAG, MAX_LAG + 1):     # k > 0: video happens k frames after the robot
        a, b = (v[k:], r[:n - k]) if k >= 0 else (v[:n + k], r[-k:])
        scores[k] = float(np.mean(a * b))
    k = max(scores, key=scores.get)
    return k, scores[k], scores[k] - scores[0]


rows = []
for _, ep in eps.iterrows():
    e = int(ep["episode_index"])
    t = tele[tele["episode_index"] == e].sort_values("frame_index")
    state = np.stack(t["observation.state"].to_numpy())
    robot = np.abs(np.diff(state, axis=0)).sum(axis=1)
    row = {"episode_index": e}
    for cam in cams:
        mp4 = next((root / "videos" / cam).rglob("*.mp4"))
        k, c, gain = best_lag(motion(mp4, float(ep[f"videos/{cam}/from_timestamp"]),
                               float(ep[f"videos/{cam}/to_timestamp"])), robot)
        short = cam.replace("observation.images.", "")
        row[f"{short}_lag_frames"], row[f"{short}_corr"], row[f"{short}_gain"] = k, c, gain
    rows.append(row)

rep = pd.DataFrame(rows)
for cam in cams:
    short = cam.replace("observation.images.", "")
    typical = int(rep[f"{short}_lag_frames"].median())
    # A lag only counts when it fits clearly better than "no lag": on clean episodes the
    # best lag can wander by a few frames, but the gain over lag 0 stays under ~0.07,
    # while a real 160 ms camera delay gives a gain of 0.13-0.25.
    rep[f"{short}_lag_ok"] = ((rep[f"{short}_lag_frames"] - typical).abs() <= 2) | (rep[f"{short}_gain"] < MIN_GAIN)
rep["content_in_sync"] = rep[[c for c in rep.columns if c.endswith("_lag_ok")]].all(axis=1)
rep.to_parquet(out / "content_sync.parquet", index=False)
print(f"content sync ok: {int(rep['content_in_sync'].sum())}/{len(rep)}")
print(rep[~rep["content_in_sync"]].round(2).to_string(index=False))
print("lag histogram:", rep.filter(like="_lag_frames").iloc[:, 0].value_counts().sort_index().to_dict())

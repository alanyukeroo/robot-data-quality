"""Frame grid to check flagged grasps by eye: rows = episodes, columns = time after the grasp.

Usage: python3 grasp_grid.py /work/raw/aloha_static_cups_open /work/out/grasp_check.png 0:4.40 30:4.16 44:3.72
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

root, dst, specs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
eps = pd.read_parquet(next((root / "meta/episodes").rglob("*.parquet")))
CAMS = ["cam_high", "cam_left_wrist"]
OFFSETS = [0.5, 1.5, 3.0]
W, H = 320, 240


def grab(cam, t):
    mp4 = next((root / "videos" / f"observation.images.{cam}").rglob("*.mp4"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(mp4), "-frames:v", "1",
                          "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()


rows = []
for spec in specs:
    e, tg = int(spec.split(":")[0]), float(spec.split(":")[1])
    start = float(eps.loc[eps.episode_index == e, "videos/observation.images.cam_high/from_timestamp"].iloc[0])
    tiles = []
    for cam in CAMS:
        for off in OFFSETS:
            img = grab(cam, start + tg + off)
            cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 0), -1)
            cv2.putText(img, f"ep {e}  {cam.replace('cam_', '')}  grasp+{off}s", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(img)
    rows.append(np.hstack(tiles))
cv2.imwrite(dst, np.vstack(rows))
print("wrote", dst)

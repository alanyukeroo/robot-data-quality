"""Build the A/B datasets for the curation impact experiment.

A = clean      : the original episodes, re-encoded once (same encoder as B, so the only
                 difference between A and B is the injected faults)
B = faulty     : ~40% of episodes get one realistic fault that keeps timestamps intact,
                 so LeRobot can still load the data and nothing crashes:
                   lag    - camera shows the scene LAG frames late (USB camera latency)
                   frozen - the camera repeats one frame for 40% of the episode
                   blur   - the whole episode is out of focus
C (curated) is not a copy: it is B minus the episodes the pipeline flags, passed to
lerobot-train as an episode list.

Usage: python3 make_variants.py raw/sim_transfer_cube impact/data
"""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((src / "meta/info.json").read_text())
CAM = "observation.images.top"
H, W, _ = info["features"][CAM]["shape"]
FPS, N_EP = info["fps"], info["total_episodes"]
EP_LEN = info["total_frames"] // N_EP
LAG = 8                 # frames = 160 ms
FREEZE_FRAC = 0.4
FAULT_FRAC = 0.4

rng = random.Random(0)
faulty = rng.sample(range(N_EP), round(FAULT_FRAC * N_EP))
kinds = ["lag", "frozen", "blur"]
faults = {e: kinds[i % 3] for i, e in enumerate(sorted(faulty))}
freeze_start = {e: rng.randrange(0, int(EP_LEN * (1 - FREEZE_FRAC))) for e in faults}

mp4 = next((src / "videos" / CAM).rglob("*.mp4"))
outs = {}
for name in ["A_clean", "B_faulty"]:
    root = dst / name
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(src / "meta", root / "meta")
    shutil.copytree(src / "data", root / "data")
    out = root / mp4.relative_to(src)
    out.parent.mkdir(parents=True)
    outs[name] = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "av1_nvenc", "-preset", "p5", "-cq", "28", "-g", "2",
         "-bf", "0", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)

dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE)
size = H * W * 3
for e in range(N_EP):
    buf = dec.stdout.read(size * EP_LEN)
    clip = np.frombuffer(buf, np.uint8).reshape(EP_LEN, H, W, 3)
    outs["A_clean"].stdin.write(clip.tobytes())
    kind = faults.get(e)
    if kind == "lag":
        clip = np.concatenate([np.repeat(clip[:1], LAG, axis=0), clip[:-LAG]])
    elif kind == "frozen":
        s = freeze_start[e]
        n = int(EP_LEN * FREEZE_FRAC)
        clip = clip.copy()
        clip[s:s + n] = clip[s]
    elif kind == "blur":
        clip = np.stack([cv2.GaussianBlur(f, (0, 0), 4) for f in clip])
    outs["B_faulty"].stdin.write(clip.tobytes())
    print(f"ep {e:2d} {kind or ''}", flush=True)

for p in outs.values():
    p.stdin.close()
    p.wait()
dec.wait()
manifest = {"lag_frames": LAG, "freeze_frac": FREEZE_FRAC,
            "faults": {str(e): k for e, k in sorted(faults.items())}}
(dst / "faults.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest))

"""Phase 2: mine scenarios and curate a training set (dataframe jobs with Python UDFs).

Input: the synced table from sync.py (one row per telemetry frame, with the matching
frame of every camera). Output: per-episode signals, grasp events, and a curated list.

Signals
  telemetry  grasp events per gripper (open -> closed), re-grasps (= retries),
             idle time, motion smoothness, action-vs-state tracking error
  video      sharpness (Laplacian variance), brightness, frozen frames, sampled
             at 2 fps from every camera of every episode

Usage: python3 curate.py /work/raw/aloha_static_cups_open /work/out
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import daft
import numpy as np
from daft import col
from daft.functions import when

root, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((root / "meta/info.json").read_text())
FPS = info["fps"]
CAMS = [k.replace("observation.images.", "") for k, v in info["features"].items() if v["dtype"] == "video"]
GRIPPERS = {"left": 6, "right": 13}      # ALOHA state layout: 6 joints + gripper per arm
SAMPLE_FPS = 2
t0 = time.time()

frames = daft.read_parquet(str(out / "frames.parquet"))

# ---- telemetry signals, one row per episode --------------------------------------------
per_ep = (frames.sort(["episode_index", "frame_index"])
          .groupby("episode_index")
          .agg(col("state").list_agg().alias("states"),
               col("action").list_agg().alias("actions"),
               col("timestamp").list_agg().alias("ts")))

# Gripper events come from the commanded gripper (action), not a fixed threshold:
# in this data the gripper starts closed (~-0.1), opens (~0.5), then closes ON the cup and
# stops around 0.2 because the cup blocks it. So a "grasp" is a close command after the
# gripper was open, and "holding" is the gripper being commanded more closed than it gets.
OPEN_LEVEL = 0.3     # gripper counts as open above this
CLOSE_DROP = 0.15    # a close command drops at least this much from the last open peak
HOLD_GAP = 0.03      # commanded - measured gap that means an object is in the fingers


TELEMETRY_DTYPE = daft.DataType.struct({
    "left_grasps": daft.DataType.int64(), "right_grasps": daft.DataType.int64(),
    "grasp_times": daft.DataType.list(daft.DataType.struct({
        "arm": daft.DataType.string(), "t": daft.DataType.float64()})),
    "left_hold_s": daft.DataType.float64(), "right_hold_s": daft.DataType.float64(),
    "idle_frac": daft.DataType.float64(), "jerk": daft.DataType.float64(),
    "tracking_err": daft.DataType.float64(), "duration_s": daft.DataType.float64()})


@daft.func(return_dtype=TELEMETRY_DTYPE)
def telemetry_signals(states, actions, ts):
    s, a, t = np.asarray(states), np.asarray(actions), np.asarray(ts, dtype=np.float64)
    res, events = {}, []
    for arm, i in GRIPPERS.items():
        cmd, meas = a[:, i], s[:, i]
        peak, n, armed, last_close = -np.inf, 0, True, -np.inf
        for k in range(len(cmd)):
            if not armed and cmd[k] > OPEN_LEVEL and cmd[k] > last_close + CLOSE_DROP:
                armed, peak = True, cmd[k]   # gripper re-opened: the next close is a new grasp
            peak = max(peak, cmd[k])
            if armed and peak > OPEN_LEVEL and cmd[k] < peak - CLOSE_DROP:
                n += 1
                events.append({"arm": arm, "t": float(t[k])})
                armed, last_close = False, cmd[k]
        res[f"{arm}_grasps"] = n
        holding = (meas - cmd > HOLD_GAP) & (meas > 0.0)
        res[f"{arm}_hold_s"] = float(holding.sum() / FPS)
    joints = np.delete(s, list(GRIPPERS.values()), axis=1)
    speed = np.abs(np.diff(joints, axis=0)).max(axis=1) * FPS          # rad/s, fastest joint
    res["idle_frac"] = float((speed < 0.05).mean())
    res["jerk"] = float(np.abs(np.diff(a, n=3, axis=0)).mean() * FPS ** 3)
    res["tracking_err"] = float(np.abs(np.delete(a - s, list(GRIPPERS.values()), axis=1)).mean())
    res["duration_s"] = float(t[-1] - t[0])
    res["grasp_times"] = sorted(events, key=lambda e: e["t"])
    return res


episodes = (per_ep
            .with_column("sig", telemetry_signals(col("states"), col("actions"), col("ts")))
            .select("episode_index", col("sig").unnest()))

# ---- video signals, one row per (episode, camera) --------------------------------------
eps_meta = daft.read_parquet(str(root / "meta/episodes/**/*.parquet")).to_pydict()
clips = {"episode_index": [], "cam": [], "path": [], "start": [], "end": []}
for j, e in enumerate(eps_meta["episode_index"]):
    for cam in CAMS:
        key = f"videos/observation.images.{cam}"
        clips["episode_index"].append(e)
        clips["cam"].append(cam)
        clips["path"].append(str(next((root / "videos" / f"observation.images.{cam}").rglob("*.mp4"))))
        clips["start"].append(float(eps_meta[f"{key}/from_timestamp"][j]))
        clips["end"].append(float(eps_meta[f"{key}/to_timestamp"][j]))


@daft.func(return_dtype=daft.DataType.struct({
    "sharpness": daft.DataType.float64(), "brightness": daft.DataType.float64(),
    "frozen_frac": daft.DataType.float64(), "n_sampled": daft.DataType.int64()}))
def video_quality(path, start, end):
    w, h = 320, 240
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", path,
         "-vf", f"fps={SAMPLE_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    sharp = [cv2.Laplacian(x, cv2.CV_64F).var() for x in f]
    diffs = np.abs(np.diff(f.astype(np.int16), axis=0)).mean(axis=(1, 2)) if len(f) > 1 else np.array([1.0])
    return {"sharpness": float(np.median(sharp)), "brightness": float(f.mean()),
            "frozen_frac": float((diffs < 0.5).mean()), "n_sampled": int(len(f))}


video = (daft.from_pydict(clips)
         .with_column("q", video_quality(col("path"), col("start"), col("end")))
         .select("episode_index", "cam", col("q").unnest()))
video_pd = video.to_pandas()
# sharpness depends on the camera (wrist cams see close-up, blurrier scenes), so compare
# each clip with the median of the same camera across the dataset
video_pd["sharp_rel"] = video_pd["sharpness"] / video_pd.groupby("cam")["sharpness"].transform("median")

# worst camera per episode decides the episode's video quality
vq = (daft.from_pandas(video_pd)
      .groupby("episode_index")
      .agg(col("sharp_rel").min().alias("min_sharp_rel"),
           col("brightness").min().alias("min_brightness"),
           col("frozen_frac").max().alias("max_frozen_frac")))

sync = daft.read_parquet(str(out / "sync_report.parquet")).select("episode_index", "in_sync")
ep = episodes.join(vq, on="episode_index").join(sync, on="episode_index").sort("episode_index")
ep_pd = ep.to_pandas()

# ---- curation rules ---------------------------------------------------------------------
ep_pd["review"] = ep_pd["left_hold_s"] + ep_pd["right_hold_s"] < 0.5
# a retry is a grasp beyond what a normal demo of this task needs (the most common count)
TYPICAL = {arm: int(ep_pd[f"{arm}_grasps"].mode().iloc[0]) for arm in GRIPPERS}
ep_pd["retries"] = sum((ep_pd[f"{arm}_grasps"] - TYPICAL[arm]).clip(lower=0) for arm in GRIPPERS)
ep_pd["reasons"] = [
    [r for r, bad in [("out_of_sync", not row.in_sync),
                      ("blurry_camera", row.min_sharp_rel < 0.7),
                      ("frozen_video", row.max_frozen_frac > 0.2),
                      ("no_grasp", row.left_grasps + row.right_grasps == 0),
                      ("mostly_idle", row.idle_frac > 0.5)] if bad]
    for row in ep_pd.itertuples()]
ep_pd["keep"] = ep_pd["reasons"].map(len) == 0

curated = daft.from_pandas(ep_pd)
curated.write_parquet(str(out / "episodes_curated"), write_mode="overwrite")
video.write_parquet(str(out / "video_quality"), write_mode="overwrite")

# scenario mining: grasps that need a human look, as +-1 s clip windows
#   retry        = more grasps than a normal demo of this task
#   weak_grip    = gripper closed only to contact, with almost no squeeze margin. A first
#                  version called this "failed grasp", but checking the wrist camera
#                  showed the cup was held, so it is a review flag, not a drop reason.
curated = curated.with_column(
    "scenario",
    when(col("retries") > 0, then="retry")
    .when(col("left_hold_s") + col("right_hold_s") < 0.5, then="weak_grip")
    .otherwise(None))
mined = (curated.where(col("scenario").not_null())
         .explode("grasp_times")
         .select("episode_index", "scenario", col("grasp_times").get("arm").alias("arm"),
                 col("grasp_times").get("t").alias("t"))
         .with_column("clip_start", (col("t") - 1.0).clip(0.0, None))
         .with_column("clip_end", col("t") + 1.0)
         .sort(["episode_index", "t"]))
mined_pd = mined.to_pandas()
mined.write_parquet(str(out / "mined_scenarios"), write_mode="overwrite")

# ---- report ------------------------------------------------------------------------------
print(f"processed {len(ep_pd)} episodes x {len(CAMS)} cameras in {time.time() - t0:.1f}s")
print(f"typical grasps per demo: {TYPICAL}")
print(f"kept {int(ep_pd['keep'].sum())}/{len(ep_pd)} episodes for training")
print("drop reasons:", ep_pd["reasons"].explode().value_counts().to_dict())
print(f"episodes with retries: {int((ep_pd['retries'] > 0).sum())}; mined {len(mined_pd)} clips:")
print(mined_pd.to_string(index=False))
cols = ["episode_index", "left_grasps", "right_grasps", "retries", "left_hold_s", "right_hold_s",
        "idle_frac", "min_sharp_rel", "max_frozen_frac", "keep", "reasons"]
print(ep_pd[cols].round(3).to_string(index=False, max_rows=60))
summary = {
    "episodes": len(ep_pd), "kept": int(ep_pd["keep"].sum()),
    "drop_reasons": {k: int(v) for k, v in ep_pd["reasons"].explode().value_counts().items()},
    "episodes_with_retries": int((ep_pd["retries"] > 0).sum()), "mined_clips": len(mined_pd),
    "flagged_for_review": ep_pd.loc[ep_pd["review"], "episode_index"].tolist(),
    "seconds": round(time.time() - t0, 1),
}
(out / "curation_summary.json").write_text(json.dumps(summary, indent=2))

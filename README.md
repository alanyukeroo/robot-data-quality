# How much does bad robot data cost a policy?

Robot learning data is multimodal: several camera streams plus joint telemetry, recorded at 50 Hz across hundreds of episodes. It also fails quietly. A camera can run late, freeze, or lose focus while every timestamp stays valid, so the dataset loads without a single error and the problem only shows up later as a weaker robot.

This repo measures that cost and builds the checks that catch it:

1. **Sync:** align every telemetry row with the matching frame of every camera, and flag episodes that drift.
2. **Quality and mining:** per-camera video quality (sharpness, brightness, frozen frames) and behaviour signals from telemetry (grasps, grip margin, idle time, smoothness). The output is a keep/drop decision per episode plus clips flagged for human review.
3. **Impact:** train the same imitation policy on clean, corrupted and curated data, and compare success in simulation.
4. **Throughput:** GPU vs CPU video decode and encode, since video dominates the cost of every pass over the data.

Everything ran on one RTX 5090 node of the UW GIX GPU cluster, inside Podman containers.

## Headline result

<p align="center"><img src="media/faults.gif" width="560"><br><em>Injected faults. Left: original frame. Right: the same episode with a 160 ms camera lag, a frame frozen for 40% of the episode, or blur. The telemetry is unchanged and the files load without errors.</em></p>

| Policy | Training data | Seed 1000 | 1001 | 1002 | Mean ± std |
|---|---|---|---|---|---|
| A | clean, 50 episodes | 62% | 82% | 72% | **72 ± 10%** |
| B | 50 episodes, 20 with corrupted video | 54% | 68% | 60% | **61 ± 7%** |
| C | curated: B minus the 20 flagged | 60% | 58% | 52% | **57 ± 4%** |
| A30 | clean, the same 30 episodes as C | 52% | 56% | – | **54 ± 3%** |

ACT policy, 100k steps, success over 50 simulated episodes per seed (ALOHA transfer-cube task).

1. **Silent faults cost about 11 points of success.** Clean data beat corrupted data on every seed.
2. **The checks found every fault:** 20 of 20 corrupted episodes, with no false positives.
3. **Dropping the flagged episodes did not win the points back.** With only 50 demonstrations, losing 40% of the data cost about as much as keeping the corrupted episodes (C ≈ B ≈ A30).
4. So detection is necessary but not enough. The flags pay off when they trigger **repair** (shift a lagged camera by the measured offset) or **re-recording**, not only removal.

<p align="center"><img src="media/rollouts_A_vs_B.gif" width="960"><br><em>Top row: policy A (clean data). Bottom row: policy B (corrupted data). The first four evaluation episodes of seed 1000.</em></p>

**Caveats.** Scores move 10–20 points between checkpoints and seeds. Three seeds × 50 evaluation episodes separate A from B, but not B, C and A30 from each other. The faults are synthetic and the sim task is easy; the next step is the same pipeline on real teleoperation data, where faults are not known in advance.

## Run

```bash
podman build -t robot-data-quality .
podman run --rm --device nvidia.com/gpu=all -v $PWD:/work robot-data-quality bash -c "
  python3 -c 'from huggingface_hub import snapshot_download as d; d(\"lerobot/aloha_static_cups_open\", repo_type=\"dataset\", local_dir=\"/work/raw/aloha_static_cups_open\")'
  python3 sync.py   /work/raw/aloha_static_cups_open /work/out
  python3 curate.py /work/raw/aloha_static_cups_open /work/out
  python3 bench_codecs.py /work/raw/aloha_static_cups_open/videos/observation.images.cam_high/chunk-000/file-000.mp4 /work/out/bench"
```

Sections 1–3 below use [`lerobot/aloha_static_cups_open`](https://huggingface.co/datasets/lerobot/aloha_static_cups_open): an ALOHA bimanual robot doing "pick up the plastic cup and open its lid", 50 episodes, 20,000 frames at 50 fps, 4 cameras (AV1, 640×480), 14-D joint state and action. Section 4 uses the simulated transfer-cube data so policies can be scored automatically.

## 1. Sensor-to-video sync (`sync.py`)

It reads the real presentation timestamp of every frame with ffprobe (4 × 20,000 frames). Each telemetry row is then matched to the nearest frame of each camera. An episode fails if any of these is true:
- a camera has the wrong frame count
- the offset is more than half a frame (10 ms)
- a row lands on the wrong frame index
- the episode's first frame starts late

| Dataset | Episodes in sync | What was caught |
|---|---|---|
| Original | **50 / 50** | Offset 0.0 ms on all 4 cameras |
| Fault-injected copy | **48 / 50** | Ep 7: 15 dropped frames on `cam_low` (384/400 frames, 140 ms off). Ep 25: a +35 ms clock jump on `cam_high` (398 frames, 35 ms off) |

**Lesson:** after the +35 ms jump, episodes 26 to 49 kept a constant 35 ms clock offset, and timestamps alone could not show it. A steady clock offset can only be caught by **shared time sync at capture (PTP/NTP)** or by **content checks**, for example correlating camera motion with joint velocity (section 4 does this). Timestamp checks catch only jumps, drops and gaps.

Two more practical lessons:
- Injecting drift by re-encoding with NVENC did not work: the encoder snapped timestamps back to the 20 ms grid. Container-level edits (`setts` bitstream filter, no re-encode) kept the drift.
- Nearest-frame matching hides a whole-frame shift, because it shows ~0 ms offset on the wrong frame. That is why the frame-index check exists.

## 2. Quality checks and scenario mining (`curate.py`)

Two kinds of work run as dataframe jobs with Python UDFs:
- **Telemetry:** a group-by per episode that extracts gripper events, hold time, idle fraction, jerk and tracking error.
- **Video:** 200 (episode × camera) clips decoded at 2 fps, giving sharpness (Laplacian variance relative to that camera's median), brightness and frozen frames.

These are joined with the sync report to make keep/drop decisions and to cut review clips. The full run takes **about 35 s for 50 episodes × 4 cameras**.

| Dataset | Kept for training | Dropped | Flagged for review |
|---|---|---|---|
| Original | **50 / 50** | none | ep 30, 44 (`weak_grip`) |
| Fault-injected copy | **48 / 50** | ep 7, 25 (`out_of_sync`) | ep 30, 44 (`weak_grip`) |

**How the grasp signal was found:**
1. A fixed open/closed threshold found **no grasps** in 48/50 episodes. The gripper starts closed (−0.1), opens (~0.5), then closes *on the cup* and stops at ~0.2 because the cup is in the way. It never reaches "closed".
2. Counting *close commands* (the commanded gripper dropping ≥ 0.15 from its last open peak) **double-counted** slow closes. The fix: a new grasp only counts after the gripper re-opens.
3. Result: **every demo has exactly one left-arm grasp**, so no retries in this dataset. Retries are counted relative to the most common grasp count, so a messier dataset would surface them.
4. "Holding" means the gripper is commanded more closed than it measures, because the cup blocks the fingers. Episodes 30 and 44 had almost no such margin, so the first version labelled them **failed grasps**. The wrist camera (`results/grasp_check.png`) showed **the cup was held** in both, and in ep 44 the lid was already off. They are now a `weak_grip` review flag, not a drop.

**Takeaway:** telemetry heuristics find candidates fast, but a look at the video (or a vision model) has to confirm them before data is thrown away.

## 3. GPU vs CPU codecs (`bench_codecs.py`)

Source: `cam_high`, 20,000 frames AV1 640×480 (143.7 MB). Node: RTX 5090, 16 CPU threads.

| Job | Time | Speed | Size | SSIM |
|---|---|---|---|---|
| Decode, CPU | 6.6 s | 3,025 fps | | |
| Decode, **NVDEC** | **4.3 s** | **4,682 fps** | | |
| libx264 medium, CRF 23 (CPU) | 20.5 s | 977 fps | 32.7 MB | 0.984 |
| libx265 medium, CRF 28 (CPU) | 45.1 s | 443 fps | **10.0 MB** | 0.976 |
| h264_nvenc p4, CQ 23 | 7.1 s | 2,806 fps | 104.3 MB | 0.991 |
| hevc_nvenc p4, CQ 28 | 7.4 s | 2,692 fps | 39.6 MB | 0.987 |
| av1_nvenc p4, CQ 32 | **7.0 s** | **2,841 fps** | 51.2 MB | 0.989 |

- NVENC is about **2.9× faster than x264 and 6× faster than x265** here. Every NVENC run took ~7 s, about the same as CPU-decoding the AV1 source (6.6 s), so these runs were decode-bound; an NVDEC → NVENC pipeline that stays on the GPU should go faster.
- Sizes are **not quality-matched**. NVENC at these CQ values kept more quality (higher SSIM) and made bigger files. For an archive, tune CQ per codec to a target SSIM or VMAF, then compare bytes.

## 4. Impact on the trained policy (`impact/`)

**Setup**
- Data: [`lerobot/aloha_sim_transfer_cube_human`](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human), 50 episodes × 400 frames, 1 camera. The original data is clean: the pipeline finds 50/50 in sync and drops nothing.
- `make_variants.py` corrupts the video of 20 of the 50 episodes (40%). Telemetry stays untouched and timestamps stay valid, so LeRobot loads the data without any error:
  - **lag** (7 episodes): the camera runs 8 frames (160 ms) late
  - **frozen** (7): one frame repeats for 40% of the episode
  - **blur** (6): the whole episode is out of focus
- `content_sync.py` is a content-based sync check: it cross-correlates frame-to-frame video motion with joint speed. A lag only counts when it fits clearly better than no lag (gain ≥ 0.1); without that rule, 6 clean episodes were false positives.
- `select_curated.py` combines the content check with the keep/drop rules from section 2. It **caught 20/20 faulty episodes with 0 false positives** and kept 30.
- Training: ACT, LeRobot 0.7.0, 100k steps, batch 8, in Podman (`impact/Containerfile.train`). Each checkpoint was evaluated on 50 sim episodes, and every run was repeated over 3 seeds (`impact/run_seeds.sh`). Raw numbers for every checkpoint are in `results/impact_results.json`.

The results are in the headline table above.

## Files

| File | What it does |
|---|---|
| `sync.py` | Frame-accurate alignment and sync report → `frames.parquet`, `sync_report.parquet` |
| `curate.py` | Quality and behaviour signals, keep/drop rules, mined clips → `episodes_curated/`, `video_quality/`, `mined_scenarios/` |
| `bench_codecs.py` | CPU vs NVENC/NVDEC benchmark → `bench.json` |
| `grasp_grid.py` | Frame grid for checking flagged grasps by eye |
| `impact/make_variants.py` | Builds the clean and fault-injected datasets → `faults.json` |
| `impact/content_sync.py` | Content-based sync check (video motion vs joint speed) → `content_sync.parquet` |
| `impact/select_curated.py` | Combines the curation and content checks → the curated episode list |
| `impact/run_seeds.sh`, `impact/Containerfile.train` | ACT training runs and their container |
| `results/` | `bench.json`, `curation_summary*.json`, `grasp_check.png`, `impact_results.json` |
| `media/` | Fault examples and policy rollouts used above |

## Next steps

- **Repair instead of drop:** shift lagged cameras by the measured offset, then retrain C on all 50 episodes.
- Vision-language model labels per clip (e.g. Qwen2.5-VL on the 5090) to confirm grasp, lid-open and success without manual review.
- A full-GPU decode → encode pipeline and quality-matched archive settings.
- The same pipeline on real teleoperation data from a mobile manipulator (Balni), where faults are not known in advance.
